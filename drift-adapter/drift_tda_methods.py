"""Copy of tda/tda_runner.py with selectable cache-retention policies. Run it through drift_adapter_runner.py.

Everything is TDA's code except:
  - update_cache_retention + RetentionState (new): which entry a full class queue drops;
  - run_test_tda: takes `ret_cfg`, picks the update function, and for `oracle` empties the caches
    at the domain switches listed in STREAM_STARTS (set by drift_adapter_runner.py; privileged information);
  - main: passes cfg.get('retention') to run_test_tda.
See exactly what changed with:  diff ../tda/tda_runner.py drift_tda_methods.py

Policies (ret_cfg['policy']):
  entropy  TDA's update_cache, unchanged (same result as tda_runner.py)
  oracle   TDA's update_cache, caches emptied at every true domain switch
  fifo     a full queue drops its oldest entry; the new sample always enters
  decay    retention r_j * exp(-lam0 * (t - t_j)),  r_j = 1 - normalised entropy of entry j
  adaptive retention r_j * exp(-(A_c(t) - A_c(t_j))), with a per-class clock
             A_c(t) = A_c(t-1) + lam0 + kappa * max(0, d_c(t) - delta)
             d_c(t) = 1 - cos(recent_c, memory_c)
           recent_c = EMA (momentum) of the features offered to class c, memory_c = mean of the
           cached keys of class c. A full queue drops its lowest-retention entry if the new sample's
           retention r (age 0) is higher.
"""
import random
import argparse
import wandb
from tqdm import tqdm
from datetime import datetime

import torch
import torch.nn.functional as F
import operator
import math

import clip
from utils import *


def get_arguments():
    """Get arguments of the test-time adaptation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', dest='config', required=True, help='settings of TDA on specific dataset in yaml format.')
    parser.add_argument('--wandb-log', dest='wandb', action='store_true', help='Whether you want to log to wandb. Include this flag to enable logging.')
    parser.add_argument('--datasets', dest='datasets', type=str, required=True, help="Datasets to process, separated by a slash (/). Example: I/A/V/R/S")
    parser.add_argument('--data-root', dest='data_root', type=str, default='./dataset/', help='Path to the datasets directory. Default is ./dataset/')
    parser.add_argument('--backbone', dest='backbone', type=str, choices=['RN50', 'ViT-B/16'], required=True, help='CLIP model backbone to use: RN50 or ViT-B/16.')

    args = parser.parse_args()

    return args


def update_cache(cache, pred, features_loss, shot_capacity, include_prob_map=False):
    """Update cache with new features and loss, maintaining the maximum shot capacity."""
    with torch.no_grad():
        item = features_loss if not include_prob_map else features_loss[:2] + [features_loss[2]]
        if pred in cache:
            if len(cache[pred]) < shot_capacity:
                cache[pred].append(item)
            elif features_loss[1] < cache[pred][-1][1]:
                cache[pred][-1] = item
            cache[pred] = sorted(cache[pred], key=operator.itemgetter(1))
        else:
            cache[pred] = [item]


STREAM_STARTS = set()   # steps where a new domain starts; used only by the oracle policy
RETENTION_POLICIES = ('fifo', 'decay', 'adaptive')


class RetentionState:
    """Clocks of one cache for the decay / adaptive policies.

    d_c only changes when class c receives a sample, so A_c is integrated lazily at those events:
    A_c(t) = A_c(t_last) + lambda_c * (t - t_last), identical to adding lambda_c at every step.
    """
    def __init__(self, ret_cfg):
        self.policy = ret_cfg['policy']
        self.p = ret_cfg.get(self.policy, {})
        self.A, self.last, self.d, self.recent = {}, {}, {}, {}

    def clock(self, c, t):
        if self.policy == 'fifo':
            return 0.0
        if self.policy == 'decay':
            return self.p['lam0'] * t
        lam = self.p['lam0'] + self.p['kappa'] * max(0.0, self.d.get(c, 0.0) - self.p['delta'])
        return self.A.get(c, 0.0) + lam * (t - self.last.get(c, t))

    def observe(self, c, feature, t):
        """New sample for class c at step t: advance its clock, update its recent-feature EMA."""
        self.A[c], self.last[c] = self.clock(c, t), t
        if self.policy == 'adaptive':
            f, m = feature.float().view(-1), self.p['momentum']
            self.recent[c] = f if c not in self.recent else m * self.recent[c] + (1 - m) * f

    def update_discrepancy(self, cache, c):
        if self.policy == 'adaptive' and cache.get(c):
            memory = torch.cat([item[0] for item in cache[c]], dim=0).float().mean(0)
            self.d[c] = float(1 - F.cosine_similarity(self.recent[c], memory, dim=0))


def update_cache_retention(cache, pred, features_loss, shot_capacity, include_prob_map=False,
                           state=None, t=0, entropy=0.0):
    """Like update_cache, but a full queue drops the entry chosen by the retention policy.

    Entries keep TDA's layout ([features, loss] or [features, loss, prob_map]) plus one dict at the
    end with insertion time, clock at insertion and reliability; compute_cache_logits ignores it.
    """
    with torch.no_grad():
        item = features_loss if not include_prob_map else features_loss[:2] + [features_loss[2]]
        state.observe(pred, item[0], t)
        meta = {'t': t, 'a': state.A[pred], 'r': 1.0 - entropy}
        item = item + [meta]
        queue = cache.setdefault(pred, [])
        if len(queue) < shot_capacity:
            queue.append(item)
        elif state.policy == 'fifo':
            queue[min(range(len(queue)), key=lambda j: queue[j][-1]['t'])] = item
        else:
            now = state.A[pred]
            scores = [e[-1]['r'] * math.exp(-(now - e[-1]['a'])) for e in queue]
            worst = min(range(len(queue)), key=lambda j: (scores[j], queue[j][-1]['t']))
            if meta['r'] > scores[worst]:
                queue[worst] = item
        state.update_discrepancy(cache, pred)


def compute_cache_logits(image_features, cache, alpha, beta, clip_weights, neg_mask_thresholds=None):
    """Compute logits using positive/negative cache."""
    with torch.no_grad():
        cache_keys = []
        cache_values = []
        for class_index in sorted(cache.keys()):
            for item in cache[class_index]:
                cache_keys.append(item[0])
                if neg_mask_thresholds:
                    cache_values.append(item[2])
                else:
                    cache_values.append(class_index)

        cache_keys = torch.cat(cache_keys, dim=0).permute(1, 0)
        if neg_mask_thresholds:
            cache_values = torch.cat(cache_values, dim=0)
            cache_values = (((cache_values > neg_mask_thresholds[0]) & (cache_values < neg_mask_thresholds[1])).type(torch.int8)).cuda().half()
        else:
            cache_values = (F.one_hot(torch.Tensor(cache_values).to(torch.int64), num_classes=clip_weights.size(1))).cuda().half()

        affinity = image_features @ cache_keys
        cache_logits = ((-1) * (beta - beta * affinity)).exp() @ cache_values
        return alpha * cache_logits

def run_test_tda(pos_cfg, neg_cfg, loader, clip_model, clip_weights, ret_cfg=None):
    with torch.no_grad():
        pos_cache, neg_cache, accuracies = {}, {}, []
        policy = (ret_cfg or {}).get('policy', 'entropy')
        if policy in RETENTION_POLICIES:
            pos_state, neg_state = RetentionState(ret_cfg), RetentionState(ret_cfg)
        
        #Unpack all hyperparameters
        pos_enabled, neg_enabled = pos_cfg['enabled'], neg_cfg['enabled']
        if pos_enabled:
            pos_params = {k: pos_cfg[k] for k in ['shot_capacity', 'alpha', 'beta']}
        if neg_enabled:
            neg_params = {k: neg_cfg[k] for k in ['shot_capacity', 'alpha', 'beta', 'entropy_threshold', 'mask_threshold']}

        #Test-time adaptation
        for i, (images, target) in enumerate(tqdm(loader, desc='Processed test images: ')):
            image_features, clip_logits, loss, prob_map, pred = get_clip_logits(images ,clip_model, clip_weights)
            target, prop_entropy = target.cuda(), get_entropy(loss, clip_weights)

            if policy == 'oracle' and i in STREAM_STARTS:
                pos_cache, neg_cache = {}, {}

            if pos_enabled:
                if policy in RETENTION_POLICIES:
                    update_cache_retention(pos_cache, pred, [image_features, loss], pos_params['shot_capacity'], False, pos_state, i, prop_entropy)
                else:
                    update_cache(pos_cache, pred, [image_features, loss], pos_params['shot_capacity'])

            if neg_enabled and neg_params['entropy_threshold']['lower'] < prop_entropy < neg_params['entropy_threshold']['upper']:
                if policy in RETENTION_POLICIES:
                    update_cache_retention(neg_cache, pred, [image_features, loss, prob_map], neg_params['shot_capacity'], True, neg_state, i, prop_entropy)
                else:
                    update_cache(neg_cache, pred, [image_features, loss, prob_map], neg_params['shot_capacity'], True)

            final_logits = clip_logits.clone()
            if pos_enabled and pos_cache:
                final_logits += compute_cache_logits(image_features, pos_cache, pos_params['alpha'], pos_params['beta'], clip_weights)
            if neg_enabled and neg_cache:
                final_logits -= compute_cache_logits(image_features, neg_cache, neg_params['alpha'], neg_params['beta'], clip_weights, (neg_params['mask_threshold']['lower'], neg_params['mask_threshold']['upper']))

                
            acc = cls_acc(final_logits, target)  
            accuracies.append(acc)
            wandb.log({"Averaged test accuracy": sum(accuracies)/len(accuracies)}, commit=True)

            if i%1000==0:
                print("---- TDA's test accuracy: {:.2f}. ----\n".format(sum(accuracies)/len(accuracies)))
        print("---- TDA's test accuracy: {:.2f}. ----\n".format(sum(accuracies)/len(accuracies)))   
        return sum(accuracies)/len(accuracies)



def main():
    args = get_arguments()
    config_path = args.config

    # Initialize CLIP model
    clip_model, preprocess = clip.load(args.backbone)
    clip_model.eval()

    # Set random seed
    random.seed(1)
    torch.manual_seed(1)

    if args.wandb:
        date = datetime.now().strftime("%b%d_%H-%M-%S")
        group_name = f"{args.backbone}_{args.datasets}_{date}"
    
    # Run TDA on each dataset
    datasets = args.datasets.split('/')
    for dataset_name in datasets:
        print(f"Processing {dataset_name} dataset.")
        
        cfg = get_config_file(config_path, dataset_name)
        print("\nRunning dataset configurations:")
        print(cfg, "\n")
        
        test_loader, classnames, template = build_test_data_loader(dataset_name, args.data_root, preprocess)
        clip_weights = clip_classifier(classnames, template, clip_model)

        if args.wandb:
            run_name = f"{dataset_name}"
            run = wandb.init(project="ETTA-CLIP", config=cfg, group=group_name, name=run_name)

        acc = run_test_tda(cfg['positive'], cfg['negative'], test_loader, clip_model, clip_weights, cfg.get('retention'))

        if args.wandb:
            wandb.log({f"{dataset_name}": acc})
            run.finish()

if __name__ == "__main__":
    main()