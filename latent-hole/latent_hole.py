"""Latent Hole: training-free test-time adaptation of a frozen CLIP.

Like DOTA (dota/dota.py), we fit one Gaussian per class online, using CLIP's zero-shot
probabilities as soft labels. DOTA turns the Gaussians into LDA scores and adds them to CLIP's
logits. We instead read the Gaussians as a density landscape in the embedding space,

    p(x) = sum_k pi_k N(x; mu_k, Sigma_k),

move the CLIP image embedding uphill (gradient ascent on log p), and classify the moved embedding
with CLIP's text classifier: logits = 100 * x' @ clip_weights.

The gradient has a closed form:

    grad log p(x) = sum_k r_k(x) Lambda_k (mu_k - x),   r_k = softmax_k(log N(x; mu_k, Sigma_k) + log pi_k)

so no autograd is needed. With a shared covariance (DOTA's choice) it reduces to
Lambda (m - x), where m = sum_k r_k mu_k. With a temperature tau in the softmax, the step is the
gradient of tau * logsumexp(log-densities / tau) instead.
"""
import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from tqdm import tqdm

import clip
from utils import build_test_data_loader, clip_classifier, cls_acc, get_clip_logits_aug, get_config_file


def setup_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


class GaussianLandscape:
    """Online class Gaussians (same estimator as DOTA) plus the gradient-ascent shift.

    Everything is kept in float32 (DOTA mixes fp16 and fp32).
    """

    def __init__(self, num_classes, dim, sigma, epsilon, cov='shared', mu0=None, c0=1.0, device='cuda'):
        """mu0: (K, d) initial means (None = 0.001 everywhere, as DOTA; e.g. the text embeddings).
        c0: pseudo-count of mu0 in the running mean of the means only, i.e. how many images the
        initial mean is worth. The covariances keep DOTA's pseudo-count of 1, so c0 changes only
        the prior on the means. mu0=None and c0=1 give exactly DOTA's estimator.
        """
        assert cov in ('shared', 'class')
        self.K, self.d = num_classes, dim
        self.epsilon = epsilon
        self.cov = cov
        self.device = device
        if mu0 is None:
            self.mu = torch.full((num_classes, dim), 0.001, device=device)
        else:
            self.mu = mu0.float().to(device).clone()
        # c: DOTA's count (1 pseudo-sample + soft mass seen), weights the covariance update, the
        # prior pi_k and DOTA's fusion weight. c_mu: same, but starting from c0, weights the means.
        self.c = torch.ones(num_classes, device=device)
        self.c_mu = torch.full((num_classes,), float(c0), device=device)
        self.Sigma = sigma * torch.eye(dim, device=device).repeat(num_classes, 1, 1)
        self.update()

    @torch.no_grad()
    def fit(self, x, y):
        """Soft-label running update of means and covariances (DOTA's `fit`).

        x: (V, d) image features, y: (V, K) CLIP probabilities.
        """
        x, y = x.float(), y.float()
        n = y.sum(0)                                         # (K,) mass each class receives
        diff = x[:, None, :] - self.mu[None]                 # (V, K, d), old means as in DOTA
        delta = torch.einsum('vki,vkj->kij', y[..., None] * diff, diff)
        w = self.c[:, None, None]
        self.Sigma = (w * self.Sigma + delta) / (w + n[:, None, None])
        self.mu = (y.T @ x + self.c_mu[:, None] * self.mu) / (self.c_mu + n)[:, None]
        self.c = self.c + n
        self.c_mu = self.c_mu + n

    @torch.no_grad()
    def update(self):
        """Regularized inverses (DOTA's `update`), plus per-class ones when cov='class'."""
        eye = torch.eye(self.d, device=self.device)
        self.Sigma_bar = (1 - self.epsilon) * self.Sigma.mean(0) + self.epsilon * eye
        self.Lambda = torch.linalg.inv(self.Sigma_bar)
        # Mean eigenvalue of Lambda: rescales the plain gradient so eta has a similar scale
        # with both preconditioners.
        self.lambda_scale = self.Lambda.diagonal().mean()
        if self.cov == 'class':
            Sk = (1 - self.epsilon) * self.Sigma + self.epsilon * eye
            self.Lambda_k = torch.linalg.inv(Sk)             # (K, d, d)
            self.logdet_k = torch.linalg.slogdet(Sk)[1]      # (K,)

    @torch.no_grad()
    def lda_scores(self, x):
        """DOTA's `predict`: x^T Lambda mu_k - 1/2 mu_k^T Lambda mu_k, shape (B, K)."""
        W = self.mu @ self.Lambda                            # (K, d), rows Lambda mu_k
        return x @ W.T - 0.5 * (W * self.mu).sum(1)

    @torch.no_grad()
    def shift(self, x, eta, steps=1, tau=1.0, precond='sigma', use_prior=False):
        """Move x (B, d) uphill on log p.

        Returns the moved, renormalized embedding and the responsibilities r (B, K) of the first
        step (for the diagnostics in the log).
        """
        log_prior = torch.log(self.c / self.c.sum()) if use_prior else 0.
        r_first = None
        for _ in range(steps):
            if self.cov == 'shared':
                # log N(x; mu_k, Sigma) up to a term equal for all classes: the LDA scores.
                scores = self.lda_scores(x)
                r = torch.softmax((scores + log_prior) / tau, dim=-1)        # (B, K)
                if precond == 'sigma':
                    step = r @ self.mu - x                    # Sigma * Lambda (m - x)
                else:
                    step = (r @ self.mu - x) @ self.Lambda / self.lambda_scale
            else:
                diff = x[:, None, :] - self.mu[None]                          # (B, K, d)
                t = torch.einsum('bki,kij->bkj', diff, self.Lambda_k)         # Lambda_k (x - mu_k)
                scores = -0.5 * (t * diff).sum(-1) - 0.5 * self.logdet_k      # log N + const
                r = torch.softmax((scores + log_prior) / tau, dim=-1)
                grad = -(r[..., None] * t).sum(1)                             # sum_k r_k Lambda_k (mu_k - x)
                if precond == 'sigma':
                    step = grad @ self.Sigma_bar
                else:
                    step = grad / self.lambda_scale
            if r_first is None:
                r_first = r
            x = x + eta * step
            x = x / x.norm(dim=-1, keepdim=True)
        return x, r_first


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs', help='Folder with one yaml per dataset.')
    parser.add_argument('--datasets', default='I', help='Datasets separated by "/". Example: I/A/V/R/S')
    parser.add_argument('--data-root', dest='data_root', default='./dataset/')
    parser.add_argument('--backbone', default='ViT-B/16', choices=['ViT-B/16', 'RN50'])
    parser.add_argument('--log-path', dest='log_path', default='./log',
                        help='Folder for the .log file and results.jsonl. Empty string = stdout only (cluster jobs).')
    parser.add_argument('--seed', type=int, default=1)
    # Overrides of the yaml values (for sweeps). None = keep the yaml value.
    parser.add_argument('--eta', type=float, help='Max step size of the shift.')
    parser.add_argument('--warmup', type=float, help='Images per class before eta reaches its max.')
    parser.add_argument('--steps', type=int, help='Gradient steps per image.')
    parser.add_argument('--tau', type=float, help='Softmax temperature of the responsibilities.')
    parser.add_argument('--precond', choices=['sigma', 'identity'])
    parser.add_argument('--cov', choices=['shared', 'class'])
    parser.add_argument('--use-prior', dest='use_prior', type=int, choices=[0, 1])
    parser.add_argument('--init-mean', dest='init_mean', choices=['const', 'text'],
                        help='Initial class means: const (0.001, as DOTA) | text (CLIP text embeddings).')
    parser.add_argument('--c0', type=float, help='Pseudo-count of the initial means (images they are worth).')
    return parser.parse_args()


OVERRIDABLE = ['eta', 'warmup', 'steps', 'tau', 'precond', 'cov', 'use_prior', 'init_mean', 'c0']


def setup_logger(log_path, name):
    """Log to stdout and, if log_path is set, to a file (DOTA logs only to a file and can lose it)."""
    logger = logging.getLogger('latent_hole')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter('%(asctime)s %(message)s')
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_path:
        os.makedirs(log_path, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(log_path, name + '.log')))
    for h in handlers:
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def mean(v):
    return sum(v) / len(v)


def collapse_stats(counts):
    """How spread the predictions are: number of distinct classes predicted, share of the top one (%)."""
    return int((counts > 0).sum()), 100. * counts.max().item() / counts.sum().item()


def run_test(cfg, loader, clip_model, clip_weights, landscape, logger, dota_landscape=None, log_every=1000):
    """One online pass. Also tracks CLIP zero-shot and DOTA on the same stream, for reference.

    dota_landscape: Gaussians used for the DOTA reference, kept with DOTA's own initialization
    when ours differs (e.g. means from the text). None = the same Gaussians as ours.

    Returns (accuracies, diagnostics). Accuracies: clip, dota, latent_hole, and khat = accuracy of
    the class with the largest responsibility (the mean the shift pulls towards; with tau=1 the pure
    LDA prediction). Diagnostics (all in %, means over the stream so far):
      khat=clip / khat=dota  how often khat agrees with CLIP / DOTA's prediction
      text(mu)=khat          how often the text classifier reads the target mean mu_khat as khat
                             (low = the text cannot read the image means: modality gap)
      ours=khat              how often our final prediction is khat (how much of the Gaussians'
                             choice reaches the output)
      ours!=clip             how often the shift changes CLIP's prediction
      fix / break            changed predictions that turn wrong->right / right->wrong
                             (as % of all images: latent_hole - clip = fix - break)
      r_max / r_ent          mean largest responsibility / mean entropy of r normalized by log K
                             (100 = uniform, 0 = one-hot)
      eta_t                  current step size (warm-up)
      ours_cls / ours_top    distinct classes predicted by latent_hole / share of the most frequent
      clip_cls / clip_top    same for CLIP (to compare against: a collapse shows up as top >> clip_top)
    """
    K = clip_weights.shape[1]
    W_text = clip_weights.float()
    accs = {'clip': [], 'dota': [], 'latent_hole': [], 'khat': []}
    diag = {'khat=clip': [], 'khat=dota': [], 'text(mu)=khat': [], 'ours=khat': [],
            'ours!=clip': [], 'fix': [], 'break': [],
            'r_max': [], 'r_ent': []}
    counts = {'ours': torch.zeros(K, device='cuda'), 'clip': torch.zeros(K, device='cuda')}

    def diagnostics(eta_t):
        out = {k: mean(v) for k, v in diag.items()}
        out['eta_t'] = eta_t
        for name, c in counts.items():
            out[name + '_cls'], out[name + '_top'] = collapse_stats(c)
        return out

    with torch.no_grad():
        for i, (images, target) in enumerate(tqdm(loader, desc='Processed test images: ')):
            # 1 view (cross-domain) or the 6 most confident of 64 AugMix views (OOD), as in DOTA.
            feats, clip_logits, _, prob_map, _ = get_clip_logits_aug(images, clip_model, clip_weights)
            feats, target = feats.float(), target.cuda()
            x = feats.mean(0, keepdim=True)

            # Latent Hole: step size grows from 0 to eta over the first `warmup` images per class,
            # because the Gaussians start flat and uninformative.
            seen_per_class = i / K
            eta_t = cfg['eta'] * (min(1.0, seen_per_class / cfg['warmup']) if cfg['warmup'] > 0 else 1.0)
            x_new, r = landscape.shift(x / x.norm(dim=-1, keepdim=True), eta_t, steps=cfg['steps'],
                                       tau=cfg['tau'], precond=cfg['precond'], use_prior=bool(cfg['use_prior']))
            ours_logits = 100. * x_new @ W_text

            # DOTA reference: fusion of the LDA scores into CLIP's logits.
            dl = dota_landscape if dota_landscape is not None else landscape
            dota_w = torch.clamp(cfg['dota_rho'] * dl.c.mean() / feats.size(0), max=cfg['dota_eta'])
            dota_logits = clip_logits.float() + dota_w * dl.lda_scores(x)

            accs['clip'].append(cls_acc(clip_logits, target))
            accs['dota'].append(cls_acc(dota_logits, target))
            accs['latent_hole'].append(cls_acc(ours_logits, target))
            accs['khat'].append(cls_acc(r, target))

            # Diagnostics (batch of 1 image: index 0).
            y = target[0].item()
            p_clip, p_dota = clip_logits.argmax(-1)[0].item(), dota_logits.argmax(-1)[0].item()
            p_ours, khat = ours_logits.argmax(-1)[0].item(), r.argmax(-1)[0].item()
            diag['khat=clip'].append(100. * (khat == p_clip))
            diag['khat=dota'].append(100. * (khat == p_dota))
            # Means as used by this step's shift (the fit below comes after).
            text_mu = (landscape.mu[khat] @ W_text).argmax().item()
            diag['text(mu)=khat'].append(100. * (text_mu == khat))
            diag['ours=khat'].append(100. * (p_ours == khat))
            diag['ours!=clip'].append(100. * (p_ours != p_clip))
            diag['fix'].append(100. * (p_ours != p_clip and p_ours == y))
            diag['break'].append(100. * (p_ours != p_clip and p_clip == y))
            diag['r_max'].append(100. * r.max().item())
            r_ent = -(r * torch.log(r.clamp_min(1e-12))).sum().item() / np.log(K)
            diag['r_ent'].append(100. * r_ent)
            counts['ours'][p_ours] += 1
            counts['clip'][p_clip] += 1

            # Update the Gaussians with CLIP's zero-shot probabilities (never with our own output).
            landscape.fit(feats, prob_map)
            landscape.update()
            if dota_landscape is not None:
                dota_landscape.fit(feats, prob_map)
                dota_landscape.update()

            if (i + 1) % log_every == 0:
                logger.info('[%d] ' % (i + 1) + ' | '.join(
                    '%s %.2f' % (k, mean(v)) for k, v in accs.items()))
                logger.info('[%d] diag ' % (i + 1) + ' | '.join(
                    ('%s %.2f' if isinstance(v, float) else '%s %d') % (k, v)
                    for k, v in diagnostics(eta_t).items()))

    return {k: mean(v) for k, v in accs.items()}, diagnostics(eta_t)


def main():
    args = get_arguments()
    clip_model, preprocess = clip.load(args.backbone)
    clip_model.eval()
    date = datetime.now().strftime('%b%d_%H-%M-%S')
    logger = setup_logger(args.log_path, f"{args.backbone.replace('/', '_')}_{date}")

    for dataset_name in args.datasets.split('/'):
        setup_seeds(args.seed)
        cfg = get_config_file(args.config, dataset_name)
        for key in OVERRIDABLE:
            if getattr(args, key) is not None:
                cfg[key] = getattr(args, key)
        logger.info(f'Processing {dataset_name} with config {cfg}')

        test_loader, classnames, template = build_test_data_loader(dataset_name, args.data_root, preprocess)
        clip_weights = clip_classifier(classnames, template, clip_model)
        K, d = clip_weights.shape[1], clip_weights.shape[0]
        mu0 = clip_weights.T if cfg['init_mean'] == 'text' else None   # text embeddings, (K, d)
        landscape = GaussianLandscape(num_classes=K, dim=d, sigma=cfg['sigma'], epsilon=cfg['epsilon'],
                                      cov=cfg['cov'], mu0=mu0, c0=cfg['c0'])
        # The DOTA reference needs DOTA's own Gaussians when ours start differently.
        dota_landscape = None
        if cfg['init_mean'] != 'const' or cfg['c0'] != 1:
            dota_landscape = GaussianLandscape(num_classes=K, dim=d, sigma=cfg['sigma'],
                                               epsilon=cfg['epsilon'], cov='shared')

        acc, diag = run_test(cfg, test_loader, clip_model, clip_weights, landscape, logger, dota_landscape)
        logger.info(f'{dataset_name} results: {acc}')
        logger.info(f'{dataset_name} diagnostics: {diag}')
        print(f"---- Latent Hole's test accuracy on {dataset_name}: {acc['latent_hole']:.2f} "
              f"(CLIP {acc['clip']:.2f}, DOTA {acc['dota']:.2f}). ----")

        # One json line per run, so sweeps can be collected with a single file.
        if not args.log_path:
            continue
        with open(os.path.join(args.log_path, 'results.jsonl'), 'a') as f:
            f.write(json.dumps({'dataset': dataset_name, 'backbone': args.backbone, 'seed': args.seed,
                                'date': date, 'config': cfg, **acc, 'diagnostics': diag}) + '\n')


if __name__ == '__main__':
    main()
