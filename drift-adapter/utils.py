"""CLIP helpers copied from tda/utils.py, made device-agnostic (CPU works for smoke tests).

Logits, entropy and the AugMix view selection are the same as TDA's.
"""
import math

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

import clip
from datasets.augmix_ops import augmentations

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC


def get_entropy(loss, num_classes):
    """TDA's normalised entropy (natural-log entropy divided by log2 of the number of classes)."""
    return float(loss / math.log2(num_classes))


def softmax_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def avg_entropy(outputs):
    logits = outputs - outputs.logsumexp(dim=-1, keepdim=True)
    avg_logits = logits.logsumexp(dim=0) - np.log(logits.shape[0])
    min_real = torch.finfo(avg_logits.dtype).min
    avg_logits = torch.clamp(avg_logits, min=min_real)
    return -(avg_logits * torch.exp(avg_logits)).sum(dim=-1)


@torch.no_grad()
def clip_classifier(classnames, templates, clip_model, device):
    weights = []
    for name in classnames:
        texts = clip.tokenize([t.format(name.replace("_", " ")) for t in templates]).to(device)
        emb = clip_model.encode_text(texts)
        emb /= emb.norm(dim=-1, keepdim=True)
        emb = emb.mean(dim=0)
        weights.append(emb / emb.norm())
    return torch.stack(weights, dim=1)


@torch.no_grad()
def get_clip_logits(images, clip_model, clip_weights, device):
    """Same as TDA: with several views keep the 10% lowest-entropy ones and average them."""
    images = torch.cat(images, dim=0) if isinstance(images, list) else images
    feats = clip_model.encode_image(images.to(device))
    feats /= feats.norm(dim=-1, keepdim=True)
    logits = 100. * feats @ clip_weights
    if feats.size(0) > 1:
        ent = softmax_entropy(logits)
        # max(1, .): TDA keeps int(0.1 * views) views, i.e. none with < 10 views; same as TDA for 63
        sel = torch.argsort(ent, descending=False)[:max(1, int(ent.size(0) * 0.1))]
        out = logits[sel]
        feats = feats[sel].mean(0).unsqueeze(0)
        logits = out.mean(0).unsqueeze(0)
        loss = avg_entropy(out)
        prob = out.softmax(1).mean(0).unsqueeze(0)
    else:
        loss = softmax_entropy(logits)
        prob = logits.softmax(1)
    pred = int(logits.argmax(1)[0])
    return feats, logits, loss, prob, pred


# ---------------------------------------------------------------- AugMix views (TDA's OOD setting)
def _augmix(image, preprocess, severity=1):
    pre = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()])
    x_orig = pre(image)
    x = preprocess(x_orig)
    w = np.float32(np.random.dirichlet([1.0, 1.0, 1.0]))
    m = np.float32(np.random.beta(1.0, 1.0))
    mix = torch.zeros_like(x)
    for i in range(3):
        x_aug = x_orig.copy()
        for _ in range(np.random.randint(1, 4)):
            x_aug = np.random.choice(augmentations)(x_aug, severity)
        mix += w[i] * preprocess(x_aug)
    return m * x + (1 - m) * mix


class AugMixViews:
    """Original image + n AugMix views, as TDA's AugMixAugmenter(n_views=63, augmix=True)."""

    def __init__(self, n_views):
        self.n_views = n_views
        self.base = transforms.Compose([transforms.Resize(224, interpolation=BICUBIC),
                                        transforms.CenterCrop(224)])
        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711])])

    def __call__(self, x):
        x = x.convert("RGB")
        return [self.preprocess(self.base(x))] + [_augmix(x, self.preprocess) for _ in range(self.n_views)]
