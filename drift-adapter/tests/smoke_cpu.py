"""End-to-end smoke run of tda_ctta.py on CPU (Mac), for code checks only, never for numbers.

TDA calls .cuda() and .half() everywhere; here .cuda() is a no-op and .half() gives fp32, so the
unchanged TDA code runs on CPU. CLIP weights are read from --clip-root instead of ~/.cache/clip.

    cd drift-adapter
    python tests/smoke_cpu.py --clip-root ../weights/clip -- --dataset cifar10c --data-root <fake> \
        --n-per-domain 20 --protocol recurring --rounds 2 --log-path ''
"""
import functools
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

if __name__ == "__main__":
    split = sys.argv.index("--")
    clip_root = sys.argv[sys.argv.index("--clip-root") + 1]
    sys.argv = [sys.argv[0]] + sys.argv[split + 1:]

    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.Tensor.half = lambda self, *a, **k: self.float()   # CPU: fp32 instead of fp16

    import tda_ctta  # puts tda/ on sys.path
    import clip
    import utils as tda_utils

    # TDA's cls_acc does float() on a 1-element array, which numpy >= 2.5 rejects (known quirk,
    # see CLAUDE.md; the cluster has numpy 1.26). Same value, Mac only.
    def cls_acc(output, target, topk=1):
        pred = output.topk(topk, 1, True, True)[1].t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        return 100 * float(correct[:topk].reshape(-1).float().sum()) / target.shape[0]
    tda_utils.cls_acc = cls_acc
    clip.load = functools.partial(clip.load, device="cpu", download_root=clip_root)
    os.environ.setdefault("SLURM_CPUS_PER_TASK", "0")   # no DataLoader workers on the Mac
    tda_ctta.main()
