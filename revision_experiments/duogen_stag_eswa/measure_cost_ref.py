"""Parameters, GFLOPs and CPU throughput of large reference backbones (timm), same method as measure_cost.py.

Purpose : speed of the large pretrained-style transformers named in the introduction, measured on
          the same CPU as our models. Weights are random: speed does not depend on the weights.
Inputs  : argv[1:] = timm model names (default: vit_base_patch16_224 swin_tiny_patch4_window7_224)
Outputs : prints one line per model; writes cost_ref.json in the working directory.
Method  : backbone only (num_classes=0), 224x224 input, GFLOPs with FlopCounterMode (batch 1),
          throughput with batches of 30, float32, 4 threads, 10 warm-up batches, median of 30 batches.
"""
import json, sys, time
import numpy as np
import timm
import torch
from torch.utils.flop_counter import FlopCounterMode

torch.set_num_threads(4)
names = sys.argv[1:] or ["vit_base_patch16_224", "swin_tiny_patch4_window7_224"]
out = {}
for n in names:
    m = timm.create_model(n, pretrained=False, num_classes=0).eval()
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            m(torch.rand(1, 3, 224, 224))
        gf = fc.get_total_flops() / 1e9
        b = torch.rand(30, 3, 224, 224)
        for _ in range(10):
            m(b)
        ts = []
        for _ in range(30):
            t = time.perf_counter(); m(b); ts.append(time.perf_counter() - t)
    out[n] = dict(params=sum(p.numel() for p in m.parameters()), gflops=float(gf), fps=float(30 / np.median(ts)))
    print(f"{n:30s} params {out[n]['params']:>11,}  GFLOPs {gf:.3f}  CPU {out[n]['fps']:.1f} img/s", flush=True)
json.dump(out, open("cost_ref.json", "w"), indent=1)
