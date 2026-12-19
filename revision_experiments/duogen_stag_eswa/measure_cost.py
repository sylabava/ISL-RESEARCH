"""Parameters, GFLOPs and CPU throughput of the compared models, all on one machine.

Purpose : like-for-like cost numbers for the model-size section.
Inputs  : argv[1:] = model kinds (default: stag chanpre conv4 liteformer resnet12 resnet18)
Outputs : prints one line per model; writes cost.json in the working directory.
Method  : GFLOPs per image with torch.utils.flop_counter.FlopCounterMode (batch 1).
          Throughput: batches of 30 images, eval mode, float32, 4 CPU threads,
          10 warm-up batches, then the median of 30 timed batches.
"""
import json, sys, time
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
import duogen_exp as D

torch.set_num_threads(4)
kinds = sys.argv[1:] or ["stag", "chanpre", "conv4", "liteformer", "resnet12", "resnet18"]
out = {}
for k in kinds:
    m = D.ProtoModel(k).eval()
    x84, x112 = torch.rand(1, 3, 84, 84), torch.rand(1, 3, 112, 112)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            m.embed(x84, x112)
        gf = fc.get_total_flops() / 1e9
        b84, b112 = torch.rand(30, 3, 84, 84), torch.rand(30, 3, 112, 112)
        for _ in range(10):
            m.embed(b84, b112)
        ts = []
        for _ in range(30):
            t = time.perf_counter(); m.embed(b84, b112); ts.append(time.perf_counter() - t)
    out[k] = dict(params=sum(p.numel() for p in m.parameters()), gflops=float(gf), fps=float(30 / np.median(ts)))
    print(f"{k:11s} params {out[k]['params']:>10,}  GFLOPs {gf:.4f}  CPU {out[k]['fps']:.1f} img/s", flush=True)
json.dump(out, open("cost.json", "w"), indent=1)
