# DuoGen-STAG experiments (3000-episode protocol)

Code and result logs for the DuoGen-STAG paper (ISL Real-Life Words V2 and ASL Finger Spelling Dataset A).
All models are trained for 3000 episodes with AdamW and a cosine schedule. The checkpoint is selected on the validation split.

## Files

| File | What it does |
|---|---|
| `prep_cache.py` | Reads a dataset folder and writes an npz with 84x84 and 112x112 images, class and signer labels |
| `duogen_exp.py` | Trains and tests one model for one seed (all regimes, N in {2,3,5}, K in {1,5,10,20}) and writes one JSON per job |
| `queue.sh` | Runs a file of commands on several GPUs |
| `make_tables.py` | Builds all paper tables from the JSON logs (`tables/`) |
| `aggregate.py` | Prints seed-level summaries and paired tests |
| `make_figures.py`, `make_figures2.py` | Paper figures |
| `hand_masks.py`, `gate_vs_hand.py` | MediaPipe hand masks and the gate-versus-hand test |
| `measure_cost.py`, `measure_cost_ref.py` | Parameters, GFLOPs and CPU throughput (our models; ViT-B/16 and Swin-T from timm) |
| `cost_cpu_m5.json`, `cost_ref_m5.json` | CPU throughput used in the paper (Apple M5 CPU, 4 threads, batch 30, median of 3 runs) |
| `results/run_logs.tar.gz` | All per-run JSON logs used in the paper |
| `tables/` | The generated tables and `numbers.txt` |

## Run

```bash
python prep_cache.py isl <path to ISL dataset> cache_isl.npz
python duogen_exp.py --cache cache_isl.npz --dataset isl --model stag --seed 42 \
    --episodes 100 --interventions --out runs --iters 3000 --opt adamw --cosine --select val
python make_tables.py runs tables
```

Models: `stag` (DuoGen-STAG), `chanpre`, `channel`, `nogate`, `spatial1`, `stag5`, `score`, `conv4`, `liteformer`, `vittiny`, `resnet12`, `resnet18`, and the pairs `*_vt`, `*_r12`.
Seeds used: 42, 100, 1234, 2024, 1, 2, 3, 4, 5, 7.

To rebuild the tables from the released logs:

```bash
mkdir runs && tar -xzf results/run_logs.tar.gz -C runs
python make_tables.py runs tables
```

Extra packages: `timm` (for `measure_cost_ref.py`) and `mediapipe` (for `hand_masks.py`).
