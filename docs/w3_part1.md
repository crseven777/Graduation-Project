# W3 Part 1 — offline ACT training and rollout

Run from the repository root with the W2 datasets and LeRobot 0.4.4.
The default ResNet18 initialization uses the cached torchvision ImageNet weights.

```bash
PY=/home/wll/miniconda3/envs/openarm_il/bin/python
"$PY" scripts/train_act.py --task t1
"$PY" scripts/train_act.py --task t2
"$PY" benchmark/eval_act.py --task t2 --checkpoint-dir outputs/act/t2 \
    --episodes 30 --output-dir outputs/eval/t2 --save-video
```

Training defaults live in `configs/train_act.yaml`. For a CPU smoke run add
`--device cpu --num-workers 0 --no-amp --steps 4 --batch-size 4` and a separate
`--output-dir`. CUDA AMP uses bf16 when supported and scaled fp16 otherwise.
A CLI chunk-size override also sets the action queue length unless specified separately.

## Data scaling and generalization

```bash
for n in 10 25 50; do
    "$PY" scripts/train_act.py --task t2 --num-episodes "$n" --output-dir "outputs/act/t2_$n"
done
"$PY" benchmark/eval_act.py --task t2 --checkpoint-dir outputs/act/t2 \
    --episodes 2 --seed 1000 --temporal-ensemble-coeff 0.01 \
    --spawn-x-range 0.31 0.32 --spawn-y-range -0.17 -0.15 \
    --object-color 0.1 0.9 0.2 --object-scale 1.1 \
    --output-dir outputs/eval/t2_combined --save-video
```

For ablations, change one factor at a time and use separate output directories.
The first N episodes form nested subsets. LeRobot filters frames with `episodes=`
but keeps global `meta.stats`. Training pools the selected episode RGB statistics
with `aggregate_stats` and computes float64 state/action means and population
standard deviations from unpadded selected rows. This avoids cancellation on
constant joints. The dataset stays unchanged. ACT uses action offsets
`0..chunk_size-1` divided by FPS and LeRobot's `action_is_pad` mask.

## Outputs and interpretation

- Training writes `loss_log.csv`, `train_summary.json` and numbered
  `checkpoints/<step>/pretrained_model/` directories. Each holds the policy and
  both processor pipelines with their normalization tensors. Evaluation accepts
  the run root (latest saved step), numbered checkpoint or model directory.
  These are inference checkpoints without optimizer state.
- Without ensembling, ACT consumes up to `n_action_steps` predictions per chunk.
  Any supplied temporal coefficient enables inference every tick and sets this
  value to 1. Positive coefficients favor older predictions and zero gives
  uniform weights. Policy and processor state reset between episodes.
- `episodes.csv` and `summary.json` record outcomes across all episodes.
  Duration uses simulation time. Smoothness averages the L2 norm of second
  differences of executed, clamped commands. Latency includes RGB conversion,
  preprocessing, action selection (including queue hits) and postprocessing.
  Effective Hz is the reciprocal of mean per-tick inference time, excluding
  physics, rendering and encoding. Simulation control stays at 20 Hz.
- Spawn coordinates are world metres and colors are RGB in [0,1]. Uniform size
  changes preserve XML mass and recompile collision geometry and inertia.
