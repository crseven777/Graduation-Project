# W2 Part 2 — native LeRobot expert datasets

Runtime: `/home/wll/miniconda3/envs/openarm_il/bin/python`, Python 3.10.22,
LeRobot 0.4.4, MuJoCo 3.17.0, PyTorch 2.10.0+cu128, TorchCodec 0.10.0.
No packages installed.

## Installed API and schema

The implementation was checked against the installed source at
`lerobot/datasets/lerobot_dataset.py` and `video_utils.py` before coding.

- `LeRobotDataset.create(repo_id, fps, features, root=..., robot_type=...,
  use_videos=True, vcodec="h264", encoder_threads=2)` requires a nonexistent root.
  Schema version is **v3.0**, independent of the package's 0.4.4 version.
- `add_frame({"observation.images.top": uint8_HWC_RGB,
  "observation.state": float32_vector, "action": float32_vector,
  "task": instruction})` generates frame indices and `timestamp=frame_index/fps`.
  The method mutates its input dictionary; the collector supplies a fresh one.
- `save_episode()` writes vectors/metadata and encodes/concatenates video. Only
  successful episodes without warnings reach `add_frame` or `save_episode`.
- `finalize()` closes both data and episode-metadata Parquet writers. It is
  mandatory before reading. Collection marks the manifest complete afterward.
- `LeRobotDataset(repo_id=..., root=local_dataset_dir)` loads directly from disk.
  `dataset[i]` decodes RGB through the installed default **TorchCodec** backend,
  returning **float32 CHW in [0,1]**. Vectors are float32 tensors; index fields are
  int64 tensors. Bulk `hf_dataset[:]` returns lists of tensors in this version.
- The three supplied features are video `[224,224,3]`, state `[16]` float32, and
  action `[16]` float32. Both vectors use `openarm_v1.yaml` channel joint names.
  Native fields add timestamp (float32), frame_index, episode_index, index, and
  task_index (int64). Video RGB is H.264/yuv420p, without depth or audio.
- Native files are `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`,
  `meta/episodes/chunk-*/file-*.parquet`, `data/chunk-*/file-*.parquet`, and
  `videos/observation.images.top/chunk-*/file-*.mp4`. Multiple episodes share files;
  native episode metadata holds row bounds and video timestamp offsets.

## Recording contract

`configs/lerobot_collection.yaml` selects task YAMLs/instructions, encoding, retry,
and inspection settings. Joint names/bounds, camera shape, FPS, spawn ranges, and
expert behavior come from the existing robot/base/task YAMLs. The collector also
checks the loaded scene's control period and actuator bounds against YAML.

Each row stores **(obs_t RGB, obs_t state, actual action_t)**. The observation is
captured before stepping; the action is copied from `step(...).info["action"]`
after environment clamping. There is no terminal observation without an action.
All control ticks are recorded at **20 Hz simulation time**, regardless of render
wall time. An independent seed-0 rollout reproduced every stored state/action
exactly for both smoke datasets (163 T1 / 240 T2 frames).

At most one episode is buffered in RAM. Failed attempts are discarded and recorded
with reason, seed, steps, object positions, and warning counters in the manifest.
Unexpected errors propagate; exhausted attempts exit with an error and leave
`complete=false`. `--overwrite` only removes an empty directory or a dataset with
this collector's manifest. No Hub uploads occur.

Mesa llvmpipe is the available renderer on this host; the NVIDIA driver is
unavailable. Shared camera YAML disables shadows/reflections and multisampling to
reduce CPU render time. The same RGB settings apply to later rollout evaluation;
simulation/contact physics is unchanged.

## Reproduce

Run from the repository root. Replace `50` with `2`, and use separate output/repo
IDs, for the smoke collection. `--max-attempts` includes successful attempts.

```bash
PY=/home/wll/miniconda3/envs/openarm_il/bin/python
LP_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PY" scripts/collect_lerobot_dataset.py \
  --task t1 --num-episodes 50 --seed 0 --max-attempts 100 \
  --output-dir data/lerobot/t1_pick_place --repo-id local/t1_pick_place
LP_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PY" scripts/collect_lerobot_dataset.py \
  --task t2 --num-episodes 50 --seed 0 --max-attempts 100 \
  --output-dir data/lerobot/t2_bimanual_handover --repo-id local/t2_bimanual_handover
OMP_NUM_THREADS=2 "$PY" scripts/inspect_lerobot_dataset.py \
  --dataset-dir data/lerobot/t1_pick_place --repo-id local/t1_pick_place \
  --sample-out outputs/w2_part2/t1_dataset_sample.png \
  --preview-video outputs/w2_part2/t1_dataset_preview.mp4
OMP_NUM_THREADS=2 "$PY" scripts/inspect_lerobot_dataset.py \
  --dataset-dir data/lerobot/t2_bimanual_handover --repo-id local/t2_bimanual_handover \
  --sample-out outputs/w2_part2/t2_dataset_sample.png \
  --preview-video outputs/w2_part2/t2_dataset_preview.mp4
```

Inspection checks metadata/manifest counts, all vector values and V1 action
bounds (allowing only float32 rounding), contiguous indices/timestamps, four
native decoded samples per episode, every stored video's frame count and timing,
nonblank decoded RGB, and a PyTorch DataLoader batch. PNGs and the full episode-0
previews are produced from `dataset[i]`, rather than direct video-file playback.
An inspection JSON report accompanies each requested sample PNG.

The inspector enforces offline loading and defaults Hugging Face's writable cache
to `outputs/.cache/huggingface/datasets`. This sandbox blocks worker IPC sockets;
the verified DataLoader therefore uses zero workers. Set `inspection.dataloader_workers`
to 2 on the training host to verify multiprocessing there. Inspection settings
may change independently; recording config changes are detected against manifest
snapshots. Training/gradient execution is outside this dataset verification.

`data/` and `outputs/` are already ignored by Git, including smoke datasets,
manifests, cache, samples, logs, and preview videos.

## Completed collection and inspection

Two-episode smoke datasets passed first: T1 324 frames, T2 475 frames. The
finalized 50-episode runs both used seeds 0–49, with no rejected attempts and
zero MuJoCo warnings. T2's initial interrupted run was replaced before this run.

| Dataset under `data/lerobot/` | Attempts / saved | Frames | Steps min / mean / max | File bytes (MiB) |
| --- | --- | --- | --- | --- |
| `t1_pick_place` | 50 / 50 | 8,113 | 160 / 162.26 / 173 | 15,074,035 (14.38) |
| `t2_bimanual_handover` | 50 / 50 | 11,919 | 235 / 238.38 / 248 | 22,873,224 (21.81) |

Both final inspections passed schema, all state/action finite-value checks,
V1 ctrl_range bounds, manifest/count/index/timestamp consistency, 200 native
decoded samples per dataset, every stored video frame (20,032 total), nonblank
RGB, and a float32 `[8,3,224,224]` PyTorch batch. Episode-0 previews contain
163 T1 / 240 T2 decoded frames at 20 FPS.

Artifacts in `outputs/w2_part2/`: `t1_dataset_sample.png`,
`t2_dataset_sample.png`, `t1_dataset_preview.mp4`, `t2_dataset_preview.mp4`,
the two `*_dataset_sample.inspection.json` reports, and collection/inspection logs.
Each dataset root includes `collection_manifest.json` with seeds, attempts,
episode lengths, spawn/final object positions, warning counts, and config snapshots.
Syntax checks and `git diff --check` passed; `git ls-files -- data outputs` and
`git status --short -- data outputs` are empty.
