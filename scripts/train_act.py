"""Train native LeRobot ACT offline on a local OpenArm demonstration dataset."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / "outputs/.cache/huggingface/datasets"))

import av
import numpy as np
import torch
from torch.utils.data import DataLoader
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import cycle
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.random_utils import set_seed

from envs.act_contract import check_processors, policy_features, resolve_device
from envs.dataset_contract import ACTION, IMAGE, STATE, DatasetContract, load_yaml, require_lerobot_version, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train_act.yaml")
    parser.add_argument("--task", choices=("t1", "t2"), required=True)
    parser.add_argument("--dataset-dir")
    parser.add_argument("--repo-id")
    parser.add_argument("--output-dir")
    parser.add_argument("--num-episodes", type=int, help="Train on the first N episodes (default: all)")
    for name in ("steps", "batch-size", "chunk-size", "n-action-steps", "num-workers", "seed"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--kl-weight", type=float)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--no-amp", action="store_false", dest="use_amp", default=None)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing ACT training run")
    args = parser.parse_args()
    settings = load_yaml(args.config.resolve())
    settings.update(settings.pop("tasks")[args.task])
    if args.chunk_size is not None and args.n_action_steps is None:
        settings["n_action_steps"] = args.chunk_size
    parser.set_defaults(**settings)
    args = parser.parse_args()
    for key in ("steps", "batch_size", "chunk_size", "n_action_steps", "log_freq", "save_freq"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if args.num_workers < 0 or not np.isfinite(args.kl_weight) or args.kl_weight < 0:
        parser.error("Invalid worker count or KL weight")
    args.device = resolve_device(args.device)
    args.use_amp = args.use_amp and args.device == "cuda"
    args.dataset_dir = (ROOT / args.dataset_dir).resolve(strict=True)
    args.output_dir = ROOT / args.output_dir
    return args


def _rgb_stats_float64(dataset):
    """Compute exact [0, 1] per-channel RGB mean/std in float64 over selected episodes.

    Avoids LeRobot 0.4.4 compute_stats.py uint8 squaring overflow that zeroes
    within-episode image variance and corrupts RGB normalization by ~1000x.
    """
    episodes = dataset.episodes if dataset.episodes is not None else list(range(dataset.num_episodes))
    by_video: dict[Path, list[tuple[int, int]]] = {}
    for ep_idx in episodes:
        meta = dataset.meta.episodes[ep_idx]
        if int(meta["episode_index"]) != ep_idx:
            raise ValueError(f"Episode metadata index mismatch: {meta['episode_index']} != {ep_idx}")
        video_path = dataset.root / dataset.meta.get_video_file_path(ep_idx, IMAGE)
        start = int(round(float(meta[f"videos/{IMAGE}/from_timestamp"]) * dataset.fps))
        length = int(meta["length"])
        by_video.setdefault(video_path, []).append((start, start + length))

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    frame_count = 0
    for video_path, ranges in sorted(by_video.items()):
        selected = np.zeros(max(end for _, end in ranges), dtype=bool)
        for start, end in ranges:
            selected[start:end] = True
        with av.open(str(video_path)) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx >= len(selected):
                    break
                if not selected[idx]:
                    continue
                rgb = frame.to_ndarray(format="rgb24").astype(np.float64) / 255.0
                channel_sum += rgb.sum(axis=(0, 1))
                channel_sq_sum += np.square(rgb).sum(axis=(0, 1))
                pixel_count += rgb.shape[0] * rgb.shape[1]
                frame_count += 1
    if frame_count != len(dataset):
        raise ValueError(f"Decoded {frame_count} RGB frames for stats, expected {len(dataset)}")
    mean = channel_sum / pixel_count
    var = np.maximum(channel_sq_sum / pixel_count - np.square(mean), 0.0)
    std = np.sqrt(var)
    return dict(mean=mean.reshape(3, 1, 1), std=std.reshape(3, 1, 1), count=np.array([frame_count]))


def normalization_stats(dataset):
    # Compute both RGB and vector stats directly in float64 over the selected,
    # unpadded rows (no uint8 overflow, no float32 E[x^2]-E[x]^2 drift).
    stats = {IMAGE: _rgb_stats_float64(dataset)}
    vectors = dataset.hf_dataset.select_columns([STATE, ACTION]).with_format("numpy")[:]
    for key, values in vectors.items():
        stats[key] = dict(mean=values.mean(axis=0, dtype=np.float64),
                          std=values.std(axis=0, dtype=np.float64), count=np.array([len(values)]))
    return stats


def training_data(args, contract, config):
    root = args.dataset_dir
    info = json.loads((root / "meta/info.json").read_text())
    manifest = root / "collection_manifest.json"
    if manifest.exists():
        run = json.loads(manifest.read_text())
        if not run["complete"] or run["task"] != args.task or run["repo_id"] != args.repo_id:
            raise ValueError("Incomplete or mismatched collection manifest")
    episodes = None
    if args.num_episodes is not None:
        if not 1 <= args.num_episodes <= info["total_episodes"]:
            raise ValueError(f"Expected 1 to {info['total_episodes']} episodes")
        episodes = list(range(args.num_episodes))
    offsets = [i / contract.fps for i in config.action_delta_indices]
    dataset = LeRobotDataset(args.repo_id, root=root, episodes=episodes, delta_timestamps={ACTION: offsets})
    if dataset.fps != contract.fps:
        raise ValueError("Dataset FPS differs from the control rate")
    for key, expected in contract.features.items():
        actual = dataset.features[key]
        if any(actual[k] != expected[k] for k in ("dtype", "names", "shape")):
            raise ValueError(f"Dataset schema mismatch for {key}: {actual}")
    return dataset, normalization_stats(dataset)


def prepare_output(path, overwrite):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        summary = path / "train_summary.json"
        if not overwrite:
            raise FileExistsError(f"Nonempty output directory: {path} (see --overwrite)")
        if not summary.is_file() or json.loads(summary.read_text()).get("trainer") != "scripts/train_act.py":
            raise ValueError(f"Refusing to overwrite an unrelated directory: {path}")
        if (path / "checkpoints").exists():
            shutil.rmtree(path / "checkpoints")


def train(args):
    version = require_lerobot_version()
    set_seed(args.seed)
    contract = DatasetContract(args.task)
    inputs, outputs = policy_features(contract)
    config = ACTConfig(
        input_features=inputs, output_features=outputs, device=args.device, use_amp=args.use_amp,
        chunk_size=args.chunk_size, n_action_steps=args.n_action_steps, kl_weight=args.kl_weight,
        vision_backbone=args.vision_backbone, pretrained_backbone_weights=args.pretrained_backbone_weights,
        optimizer_lr=args.lr, optimizer_lr_backbone=args.lr_backbone, push_to_hub=False,
    )
    dataset, stats = training_data(args, contract, config)
    pre, post = make_pre_post_processors(config, dataset_stats=stats)
    check_processors(config, pre, post)
    cuda = args.device == "cuda"
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=cuda, persistent_workers=args.num_workers > 0,
                        multiprocessing_context="spawn" if args.num_workers else None)
    batches = cycle(loader)
    policy = ACTPolicy(config).to(args.device).train()
    preset = config.get_optimizer_preset()
    optimizer = preset.build(policy.get_optim_params())
    amp_dtype = torch.bfloat16 if args.use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=args.use_amp and amp_dtype == torch.float16)

    out = args.output_dir
    prepare_output(out, args.overwrite)
    summary = dict(trainer="scripts/train_act.py", lerobot_version=version, task=args.task,
                   num_episodes=dataset.num_episodes, num_frames=len(dataset), fps=dataset.fps,
                   joint_names=contract.names, step=0, complete=False,
                   rgb_stats=dict(mean=stats[IMAGE]["mean"].ravel().tolist(),
                                  std=stats[IMAGE]["std"].ravel().tolist()),
                   settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    write_json(out / "train_summary.json", summary)
    print(f"{args.task} | {dataset.num_episodes} episodes, {len(dataset)} frames | "
          f"{args.device} AMP={args.use_amp} | {out}", flush=True)
    print(f"RGB stats mean={np.round(stats[IMAGE]['mean'].ravel(), 4).tolist()} "
          f"std={np.round(stats[IMAGE]['std'].ravel(), 4).tolist()}", flush=True)
    with (out / "loss_log.csv").open("w", newline="") as file:
        log = csv.DictWriter(
            file,
            fieldnames=["step", "loss", "l1_loss", "kld_loss", "grad_norm", "steps_per_sec", "peak_vram_mb"],
        )
        log.writeheader()
        start = perf_counter()
        last = 0
        for step in range(1, args.steps + 1):
            batch = pre(next(batches))
            if step == 1:
                img = batch[IMAGE]
                img_abs_max = img.abs().max().item()
                print(f"Step 1 norm RGB: mean={img.mean().item():.4f} std={img.std().item():.4f} "
                      f"range=[{img.min().item():.2f}, {img.max().item():.2f}]", flush=True)
                if img_abs_max > 20.0:
                    raise ValueError(f"Normalized RGB magnitude exploded: max|x|={img_abs_max:.2f}")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device, dtype=amp_dtype, enabled=args.use_amp):
                loss, loss_dict = policy(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), preset.grad_clip_norm,
                                                 error_if_nonfinite=not scaler.is_enabled())
            scaler.step(optimizer)
            scaler.update()
            if step == 1 or step % args.log_freq == 0 or step == args.steps:
                row = dict(step=step, loss=loss.item(),
                           l1_loss=float(loss_dict.get("l1_loss", np.nan)),
                           kld_loss=float(loss_dict.get("kld_loss", np.nan)),
                           grad_norm=norm.item(),
                           steps_per_sec=(step - last) / (perf_counter() - start),
                           peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20 if cuda else 0)
                log.writerow(row)
                file.flush()
                print(" ".join(f"{k}={v:.6g}" for k, v in row.items()), flush=True)
                start, last = perf_counter(), step
            if step % args.save_freq == 0 or step == args.steps:
                checkpoint = Path("checkpoints") / f"{step:06d}"
                model_dir = out / checkpoint / "pretrained_model"
                for component in (policy, pre, post):
                    component.save_pretrained(model_dir)
                summary.update(step=step, checkpoint=str(checkpoint), complete=step == args.steps)
                write_json(model_dir.parent / "train_summary.json", summary)
                write_json(out / "train_summary.json", summary)
                print(f"Saved {model_dir}", flush=True)


if __name__ == "__main__":
    train(parse_args())
