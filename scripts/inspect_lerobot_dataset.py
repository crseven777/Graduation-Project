"""Verify a local LeRobot dataset, including native video decoding and previews."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# A missing/corrupt local file must fail locally rather than trigger a Hub fetch.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / "outputs/.cache/huggingface/datasets"))

import av
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from envs.dataset_contract import (
    ACTION, IMAGE, STATE, SETTINGS_PATH, DatasetContract, load_yaml,
    require_lerobot_version, write_json,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decoded_rgb(item, contract):
    image = item[IMAGE]
    require(tuple(image.shape) == (contract.image_shape[2], *contract.image_shape[:2]),
            f"Decoded image has unexpected shape {image.shape}")
    require(image.dtype == torch.float32 and torch.isfinite(image).all().item(),
            "Decoded RGB must be finite float32")
    require(image.min().item() >= 0 and image.max().item() <= 1, "RGB outside [0,1]")
    require(image.flatten(start_dim=1).std(dim=1).mean().item() >
            contract.settings["inspection"]["rgb_min_std"],
            "Blank decoded RGB")
    return image.permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()


def save_preview(dataset, start, length, contract, path):
    """All exported pixels pass through LeRobotDataset.__getitem__."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as output:
        stream = output.add_stream(contract.settings["encoding"]["vcodec"], rate=contract.fps)
        stream.height, stream.width = contract.image_shape[:2]
        stream.pix_fmt = "yuv420p"
        stream.thread_count = contract.settings["encoding"]["encoder_threads"]
        for index in range(start, start + length):
            rgb = decoded_rgb(dataset[index], contract)
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def inspect_dataset(args):
    installed = require_lerobot_version()
    root = args.dataset_dir.resolve(strict=True)
    manifest = json.loads((root / "collection_manifest.json").read_text())
    require(manifest["complete"], "Collection was not finalized successfully")
    require(manifest["repo_id"] == args.repo_id, "repo-id differs from collection manifest")
    contract = DatasetContract(manifest["task"], args.robot_config)
    for config_path, snapshot in manifest["configs"].items():
        current = load_yaml(config_path)
        if (ROOT / config_path).resolve() == SETTINGS_PATH:
            # Sampling/worker settings may change independently of recorded data.
            current = {k: v for k, v in current.items() if k != "inspection"}
            snapshot = {k: v for k, v in snapshot.items() if k != "inspection"}
        require(current == snapshot, f"Recording config changed since collection: {config_path}")
    require((root / "meta/info.json").is_file(), "Missing native LeRobot metadata")
    dataset = LeRobotDataset(repo_id=args.repo_id, root=root)
    settings = contract.settings["inspection"]
    episodes = manifest["episodes"]
    lengths = [e["episode_length"] for e in episodes]
    require(dataset.num_episodes == len(episodes) == manifest["requested_episodes"],
            "Episode count mismatch")
    require(len(dataset) == sum(lengths) == manifest["total_frames"] == dataset.meta.total_frames,
            "Frame count mismatch")
    require(dataset.fps == contract.fps == manifest["fps"], "FPS mismatch")
    require(dataset.meta.info["codebase_version"] == "v3.0", "Expected native v3.0 layout")
    require(manifest["attempt_count"] == len(manifest["attempts"]), "Attempt count mismatch")
    require(manifest["successes"] == sum(a["success"] for a in manifest["attempts"]) == len(episodes),
            "Success count mismatch")
    require(manifest["joint_names"] == contract.names, "Manifest joint names mismatch")
    for key, expected in contract.features.items():
        actual = dataset.features[key]
        require(actual["dtype"] == expected["dtype"] and
                tuple(actual["shape"]) == tuple(expected["shape"]) and
                actual["names"] == expected["names"], f"Schema mismatch for {key}: {actual}")
    # Parquet contains all vector values; video decoding below uses __getitem__.
    rows = {key: torch.stack(values) for key, values in dataset.hf_dataset[:].items()}
    state, action = rows[STATE].numpy(), rows[ACTION].numpy()
    require(state.shape == action.shape == (len(dataset), *contract.vector_shape),
            "Vector data dimensions mismatch")
    contract.check_vectors(state, action)
    for key in ("timestamp", "index", "frame_index", "episode_index", "task_index"):
        require(torch.isfinite(rows[key]).all().item(), f"Non-finite {key}")
    require(np.array_equal(rows["index"].numpy().ravel(), np.arange(len(dataset))),
            "Global frame indices are not contiguous")
    offset = 0
    sample_indices = []
    for episode_index, episode in enumerate(episodes):
        length = episode["episode_length"]
        require(episode["success"] and not any(episode["mujoco_warnings"]),
                f"Rejected episode in dataset: {episode_index}")
        require(episode["steps"] == length and episode["episode_index"] == episode_index,
                "Manifest episode length/index mismatch")
        require(episode["seed"] == manifest["initial_seed"] + episode["attempt"] - 1,
                "Episode seed mismatch")
        require(np.isfinite([episode["spawn_position"], episode["final_object_position"]]).all(),
                "Non-finite object positions")
        end = offset + length
        require(np.all(rows["episode_index"][offset:end].numpy() == episode_index),
                "Episode boundaries disagree with manifest")
        require(np.array_equal(rows["frame_index"][offset:end].numpy().ravel(), np.arange(length)),
                "Episode frame indices are not contiguous")
        require(np.allclose(rows["timestamp"][offset:end].numpy().ravel(),
                            np.arange(length) / contract.fps, atol=dataset.tolerance_s, rtol=0),
                "Timestamps disagree with control frequency")
        metadata = dataset.meta.episodes[episode_index]
        require(metadata["length"] == length and metadata["dataset_from_index"] == offset and
                metadata["dataset_to_index"] == end, "Native episode metadata mismatch")
        indices = np.linspace(offset, end - 1, settings["samples_per_episode"], dtype=int).tolist()
        for index in indices:
            item = dataset[index]
            decoded_rgb(item, contract)
            contract.check_vectors(item[STATE].numpy(), item[ACTION].numpy())
            require(item["task"] == contract.task_entry["instruction"], "Task instruction mismatch")
            require(item["index"].item() == index, "Decoded frame index mismatch")
        sample_indices.extend(indices)
        offset = end
    # Decode every stored video frame as well, checking container FPS, dimensions,
    # timestamps, and total frame count independently of Parquet row counts.
    video_frames = 0
    video_paths = sorted((root / "videos" / IMAGE).rglob("*.mp4"))
    require(bool(video_paths), "Missing RGB videos")
    for path in video_paths:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            require(float(stream.average_rate) == contract.fps, f"Wrong video FPS: {path}")
            count = 0
            for frame in container.decode(stream):
                require((frame.height, frame.width, 3) == contract.image_shape, "Video shape mismatch")
                require(abs(float(frame.time) - count / contract.fps) <= dataset.tolerance_s,
                        "Video timestamps are not contiguous")
                count += 1
            video_frames += count
    require(video_frames == len(dataset), "Video/Parquet frame counts differ")
    # Exercise the training batching path with the configured worker count.
    worker_options = ({"multiprocessing_context": "spawn"}
                      if settings["dataloader_workers"] else {})
    batch = next(iter(DataLoader(
        Subset(dataset, sample_indices), batch_size=settings["dataloader_batch_size"],
        num_workers=settings["dataloader_workers"], **worker_options,
    )))
    require(batch[IMAGE].dtype == torch.float32 and torch.isfinite(batch[IMAGE]).all().item(),
            "PyTorch DataLoader produced invalid images")
    if args.sample_out:
        args.sample_out.parent.mkdir(parents=True, exist_ok=True)
        indices = np.linspace(0, lengths[0] - 1, settings["samples_per_episode"], dtype=int)
        strip = np.hstack([decoded_rgb(dataset[int(i)], contract) for i in indices])
        require(cv2.imwrite(str(args.sample_out), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)),
                "Failed to write PNG strip")
    if args.preview_video:
        save_preview(dataset, 0, lengths[0], contract, args.preview_video)
        with av.open(str(args.preview_video)) as preview:
            require(sum(1 for _ in preview.decode(video=0)) == lengths[0], "Preview frame count mismatch")
    stats = dict(
        dataset_dir=str(root), repo_id=args.repo_id, lerobot_version=installed,
        codebase_version=dataset.meta.info["codebase_version"], video_backend=dataset.video_backend,
        episodes=dataset.num_episodes, frames=len(dataset), fps=dataset.fps,
        attempts=manifest["attempt_count"], successes=len(episodes),
        steps=dict(min=min(lengths), mean=float(np.mean(lengths)), max=max(lengths)),
        disk_bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        decoded_samples=len(sample_indices), video_frames_verified=video_frames,
        dataloader_image_shape=list(batch[IMAGE].shape),
        dataloader_workers=settings["dataloader_workers"],
        checks="schema, manifest, finite vectors, ctrl_range, indices, timestamps, nonblank RGB, native video decoding, DataLoader: passed",
    )
    print(json.dumps(stats, indent=2))
    if args.sample_out:
        write_json(args.sample_out.with_suffix(".inspection.json"), stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--robot-config", type=Path, default=Path("configs/openarm_v1.yaml"))
    parser.add_argument("--sample-out", type=Path)
    parser.add_argument("--preview-video", type=Path)
    inspect_dataset(parser.parse_args())


if __name__ == "__main__":
    main()
