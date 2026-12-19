"""Evaluate a local native LeRobot ACT checkpoint in closed-loop MuJoCo."""
import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import av
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from benchmark.metrics import episode_metrics, summarize_episodes
from envs.act_contract import check_processors, policy_features, resolve_device
from envs.dataset_contract import IMAGE, STATE, DatasetContract, require_lerobot_version, write_json
from envs.task_env import TabletopTaskEnv


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("t1", "t2"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="Training run, numbered checkpoint or pretrained_model directory")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--n-action-steps", type=int)
    parser.add_argument("--temporal-ensemble-coeff", type=float, help="Ensemble every tick (requires 1 action step)")
    for axis in ("x", "y"):
        parser.add_argument(f"--spawn-{axis}-range", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--object-color", nargs=3, type=float, metavar=("R", "G", "B"), help="RGB in [0,1]")
    parser.add_argument("--object-scale", type=float, help="Positive uniform size multiplier")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--save-video", action="store_true", help="Save one RGB MP4 per episode")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("Expected positive episodes and a nonnegative seed")
    for bounds in (args.spawn_x_range, args.spawn_y_range):
        if bounds and (not np.isfinite(bounds).all() or bounds[0] > bounds[1]):
            parser.error("Spawn bounds must be finite and ordered")
    if args.temporal_ensemble_coeff is not None:
        if not np.isfinite(args.temporal_ensemble_coeff) or args.n_action_steps not in (None, 1):
            parser.error("Temporal ensembling requires a finite coefficient and --n-action-steps 1")
        args.n_action_steps = 1
    args.device = resolve_device(args.device)
    return args


def checkpoint_path(path):
    path = path.resolve(strict=True)
    if (path / "config.json").is_file():
        return path
    if not (path / "pretrained_model").is_dir():
        run = json.loads((path / "train_summary.json").read_text())
        path = path / run["checkpoint"]
    return (path / "pretrained_model").resolve(strict=True)


def load_policy(path, args, contract):
    summary = path.parent / "train_summary.json"
    if summary.is_file():
        run = json.loads(summary.read_text())
        if (run["task"], run["fps"], run["joint_names"]) != (args.task, contract.fps, contract.names):
            raise ValueError("Checkpoint task, FPS or joint order mismatch")
    config = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    if not isinstance(config, ACTConfig) or (
        config.input_features, config.output_features
    ) != policy_features(contract):
        raise ValueError("Expected OpenArm ACT with matching RGB, state and action features")
    n = config.n_action_steps if args.n_action_steps is None else args.n_action_steps
    if not 1 <= n <= config.chunk_size:
        raise ValueError(f"Expected 1 to {config.chunk_size} action steps")
    # Construct the native queue or ensembler before restoring the full weights.
    config = replace(config, device=args.device, use_amp=False, pretrained_backbone_weights=None,
                     n_action_steps=n, temporal_ensemble_coeff=args.temporal_ensemble_coeff)
    policy = ACTPolicy.from_pretrained(path, config=config, strict=True, local_files_only=True)
    pre, post = make_pre_post_processors(
        config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": args.device}})
    check_processors(config, pre, post)
    return policy, pre, post


def save_video(path, frames, contract):
    settings = contract.settings["encoding"]
    with av.open(str(path), mode="w") as output:
        stream = output.add_stream(settings["vcodec"], rate=contract.fps)
        stream.height, stream.width = contract.image_shape[:2]
        stream.pix_fmt = "yuv420p"
        stream.thread_count = settings["encoder_threads"]
        for rgb in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def _signed_goal_margin_mm(env):
    """Signed horizontal margin inside the goal zone (mm); positive means inside."""
    extent = np.abs(env.obj.xmat.reshape(3, 3)[:2]) @ env.geom.size
    margins = env.bounds - (np.abs(env.obj.xpos[:2] - env.goal.xpos[:2]) + extent)
    return float(np.min(margins) * 1000.0)


@torch.inference_mode()
def rollout(env, contract, policy, pre, post, args, seed):
    rng = np.random.default_rng(seed)
    obj = env.cfg["object"]
    xy = [rng.uniform(*(args.spawn_x_range or obj["spawn_x"])),
          rng.uniform(*(args.spawn_y_range or obj["spawn_y"]))]
    obs = env.reset(seed=seed, spawn_override=xy, color_override=args.object_color,
                    scale_override=args.object_scale)
    policy.reset()
    pre.reset()
    post.reset()
    actions, frames = [], []
    inference_s = 0.0
    right_grasp_offset_y_mm = None
    handover_bar_y_mm = None
    left_grasp_offset_y_mm = None
    max_clamp_diff = 0.0
    while True:
        contract.check_rgb(obs["rgb"])
        state = obs["state"]
        if state.shape != contract.vector_shape or state.dtype != np.float32 or not np.isfinite(state).all():
            raise ValueError("Invalid simulated joint state")
        if args.save_video:
            frames.append(obs["rgb"])
        start = perf_counter()
        image = torch.from_numpy(obs["rgb"]).permute(2, 0, 1).float().div_(255)
        batch = pre({IMAGE: image, STATE: torch.from_numpy(state)})
        for key, feature in policy.config.input_features.items():
            if batch[key].shape != (1, *feature.shape):
                raise ValueError(f"Unexpected processed {key} shape: {batch[key].shape}")
        prediction = policy.select_action(batch)
        if prediction.shape != (1, *contract.vector_shape):
            raise ValueError(f"Invalid ACT prediction shape: {prediction.shape}")
        action = post(prediction).cpu().numpy()
        inference_s += perf_counter() - start
        if action.shape != (1, *contract.vector_shape) or not np.isfinite(action).all():
            raise ValueError(f"Invalid ACT action, expected finite batch of one, got {action.shape}")
        obs, success, done, info = env.step(action[0])
        executed = info["action"]
        max_clamp_diff = max(max_clamp_diff, float(np.max(np.abs(executed - action[0]))))
        actions.append(executed)
        if right_grasp_offset_y_mm is None and info["lifted"]:
            right_grasp_offset_y_mm = float((env.ik.arms["right"][1].xpos[1] - env.obj.xpos[1]) * 1000.0)
        if handover_bar_y_mm is None and env.overlap > 0:
            handover_bar_y_mm = float(env.obj.xpos[1] * 1000.0)
        if left_grasp_offset_y_mm is None and info["transferred"]:
            left_grasp_offset_y_mm = float((env.ik.arms["left"][1].xpos[1] - env.obj.xpos[1]) * 1000.0)
        if done:
            break
    if args.save_video:
        save_video(args.output_dir / f"episode_{seed:06d}.mp4", frames, contract)
    metrics = episode_metrics(success, info, actions, inference_s, contract.fps)
    held_any = bool(info["held"]["left"] or info["held"]["right"])
    if success:
        failure_category = "success"
    elif info["dropped"]:
        failure_category = info.get("drop_reason")
        if failure_category not in ("out_of_goal_contact", "table_impact_unheld", "airborne_grip_loss"):
            raise ValueError(f"Missing or unexpected drop_reason: {failure_category!r}")
    else:
        failure_category = "held_timeout" if held_any else "other_timeout"
    return dict(
        seed=seed, spawn_x=xy[0], spawn_y=xy[1], lifted=bool(info["lifted"]),
        failure_category=failure_category,
        goal_margin_mm=_signed_goal_margin_mm(env),
        final_obj_y_mm=float(env.obj.xpos[1] * 1000.0),
        final_height_mm=float((env.obj.xpos[2] - env.rest_z) * 1000.0),
        right_grasp_offset_y_mm=right_grasp_offset_y_mm,
        handover_bar_y_mm=handover_bar_y_mm,
        left_grasp_offset_y_mm=left_grasp_offset_y_mm,
        max_clamp_diff=max_clamp_diff,
        **metrics,
    )


def evaluate(args):
    require_lerobot_version()
    contract = DatasetContract(args.task)
    path = checkpoint_path(args.checkpoint_dir)
    policy, pre, post = load_policy(path, args, contract)
    args.output_dir = args.output_dir or path.parent / "eval"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    env = TabletopTaskEnv(contract.task_entry["config"])
    try:
        with (args.output_dir / "episodes.csv").open("w", newline="") as file:
            for seed in range(args.seed, args.seed + args.episodes):
                row = rollout(env, contract, policy, pre, post, args, seed)
                if not rows:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                rows.append(row)
                print(f"seed={seed} success={row['success']} steps={row['steps']}", flush=True)
    finally:
        env.close()
    summary = summarize_episodes(rows, args.task)
    summary.update(task=args.task, checkpoint=str(path), device=args.device, seed=args.seed,
                   control_hz=contract.fps, n_action_steps=policy.config.n_action_steps,
                   temporal_ensemble_coeff=policy.config.temporal_ensemble_coeff,
                   spawn_x_range=args.spawn_x_range or contract.task["object"]["spawn_x"],
                   spawn_y_range=args.spawn_y_range or contract.task["object"]["spawn_y"],
                   object_color=args.object_color, object_scale=env.scale)
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    evaluate(parse_args())
