"""Collect successful, warning-free scripted episodes into native LeRobot v3.0."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from controllers.scripted_experts import T1PickPlaceExpert, T2HandoverExpert
from envs.dataset_contract import (
    ACTION, IMAGE, STATE, SETTINGS_PATH, DatasetContract, load_yaml,
    require_lerobot_version, write_json,
)
from envs.task_env import TabletopTaskEnv

EXPERTS = {"t1": T1PickPlaceExpert, "t2": T2HandoverExpert}
COLLECTOR = "scripts/collect_lerobot_dataset.py"


def run_attempt(env, expert_type, seed, contract):
    """Hold at most one episode in RAM; failed attempts never enter the dataset."""
    obs = env.reset(seed=seed)
    spawn = env.obj.xpos.copy().tolist()
    expert = expert_type(env)
    frames = []
    success = False
    reason = None
    while True:
        try:
            # obs_t is captured BEFORE applying action_t. Store the actual clamped
            # command from info, never the requested expert command or obs_{t+1}.
            _, success, done, info = env.step(expert.act(), observe=False)
        except RuntimeError:
            if not env.data.warning.number.any():
                raise
            reason = "mujoco_warning"
            break
        action = info["action"].astype(np.float32)
        contract.check_rgb(obs["rgb"])
        contract.check_vectors(obs["state"], action)
        if not (np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all()):
            raise ValueError("Non-finite MuJoCo state")
        frames.append((obs["rgb"], obs["state"], action))
        if done:
            reason = "success" if success else "dropped" if info["dropped"] else "max_steps"
            break
        obs = env.get_obs()
    warnings = env.data.warning.number.astype(int).tolist()
    accepted = bool(success and not any(warnings))
    record = dict(seed=seed, success=accepted, reason=reason, steps=env.steps,
                  episode_length=len(frames), spawn_position=spawn,
                  final_object_position=env.obj.xpos.copy().tolist(),
                  mujoco_warnings=warnings, final_phase=expert.phase)
    return frames, record


def prepare_output(path, overwrite):
    if path.is_symlink() or path.resolve() in (ROOT, ROOT.parent, Path("/")):
        raise ValueError(f"Unsafe dataset output path: {path}")
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(f"{path} exists; use --overwrite to replace a collected dataset")
    manifest_path = path / "collection_manifest.json"
    if any(path.iterdir()):
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()).get("collector") != COLLECTOR:
            raise ValueError(f"Refusing to overwrite unrelated directory: {path}")
    shutil.rmtree(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(EXPERTS), required=True)
    parser.add_argument("--num-episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-attempts", type=int, help="Total attempts, including successes")
    args = parser.parse_args()
    contract = DatasetContract(args.task)
    max_attempts = args.max_attempts
    if max_attempts is None:
        max_attempts = args.num_episodes * contract.settings["collection"]["attempts_per_episode"]
    if args.num_episodes < 1 or max_attempts < args.num_episodes or args.seed < 0:
        parser.error("Require num-episodes > 0, max-attempts >= num-episodes, seed >= 0")
    installed = require_lerobot_version()
    output = args.output_dir.absolute()
    prepare_output(output, args.overwrite)
    manifest = dict(
        collector=COLLECTOR, manifest_version=1, complete=False,
        created_utc=datetime.now(timezone.utc).isoformat(), lerobot_version=installed,
        mujoco_version=mujoco.__version__, task=args.task, repo_id=args.repo_id,
        requested_episodes=args.num_episodes, initial_seed=args.seed, max_attempts=max_attempts,
        fps=contract.fps, joint_names=contract.names,
        alignment="obs_t RGB/state before step; action_t = step info['action']; no terminal observation",
        configs={str(p): load_yaml(p) for p in (
            SETTINGS_PATH.relative_to(ROOT), contract.task_entry["config"],
            contract.task["robot_config"], contract.task["base_config"])},
        attempts=[], episodes=[], attempt_count=0, successes=0,
    )
    env = TabletopTaskEnv(contract.task_entry["config"])
    dataset = None
    try:
        if not np.isclose(env.ik.substeps * env.model.opt.timestep, 1 / contract.fps):
            raise ValueError("Simulation control period disagrees with dataset fps")
        if not np.allclose(env.model.actuator_ctrlrange[env.ik.act], contract.bounds):
            raise ValueError("Scene actuator bounds disagree with robot YAML")
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id, root=output, fps=contract.fps,
            robot_type=contract.robot["robot"], features=contract.features,
            use_videos=True, streaming_encoding=False, batch_encoding_size=1,
            **contract.settings["encoding"],
        )
        write_json(output / "collection_manifest.json", manifest)
        for attempt in range(max_attempts):
            frames, record = run_attempt(env, EXPERTS[args.task], args.seed + attempt, contract)
            record["attempt"] = attempt + 1
            if record["success"]:
                for rgb, state, action in frames:
                    dataset.add_frame({IMAGE: rgb, STATE: state, ACTION: action,
                                       "task": contract.task_entry["instruction"]})
                dataset.save_episode()
                record["episode_index"] = len(manifest["episodes"])
                manifest["episodes"].append(record.copy())
            del frames
            manifest["attempts"].append(record)
            manifest["attempt_count"] = len(manifest["attempts"])
            manifest["successes"] = len(manifest["episodes"])
            write_json(output / "collection_manifest.json", manifest)
            print(f"{args.task} attempt={attempt + 1} seed={record['seed']} "
                  f"{record['reason']} steps={record['steps']} "
                  f"saved={manifest['successes']}/{args.num_episodes}", flush=True)
            if manifest["successes"] == args.num_episodes:
                break
        if manifest["successes"] < args.num_episodes:
            raise RuntimeError(f"Exhausted {max_attempts} attempts; saved {manifest['successes']} episodes")
    finally:
        try:
            if dataset is not None:
                dataset.finalize()
        finally:
            env.close()
    manifest["complete"] = True
    manifest["total_frames"] = sum(e["episode_length"] for e in manifest["episodes"])
    write_json(output / "collection_manifest.json", manifest)
    print(f"Finalized {output}: {manifest['successes']} episodes, {manifest['total_frames']} frames")


if __name__ == "__main__":
    main()
