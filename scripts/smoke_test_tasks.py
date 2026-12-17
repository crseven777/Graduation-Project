"""Run randomized scripted tabletop episodes and optionally save RGB strips."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np

from controllers.scripted_experts import T1PickPlaceExpert, T2HandoverExpert
from envs.task_env import TabletopTaskEnv

TASKS = {
    "t1": ("configs/t1_pick_place.yaml", T1PickPlaceExpert),
    "t2": ("configs/t2_bimanual_handover.yaml", T2HandoverExpert),
}


def episode(env, expert_type, seed, capture):
    obs = env.reset(seed=seed)
    assert obs["rgb"].shape == (224, 224, 3) and obs["rgb"].dtype == np.uint8
    assert obs["state"].shape == (16,) and obs["state"].dtype == np.float32
    frames = [obs["rgb"]]
    expert = expert_type(env)
    while True:
        previous = env.ik.action()
        action = expert.act()
        assert np.isfinite(action).all() and action.shape == (16,)
        assert np.all(np.abs(action - previous) <= env.ik.delta + 1e-12)
        # Render only selected ticks on software EGL.
        mid = env.overlap > 0 if env.exchange else expert.phase == "carry"
        record = capture and ((len(frames) == 1 and env.held["right"]) or
                              (len(frames) == 2 and mid))
        obs, success, done, info = env.step(action, observe=record)
        assert np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all()
        assert not env.data.warning.number.any()
        if record:
            frames.append(obs["rgb"])
        if done:
            assert success, (seed, expert.phase, info)
            if capture:
                frames.append(env.get_obs()["rgb"])
                assert len(frames) == 4
                return np.hstack(frames)
            return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(*TASKS, "both"), default="both")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-keyframes", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    for task in TASKS if args.task == "both" else [args.task]:
        config, expert = TASKS[task]
        env = TabletopTaskEnv(config)
        counts = []
        try:
            for i in range(args.episodes):
                strip = episode(env, expert, args.seed + i, i == 0 and args.save_keyframes)
                counts.append(env.steps)
                if strip is not None:
                    path = args.save_keyframes / f"{task}_keyframes.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(path), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)):
                        raise OSError(path)
        finally:
            env.close()
        print(f"{task}: {len(counts)}/{args.episodes} success, steps={counts}, zero warnings")


if __name__ == "__main__":
    main()
