"""Tabletop rollout metrics using executed commands and simulated duration."""
import numpy as np


def action_smoothness(actions):
    """Mean L2 norm of consecutive second differences, in command units per tick²."""
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim != 2 or not np.isfinite(actions).all():
        raise ValueError("Expected a finite (steps, joints) trajectory")
    if len(actions) < 3:
        return 0.0
    return float(np.linalg.norm(np.diff(actions, n=2, axis=0), axis=1).mean())


def episode_metrics(success, info, actions, inference_s, fps):
    steps = info["steps"]
    if len(actions) != steps or steps < 1 or inference_s <= 0:
        raise ValueError("Invalid episode length or inference time")
    return dict(success=bool(success), dropped=bool(info["dropped"]),
                transferred=bool(info["transferred"]), timeout=not (success or info["dropped"]),
                steps=steps, duration_s=steps / fps, smoothness=action_smoothness(actions),
                mean_inference_latency_ms=1000 * inference_s / steps, effective_hz=steps / inference_s)


def summarize_episodes(rows, task):
    """Average outcomes per episode and inference latency per control tick."""
    if not rows:
        raise ValueError("No episodes to summarize")

    def mean(key):
        return float(np.mean([r[key] for r in rows]))

    summary = dict(episodes=len(rows), success_rate=mean("success"), drop_rate=mean("dropped"),
                   timeout_rate=mean("timeout"), mean_smoothness=mean("smoothness"))
    if task == "t2":
        summary["transfer_rate"] = mean("transferred")
    for key in ("steps", "duration_s"):
        summary[f"mean_{key}"] = mean(key)
        summary[f"std_{key}"] = float(np.std([r[key] for r in rows]))
    latency = np.average([r["mean_inference_latency_ms"] for r in rows],
                         weights=[r["steps"] for r in rows])
    summary.update(mean_inference_latency_ms=float(latency), effective_hz=float(1000 / latency))
    return summary
