"""Shared device and feature checks for native LeRobot ACT."""
import numpy as np
import torch
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep

from envs.dataset_contract import ACTION, IMAGE


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device: {device}")
    return device


def policy_features(contract):
    inputs = dataset_to_policy_features(contract.features)
    outputs = {ACTION: inputs.pop(ACTION)}
    return inputs, outputs


def check_processors(config, pre, post):
    """Reject missing statistics before LeRobot can pass a feature through unchanged."""
    features = {**config.input_features, **config.output_features}
    action_stats = []
    for pipeline, kind, expected in (
        (pre, NormalizerProcessorStep, features),
        (post, UnnormalizerProcessorStep, config.output_features),
    ):
        steps = [s for s in pipeline.steps if isinstance(s, kind)]
        if len(steps) != 1 or steps[0].features != expected:
            raise ValueError(f"Missing or incompatible {kind.__name__}")
        step = steps[0]
        action_stats.append(step.stats.get(ACTION, {}))
        for key, feature in expected.items():
            shape = (feature.shape[0], 1, 1) if key == IMAGE else feature.shape
            if step.norm_map[feature.type].value != "MEAN_STD":
                raise ValueError(f"Expected MEAN_STD for {key}")
            for stat in ("mean", "std"):
                value = step.stats.get(key, {}).get(stat)
                if value is None or value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid {key} {stat}, expected finite {shape}")
                if stat == "std" and (value < 0).any():
                    raise ValueError(f"Negative standard deviation for {key}")
            if key == IMAGE:
                mean = np.asarray(step.stats[key]["mean"], dtype=np.float64)
                std = np.asarray(step.stats[key]["std"], dtype=np.float64)
                if ((mean < 0.0) | (mean > 1.0)).any():
                    raise ValueError(f"RGB mean outside [0, 1]: {mean.ravel().tolist()}")
                # A real [0, 1] RGB frame has channel std well above 0.02 and at most 0.5.
                # Rejects LeRobot uint8-overflow stats (~1e-4) and [0, 255] scale mismatches.
                if ((std < 0.02) | (std > 0.5)).any():
                    raise ValueError(f"Corrupted RGB std outside [0.02, 0.5]: {std.ravel().tolist()}")
    for stat in ("mean", "std"):
        if not np.array_equal(action_stats[0][stat], action_stats[1][stat]):
            raise ValueError(f"Processors disagree on action {stat}")
