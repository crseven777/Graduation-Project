"""Config-derived schema shared by the LeRobot collector and local inspector."""
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "observation.images.top"
STATE = "observation.state"
ACTION = "action"
SETTINGS_PATH = ROOT / "configs/lerobot_collection.yaml"


def load_yaml(path):
    return yaml.safe_load((ROOT / path).read_text())


def require_lerobot_version():
    installed = version("lerobot")
    if installed != "0.4.4":
        raise RuntimeError(f"Expected LeRobot 0.4.4, installed {installed}")
    return installed


class DatasetContract:
    def __init__(self, task, robot_config=None):
        self.settings = load_yaml(SETTINGS_PATH)
        self.task_entry = self.settings["tasks"][task]
        self.task = load_yaml(self.task_entry["config"])
        self.robot = load_yaml(robot_config or self.task["robot_config"])
        self.base = load_yaml(self.task["base_config"])
        camera = self.base["camera"]
        if camera["modality"] != "rgb":
            raise ValueError("Only RGB cameras are supported")
        self.image_shape = (camera["height"], camera["width"], 3)
        self.names = [c["joint"] for c in self.robot["channels"]]
        self.vector_shape = (len(self.names),)
        self.bounds = np.asarray([c["ctrl_range"] for c in self.robot["channels"]])
        frequency = self.base["control"]["frequency_hz"]
        if frequency != self.robot["control"]["frequency_hz"] or int(frequency) != frequency:
            raise ValueError("Robot and task must share an integer control frequency")
        if self.robot["control"]["representation"] != "absolute_joint_position":
            raise ValueError("Expected absolute joint position commands")
        self.fps = int(frequency)
        self.features = {
            IMAGE: {"dtype": "video", "shape": self.image_shape,
                    "names": ["height", "width", "channels"]},
            STATE: {"dtype": "float32", "shape": self.vector_shape, "names": self.names},
            ACTION: {"dtype": "float32", "shape": self.vector_shape, "names": self.names},
        }

    def check_vectors(self, state, action):
        for key, value in ((STATE, state), (ACTION, action)):
            if value.shape[-1:] != self.vector_shape or value.dtype != np.float32:
                raise ValueError(f"Invalid {key} shape/dtype: {value.shape}, {value.dtype}")
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite {key}")
        # Allow only float32 rounding at the YAML float64 control limits.
        tolerance = np.finfo(np.float32).eps * np.maximum(1, np.abs(self.bounds))
        if (np.any(action < self.bounds[:, 0] - tolerance[:, 0]) or
                np.any(action > self.bounds[:, 1] + tolerance[:, 1])):
            raise ValueError("Action exceeds configured V1 ctrl_range")

    def check_rgb(self, rgb):
        if rgb.shape != self.image_shape or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid RGB shape/dtype: {rgb.shape}, {rgb.dtype}")


def write_json(path, value):
    """Replace atomically so interrupted runs retain a readable manifest."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
