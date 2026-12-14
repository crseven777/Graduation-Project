"""Exercise both OpenArm TCPs and save the central handover view."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
import yaml

from controllers.ik_controller import IKController, pose_error
from envs.rgb_camera import RGBCamera


def targets(pose):
    roll = np.deg2rad(pose["roll_deg"])
    return {
        side: (np.array(pose["left_xyz"]) * [1, sign, 1],
               cv2.Rodrigues(np.array([sign * roll, 0, 0]))[0])
        for side, sign in (("left", 1), ("right", -1))
    }


def track(controller, goal, steps, label, closed=False):
    data = controller.data
    # Empty jaws can touch under preload. Exclude all other contacts.
    model = controller.model
    allowed_contacts = [frozenset(model.jnt_bodyid[model.joint(g[key]).id]
                                  for key in ("driven_joint", "follower_joint"))
                        for g in controller.grippers.values()]
    for _ in range(steps):
        previous = controller.action()
        action = controller.step(goal, (closed, closed))
        assert np.all(np.abs(action - previous) <= controller.delta + 1e-12)
        assert np.isfinite(np.r_[data.qpos, data.qvel, data.qacc, action]).all()
        assert not data.warning.number.any(), data.warning.number
        for contact in data.contact:
            bodies = frozenset(controller.model.geom_bodyid[contact.geom])
            assert bodies in allowed_contacts, f"Unexpected contact at {data.time:.3f}s"

    for side, (_, body) in controller.arms.items():
        error = pose_error(body, *goal[side])
        distance = np.linalg.norm(error[:3])
        angle = np.rad2deg(np.linalg.norm(error[3:]))
        print(f"{label} {side}: {distance*1000:.2f} mm, {angle:.2f} deg")
        assert distance < 0.015 and angle < 5
    fingers = controller.state()[7::8]
    if closed:
        assert np.allclose(controller.action()[7::8], controller.closed)
        assert np.all(np.abs(fingers) < 0.003), fingers
    else:
        assert np.allclose(fingers, controller.open, atol=0.003), fingers


def check_geometry(model, scene):
    table = model.geom("tabletop")
    bounds = scene["tabletop"]
    assert np.isclose(table.pos[2] + table.size[2], bounds["height"])
    for i, axis in enumerate(("x", "y")):
        assert np.allclose(table.pos[i] + table.size[i] * np.array([-1, 1]), bounds[axis])
    view = scene["camera"]
    camera = model.camera(view["name"])
    assert np.allclose(camera.pos, view["position"])
    assert np.isclose(camera.fovy[0], view["fovy_degrees"])
    axes = np.empty(9)
    mujoco.mju_quat2Mat(axes, camera.quat)
    assert np.allclose(axes.reshape(3, 3).T[:2].ravel(), view["xyaxes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, default=ROOT / "configs/openarm_v1.yaml")
    parser.add_argument("--scene-config", type=Path, default=ROOT / "configs/tabletop_base.yaml")
    parser.add_argument("--render-out", type=Path, default=Path("outputs/w1_part2_top_camera.png"))
    args = parser.parse_args()
    robot = yaml.safe_load(args.robot_config.read_text())
    scene = yaml.safe_load(args.scene_config.read_text())
    # Absolute paths keep nested upstream MJCF includes relative to their source.
    model = mujoco.MjModel.from_xml_path(str((ROOT / scene["scene_xml"]).resolve()))
    check_geometry(model, scene)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(robot["simulation"]["home_keyframe"]).id)
    controller = IKController(model, data, robot, scene)
    assert controller.qpos.tolist() == [*range(8), *range(9, 17)]
    assert controller.substeps == robot["control"]["physics_steps_per_control"]
    smoke = scene["smoke"]
    grasp = targets(smoke["A"])
    track(controller, grasp, smoke["A"]["steps"], "A open")
    track(controller, grasp, smoke["gripper_steps"], "A closed", closed=True)
    track(controller, grasp, smoke["gripper_steps"], "A reopened")
    track(controller, targets(smoke["B"]), smoke["B"]["steps"], "B")

    with RGBCamera(model, scene["camera"]) as camera:
        rgb = camera.render(data)
    assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
    assert rgb.std() > 5, "Blank frame"
    args.render_out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.render_out), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(args.render_out)
    print(f"PASS {data.time:.2f}s, zero warnings, RGB std={rgb.std():.1f}, {args.render_out}")


if __name__ == "__main__":
    main()
