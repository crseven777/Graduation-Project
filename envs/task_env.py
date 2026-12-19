"""Shared 20 Hz tabletop environment. Select MUJOCO_GL before importing."""
from pathlib import Path

import mujoco
import numpy as np
import yaml

from controllers.ik_controller import IKController
from envs.rgb_camera import RGBCamera

ROOT = Path(__file__).resolve().parents[1]


def _load(path):
    return yaml.safe_load((ROOT / path).read_text())


class TabletopTaskEnv:
    def __init__(self, config):
        self.cfg = cfg = _load(config)
        self.robot = _load(cfg["robot_config"])
        self.base = base = _load(cfg["base_config"])
        base["ik"].update(cfg.get("ik", {}))
        self.camera_cfg = base["camera"]
        self.camera = None
        self.bounds = np.array(cfg["goal"]["half_extent_xy"])
        self.criteria = cfg["success"]
        self.exchange = cfg.get("handover")
        self._build_scene(1.0)

    def _build_scene(self, scale):
        # Compile only on size changes so collision bounds and box inertia also
        # follow the geometry. The XML specifies a fixed object mass.
        cfg, robot = self.cfg, self.robot
        spec = mujoco.MjSpec.from_file(str(ROOT / cfg["scene_xml"]))
        box = spec.geom(cfg["object"]["name"])
        if not np.allclose(box.size, cfg["object"]["half_size"]):
            raise ValueError("Object dimensions disagree with scene XML")
        box.size[:] *= scale
        self.close()
        self.model = m = spec.compile()
        self.data = d = mujoco.MjData(m)
        self.ik = IKController(m, d, robot, self.base)
        self.home = m.key(robot["simulation"]["home_keyframe"]).id
        self.table = m.geom("tabletop").id
        self.obj = d.body(cfg["object"]["name"])
        self.free = d.joint(self.obj.name)
        self.geom = m.geom(self.obj.name)
        self.color = self.geom.rgba.copy()
        self.goal = d.site(cfg["goal"]["site"])
        if not np.allclose(m.site(self.goal.id).size[:2], self.bounds):
            raise ValueError("Goal dimensions disagree with scene XML")
        self.scale = scale
        self.rest_z = self.base["tabletop"]["height"] + self.geom.size[2]
        self.fingers = {
            side: {m.joint(g[key]).bodyid[0] for key in ("driven_joint", "follower_joint")}
            for side, g in robot["grippers"].items()
        }

    def reset(self, seed=None, spawn_override=None, color_override=None, scale_override=None):
        """Override world (x,y) metres, normalized RGB and uniform size for one episode."""
        scale = 1.0 if scale_override is None else float(scale_override)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Expected a finite positive object scale")
        if scale != self.scale:
            self._build_scene(scale)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home)
        rng = np.random.default_rng(seed)
        obj = self.cfg["object"]
        xy = np.array([rng.uniform(*obj[k]) for k in ("spawn_x", "spawn_y")]
                      if spawn_override is None else spawn_override, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected finite spawn (x,y)")
        self.free.qpos[:3] = [*xy, self.rest_z]
        self.geom.rgba[:] = self.color
        if color_override is not None:
            rgb = np.asarray(color_override, dtype=float)
            if rgb.shape != (3,) or not ((0 <= rgb) & (rgb <= 1)).all():
                raise ValueError("Expected RGB in [0,1]")
            self.geom.rgba[:3] = rgb
        mujoco.mj_forward(self.model, self.data)
        self.steps = self.settled = self.overlap = self.left_only = 0
        self.lifted = self.transferred = self.dropped = False
        self.drop_reason = None
        self.held = dict.fromkeys(self.fingers, False)
        return self.get_obs()

    def get_obs(self):
        if self.camera is None:
            self.camera = RGBCamera(self.model, self.camera_cfg)
        return {"rgb": self.camera.render(self.data), "state": self.ik.state().astype(np.float32)}

    def _contacts(self):
        """Bodies touching the object through active solver contacts."""
        contacts = self.data.contact
        pairs = contacts.geom[contacts.efc_address >= 0]
        a, b = pairs.T
        gid = self.geom.id
        others = set(b[a == gid]) | set(a[b == gid])
        return self.table in others, {self.model.geom_bodyid[i] for i in others}

    def _in_goal(self):
        # Project the rotated box onto both horizontal axes.
        extent = np.abs(self.obj.xmat.reshape(3, 3)[:2]) @ self.geom.size
        return np.all(np.abs(self.obj.xpos[:2] - self.goal.xpos[:2]) + extent <= self.bounds)

    def _monitor(self, tick):
        table, bodies = self._contacts()
        height = self.obj.xpos[2] - self.rest_z
        c = self.criteria
        left = self.fingers["left"] <= bodies
        right = self.fingers["right"] <= bodies
        if self.lifted:
            placing = (not self.exchange or self.transferred) and (
                height <= c["release_height_m"] and self._in_goal())
            supported = left if self.transferred else right or (self.exchange and left)
            # Flag table impacts on any substep; flag mid-air loss of grip on 20 Hz ticks
            # to avoid false aborts from 1 ms solver contact flicker during policy rollout.
            if not placing and (table or (tick and not supported)):
                if not self.dropped:
                    self.drop_reason = (
                        "out_of_goal_contact" if table and supported else
                        "table_impact_unheld" if table else "airborne_grip_loss")
                self.dropped = True
        if not tick:
            return
        self.held.update(left=left, right=right)
        airborne = not table and height >= c["lift_m"]
        if airborne and right and not (bodies & self.fingers["left"]):
            self.lifted = True
        if self.exchange and self.lifted and not self.transferred:
            self._handover(airborne, left, right, bodies)

        vel = self.free.qvel
        stable = (table and bodies == {self.model.geom_bodyid[self.table]} and self._in_goal() and
                  abs(height) <= c["rest_height_tol_m"] and
                  np.linalg.norm(vel[:3]) <= c["max_speed_m_s"] and
                  np.linalg.norm(vel[3:]) <= c["max_spin_rad_s"])
        self.settled = self.settled + 1 if stable else 0

    def _handover(self, airborne, left, right, bodies):
        h = self.exchange
        central = np.all(np.abs(self.obj.xpos[:2] - h["center_xy"]) <= h["tolerance_xy"])
        if not (airborne and central and left):
            self.overlap = self.left_only = 0
        elif right:
            self.overlap += 1
            self.left_only = 0
        elif self.overlap >= h["overlap_steps"] and bodies == self.fingers["left"]:
            self.left_only += 1
            self.transferred = self.left_only >= h["left_only_steps"]
        else:
            self.left_only = 0

    def check_success(self):
        return (self.lifted and not self.dropped and (not self.exchange or self.transferred)
                and self.settled >= self.criteria["settle_steps"])

    def step(self, action_16dof, *, observe=True):
        """Advance one tick. Physics-only checks may skip rendering with observe=False."""
        command = self.ik.clamp_action(action_16dof)
        self.data.ctrl[self.ik.act] = command
        for _ in range(self.ik.substeps):
            mujoco.mj_step(self.model, self.data)
            if self.lifted:
                self._monitor(False)
        mujoco.mj_forward(self.model, self.data)
        if self.data.warning.number.any():
            raise RuntimeError(f"MuJoCo warnings: {self.data.warning.number}")
        self.steps += 1
        self._monitor(True)
        success = self.check_success()
        done = success or self.dropped or self.steps >= self.cfg["max_steps"]
        info = dict(steps=self.steps, lifted=self.lifted, transferred=self.transferred,
                    dropped=self.dropped, drop_reason=self.drop_reason,
                    held=self.held.copy(), action=command)
        return self.get_obs() if observe else None, success, done, info

    def close(self):
        if self.camera is not None:
            self.camera.close()
            self.camera = None
