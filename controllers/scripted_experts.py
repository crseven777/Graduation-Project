"""Feedback-driven TCP phases. Construct a fresh expert after each reset."""
import numpy as np

from controllers.ik_controller import pose_error


class T1PickPlaceExpert:
    def __init__(self, env):
        self.env = env
        self.cfg = cfg = env.cfg["expert"]
        self.rotations = {}
        self.targets = {}
        for side, sign in (("left", 1), ("right", -1)):
            yaw = sign * np.deg2rad(cfg["yaw_deg"])
            c, s = np.cos(yaw), np.sin(yaw)
            self.rotations[side] = np.array([[c, -s, 0], [-s, -c, 0], [0, 0, -1]])
            tcp = env.ik.arms[side][1]
            self.targets[side] = tcp.xpos.copy()
            if side == "left" and not env.exchange:
                self.rotations[side] = tcp.xmat.reshape(3, 3).copy()
        self.phase = "start"
        self.actions = self._sequence()

    def act(self):
        return next(self.actions)

    def _move(self, phase, close, *, left=None, right=None, grip=False):
        self.phase = phase
        cfg = self.cfg
        tolerance = cfg["lift_tol_m"] if phase == "lift" else cfg["position_tol_m"]
        goals = self.targets.copy()
        for side, xyz in (("left", left), ("right", right)):
            if xyz is not None:
                goals[side] = np.asarray(xyz)
        required = cfg["grip_steps"] if grip else cfg["dwell_steps"]
        dwell = 0
        while True:
            ready = True
            targets = {}
            for side, (_, tcp) in self.env.ik.arms.items():
                goal = goals[side]
                delta = goal - self.targets[side]
                self.targets[side] = goal if phase == "approach" else (
                    self.targets[side] + delta / max(1, np.linalg.norm(delta) / cfg["travel_per_step_m"]))
                targets[side] = self.targets[side], self.rotations[side]
                error = pose_error(tcp, goal, self.rotations[side])
                ready &= (np.linalg.norm(error[:3]) <= tolerance and
                          np.linalg.norm(error[3:]) <= np.deg2rad(cfg["angle_tol_deg"]))
            dwell = dwell + 1 if ready else 0
            yield self.env.ik.compute_action(targets, close)
            if dwell < required:
                continue
            if grip and (self.env.held["left"], self.env.held["right"]) != close:
                continue
            if phase == "overlap" and self.env.overlap < self.env.exchange["overlap_steps"]:
                continue
            if phase == "transfer" and not self.env.transferred:
                continue
            return

    def _sequence(self):
        cfg = self.cfg
        pick = self.env.obj.xpos - [0, cfg["grasp_offset_m"], 0]
        yield from self._move("approach", (False, False), left=cfg.get("idle_left_xyz"),
                              right=pick + [0, 0, cfg["approach_m"]])
        yield from self._move("descend", (False, False), right=pick)
        yield from self._move("grasp", (False, True), grip=True)
        yield from self._move("lift", (False, True), right=pick + [0, 0, cfg["carry_m"]])
        yield from self._deliver()

    def _deliver(self):
        yield from self._place("right")

    def _place(self, side):
        cfg = self.cfg
        close = (side == "left", side == "right")
        # Measure the carried offset after grasping, including any contact slip.
        offset = self.env.ik.arms[side][1].xpos - self.env.obj.xpos
        goal = self.env.goal.xpos + offset + [0, 0, self.env.geom.size[2]]
        above = goal + [0, 0, cfg["carry_m"]]
        yield from self._move("carry", close, **{side: above})
        yield from self._move("lower", close, **{side: goal + [0, 0, cfg["release_m"]]})
        yield from self._move("release", (False, False), grip=True)
        retreat = above + cfg["retreat_offset_m"]
        yield from self._move("retreat", (False, False), **{side: retreat})
        while True:
            yield from self._move("settle", (False, False))


class T2HandoverExpert(T1PickPlaceExpert):
    def _deliver(self):
        cfg = self.cfg
        center = np.r_[self.env.exchange["center_xy"], self.env.rest_z + cfg["carry_m"]]
        offset = self.env.ik.arms["right"][1].xpos - self.env.obj.xpos
        yield from self._move("present", (False, True), right=center + offset)
        end = self.env.obj.xpos + self.env.obj.xmat.reshape(3, 3)[:, 1] * cfg["grasp_offset_m"]
        yield from self._move("receive", (False, True), left=end)
        yield from self._move("overlap", (True, True), grip=True)
        yield from self._move("transfer", (True, False), grip=True)
        yield from self._move("withdraw", (True, False), right=cfg["retreat_right_xyz"])
        yield from self._place("left")
