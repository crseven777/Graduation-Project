"""World-frame TCP control for the V1 position servos."""
import mujoco
import numpy as np


def pose_error(body, position, rotation):
    """Translation (m) and shortest world rotation vector (rad)."""
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, (rotation @ body.xmat.reshape(3, 3).T).ravel())
    omega = np.empty(3)
    mujoco.mju_quat2Vel(omega, quat, 1.0)
    return np.r_[position - body.xpos, omega]


class IKController:
    def __init__(self, model, data, robot, scene):
        self.model, self.data = model, data
        self.ik = scene["ik"]
        control = scene["control"]
        period = 1 / control["frequency_hz"]
        self.substeps = round(period / model.opt.timestep)
        if self.substeps < 1 or not np.isclose(self.substeps * model.opt.timestep, period):
            raise ValueError("Control period must span whole physics steps")

        channels = robot["channels"]
        joints = [model.joint(c["joint"]).id for c in channels]
        self.qpos = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.act = np.array([model.actuator(c["actuator"]).id for c in channels])
        self.kp = model.actuator_gainprm[self.act, 0]
        self.low, self.high = model.actuator_ctrlrange[self.act].T
        self.delta = np.tile([control["max_joint_step_rad"]] * 7 +
                             [control["max_gripper_step_m"]], 2)
        self.arms = {}
        for side, start in (("left", 0), ("right", 8)):
            arm = slice(start, start + 7)
            limits = model.jnt_range[joints[arm]]
            self.low[arm] = np.maximum(self.low[arm], limits[:, 0])
            self.high[arm] = np.minimum(self.high[arm], limits[:, 1])
            name = robot["end_effectors"][side]["tcp_body"]
            self.arms[side] = (arm, data.body(name))
        self.grippers = robot["grippers"]
        self.open = [self.grippers[s]["open_joint_position"] for s in self.arms]
        self.closed = control["close_preload_m"]
        mujoco.mj_forward(model, data)

    def state(self):
        """Left seven hinges, driven slide, right seven hinges, driven slide."""
        return self.data.qpos[self.qpos]

    def action(self):
        """Absolute servo commands in the same order, including finger preload."""
        return self.data.ctrl[self.act]

    def _solve(self, side, arm, body, target, q):
        cfg = self.ik
        jac = np.empty((6, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jac[:3], jac[3:], body.id)
        j = jac[:, self.dofs[arm]]
        error = pose_error(body, *target)
        j[3:] *= cfg["orientation_weight_m"]
        error[3:] *= cfg["orientation_weight_m"]
        inverse = np.linalg.solve(j @ j.T + cfg["damping"]**2 * np.eye(6), j).T
        posture = cfg["posture_gain"] * (np.asarray(cfg["posture_rad"][side]) - q)
        # Damped task correction plus (I - J_dls J) times the posture step.
        dq = inverse @ (cfg["gain"] * error - j @ posture) + posture
        # Preserve the direction of the task step, then compensate servo load.
        dq /= max(1, np.max(np.abs(dq) / self.delta[arm]))
        return q + dq + self.data.qfrc_bias[self.dofs[arm]] / self.kp[arm]

    def compute_action(self, targets, close=(False, False)):
        """Map {side: (xyz, 3x3 rotation)} to a command without advancing physics."""
        q = self.state()
        desired = q.copy()
        for side, (arm, body) in self.arms.items():
            desired[arm] = self._solve(side, arm, body, targets[side], q[arm])
        desired[7::8] = np.where(close, self.closed, self.open)
        return self.clamp_action(desired)

    def clamp_action(self, desired):
        desired = np.asarray(desired, dtype=float)
        if desired.shape != self.act.shape or not np.isfinite(desired).all():
            raise ValueError("Expected a finite 16-DoF action")
        previous = self.action()
        command = previous + np.clip(desired - previous, -self.delta, self.delta)
        command = np.clip(command, self.low, self.high)
        if not np.isfinite(command).all():
            raise ValueError("Non-finite IK command")
        return command

    def step(self, targets, close=(False, False)):
        """Track TCP targets for one control tick and return the applied action."""
        command = self.compute_action(targets, close)
        self.data.ctrl[self.act] = command
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        mujoco.mj_forward(self.model, self.data)
        return command
