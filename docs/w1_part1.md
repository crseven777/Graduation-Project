# W1 Part 1 — local environment and OpenArm V1 audit

Read `README.md` and `AGENTS.md` first. No packages installed, no external model files modified,
and no code reused from earlier robot projects. Scope: fixed-base OpenArm V1, RGB, LeRobot ACT.

## Environment inventory

Direct imports were checked with each interpreter (not just package metadata). `—` means missing;
all present packages imported successfully. No inspected environment contains LeRobot.
`~/anaconda3`, `~/miniforge3`, `~/mambaforge`, `/opt/conda`, and conventional
`~/.virtualenvs`, `~/venvs`, `~/.venvs` directories were absent. Conda registry,
`~/miniconda3/envs`, home-directory venv markers, `/opt`, `/tmp`, and system Python were inspected.
`python`/`python3` on PATH resolve to Miniconda base; `/usr/bin/python3.10` is system Python.
The project-local `.conda-ubuntu` environment is registered in Conda despite lacking a history marker.

| Interpreter | Python | mujoco | torch | lerobot | cv2 | yaml | numpy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `/usr/bin/python3` | 3.10.12 | — | — | — | — | 5.4.1 | — |
| `~/miniconda3/bin/python` | 3.13.11 | — | — | — | — | 6.0.3 | — |
| `~/miniconda3/envs/booster/bin/python` | 3.8.20 | 3.2.3 | 2.0.1 | — | — | 6.0.3 | 1.21.6 |
| `~/miniconda3/envs/g1_deploy/bin/python` | 3.10.20 | — | — | — | — | 6.0.3 | — |
| `~/bme1323/dermamnist_benchmark/.conda-ubuntu/bin/python` | 3.12.16 | — | 2.9.1+cu126 | — | — | 6.0.3 | 2.2.6 |
| `~/cs172-project/.venv/bin/python` | 3.10.12 | — | 2.6.0+cu124 | — | 4.11.0 | 6.0.3 | 1.26.4 |
| `~/wll_backup/GR00T-WholeBodyControl/.venv_sim/bin/python` | 3.10.20 | 3.6.0 | 2.10.0+cu128 | — | 4.11.0 | 6.0.3 | 1.26.4 |
| `~/wll_backup/GR00T-WholeBodyControl/.venv_teleop/bin/python` | 3.10.20 | 3.6.0 | 2.10.0+cu128 | — | 4.11.0 | 6.0.3 | 1.26.4 |
| `~/.local/share/uv/tools/kimi-cli/bin/python` | 3.13.11 | — | — | — | — | 6.0.3 | — |

Selected `~/wll_backup/GR00T-WholeBodyControl/.venv_sim/bin/python` solely as an existing
Python 3.10.20 / MuJoCo 3.6.0 runtime. No backup project code is imported or adapted.
The matching teleop venv is also usable. `booster` has MuJoCo but Python 3.8 is below the
project minimum. No environment is ready for ACT training because LeRobot is absent.

## XML choice and provenance

External checkout: `enactic/openarm_mujoco`, revision
`e7deadedb4efab16f7ae9dae0261bcefc726ae6e` (clean working tree during inspection).
The checkout is ignored by Git; reproduce it with that exact revision before running the checker.
All V1 XML files were inspected, including common defaults, arm components, assembly,
scene, and single/bimanual position/effort actuators.

- **Selected:** `v1/pedestal/pedestal.xml`: common defaults + fixed bimanual assembly +
  position actuators + floor/lights. Best baseline for future T1/T2 tabletop scenes;
  the upstream scene itself contains no table or manipulation objects.
- `v1/pedestal/bimanual.xml`: the same fixed robot and position servos without the scene floor/lights.
- `v1/openarm_bimanual.xml`: compatibility wrapper attaching `pedestal/bimanual.xml`;
  floorless and uses the model-attachment mechanism unnecessarily for this smoke test.
- `v1/pedestal/pedestal_effort.xml`: torque-controlled arms with position-controlled grippers;
  not selected for absolute position actions. Single-arm XMLs do not meet the bimanual contract.
- `components/single_arm.xml` uses different names and shoulder ranges; do not substitute
  its limits for the bimanual components. No V2 assets were used.

## Verified state/action contract

The authoritative ordered list is `channels` in `configs/openarm_v1.yaml`:

```text
[openarm_left_joint1, openarm_left_joint2, openarm_left_joint3,
 openarm_left_joint4, openarm_left_joint5, openarm_left_joint6,
 openarm_left_joint7, openarm_left_finger_joint1,
 openarm_right_joint1, openarm_right_joint2, openarm_right_joint3,
 openarm_right_joint4, openarm_right_joint5, openarm_right_joint6,
 openarm_right_joint7, openarm_right_finger_joint1]
```

Arm joint `openarm_SIDE_jointN` maps directly to `SIDE_jointN_ctrl`;
`openarm_SIDE_finger_joint1` maps to `SIDE_finger1_ctrl`. All 16 actuators are position
servos, with unit gear and explicit control/force limits. Config records exact joint/ctrl
ranges, axes, kp, kv, force bounds, and home targets. Arm coordinates are radians;
finger coordinates are meters of **one finger's slide**, not jaw aperture or motor angle.
Arm force bounds are N·m and gripper force bounds are N.

- Raw MuJoCo `nq=nv=18`, `nu=16`, `neq=2`, `ntendon=2`. Each arm has 7 hinges and
  2 finger slides. Controlled qpos indices: `[0,1,2,3,4,5,6,7,9,10,11,12,13,14,15,16]`;
  follower finger indices are 8 and 17. Never treat `qpos[:16]` as the 16-element state.
- Each `openarm_SIDE_finger_joint2` follows `finger_joint1` through an active joint
  equality with polynomial `[0,1,0,0,0]` (q1=q2). Both slides have `[0,0.044]` m
  joint limits and opposite local Y axes. Equal positive coordinates move the fingers apart.
  Equality constraints are compliant numerical constraints, not an eliminated coordinate.
- `split_left` and `split_right` fixed tendons each compute `0.5*q1 + 0.5*q2`.
  The position actuators directly drive finger1; they do **not** drive these tendons.
- Gripper **ctrl** range is `[-0.005,0.044]` m, inherited from `motor_finger`.
  The negative target can provide closing preload against the physical lower joint limit;
  it does not mean negative physical finger travel. Nominal closed/open coordinates: 0 / 0.044 m.
- J1/J2 limits differ between left and right. J7 local axis is `[0,-1,0]` left,
  `[0,1,0]` right. Use the config verbatim rather than assuming identical arm conventions.
- `openarm_body_link0` has no joint and is welded to world. `arm_origin` is at
  `[0,0,0.697]` m; shoulder mounts are `[0,+0.030,0.697]` / `[0,-0.030,0.697]` m.
- Wrist bodies: `openarm_left_link7`, `openarm_right_link7`. Existing sites:
  `left_ee_control_point`, `right_ee_control_point`, at wrist-local `[0,0,0]`,
  quaternion wxyz `[0,1,0,0]`. These are not grasp-center TCP sites.
- `openarm_SIDE_hand` is at `[0,0,0.1001]` relative to link7;
  `openarm_SIDE_hand_tcp` is a **body**, not a site, at `[0,0,0.095]` relative to hand.
  Total TCP offset is 0.1951 m along wrist +Z. Future IK should deliberately choose its frame.
- Existing cameras: `front_camera`, `side_camera`, FOV 90 degrees. Config selects RGB,
  224×224; rendering is not exercised by this physics-only check.
- Physics: 0.001 s, implicitfast, gravity `[0,0,-9.81]`; 20 Hz control corresponds
  to 50 physics steps per action. Home has both elbows at 1.570796 rad, fingers at
  0.044 m, other controlled coordinates at zero.

## Reproduction and smoke result

From the repository root:

```bash
/home/wll/wll_backup/GR00T-WholeBodyControl/.venv_sim/bin/python -B scripts/check_openarm_v1.py --config configs/openarm_v1.yaml --steps 100
```

**PASS:** all 18 joints and 16 actuators verified, limits/gains/transmissions checked,
2 equality couplings and 2 fixed tendons checked, fixed base and EE frames checked,
home keyframe loaded, 100 physics steps = 0.100 s, finite states, zero MuJoCo warnings.
Final left/right finger coupling residuals: approximately 1.05e-9 / 2.49e-8 m.
This is a model-load/physics check, not a grasping, rendering, or policy-control benchmark.
`--help` also works with system Python without importing simulation dependencies.
