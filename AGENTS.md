# AGENTS.md — Repository Rules & Project Memory

This file defines the hard constraints, technical scope, and engineering conventions for AI coding agents working in `/home/wll/Graduation_Project`.

## 1. Mission & Non-Negotiable Principles

- **Primary Goal**: Deliver a clean, reproducible, end-to-end graduation project on time. Always optimize for **reliability, simplicity, and fast end-to-end closure** over architectural novelty or feature bloat.
- **Schedule Reality**:
  - Total effective engineering budget is **~8 weeks** across two phases:
    1. **Phase 1 (Current semester W1–W3 + Winter break)**: Complete all **MuJoCo simulation**, scripted data generation, LeRobot ACT training, ablation, and generalization benchmarks.
    2. **Phase 2 (Next semester W1–W5, before late-April thesis submission)**: Complete **OpenArm 1.0 real-robot** bring-up (`openarm_can` + RGB camera), low-cost data collection, and closed-loop ACT deployment.
  - Keep Phase 1 completely decoupled from physical hardware so simulation work never blocks on lab access.

## 2. Strict Scope Boundaries (Do NOT Add Unless Explicitly Requested)

- **Algorithms**:
  - **Mandatory**: **ACT** via **LeRobot**.
  - **Optional**: **2D Diffusion Policy** via **LeRobot** (ONLY if sharing the exact same LeRobot RGB dataset with zero extra data pipeline).
  - **Explicitly Excluded**: Do NOT implement or introduce **DP3**, point-cloud pipelines, depth-to-point-cloud projection, **GR00T**, or large VLA foundation models.
- **Hardware & Robot Scope**:
  - Target robot is **fixed-base OpenArm 1.0** with **symmetric parallel grippers** (left dexterous hand will be swapped back to the original gripper).
  - **Explicitly Excluded**: Do NOT add mobile base control (Ranger Mini 3.0), lifting column control, multi-DoF dexterous hand policies, or heavy ROS 2 / MoveIt 2 stacks unless explicitly instructed.
- **Sensors**:
  - Use **RGB images only**. Even though the lab has a depth camera, only consume its RGB stream; do not build depth calibration or point-cloud preprocessing.
- **Tasks**:
  - **T1**: Single-arm Pick & Place (mandatory in sim and real).
  - **T2**: Bimanual Handover (mandatory in sim, target in real).
  - Do NOT spend time on T3 (bimanual cooperative carry) unless T1 and T2 are completely finished.

## 3. Hardware, Compute & Data Contracts

- **Robot DoF & Ordering (Standardize Early)**:
  - **16-DoF** total: `[left_arm (7), left_gripper (1), right_arm (7), right_gripper (1)]`.
  - Verify against **OpenArm V1** (`enactic/openarm_mujoco` V1 assets), NOT OpenArm V2.
  - Default action representation: **absolute target joint positions** (or explicitly configured delta with clamping) at a unified control rate (**20 Hz** recommended for sim/real parity).
- **Compute Budget**:
  - Local GPU is **RTX 4060 Laptop (8 GB VRAM)**.
  - Keep default training configs safe for 8 GB VRAM: image resolution `224×224` or `320×240`, `batch_size` `8–16`, `num_workers` modest (`2–4`), AMP/bf16/fp16 enabled where supported.
- **Dataset Format**:
  - Standardize on **LeRobot dataset format** for training so ACT and optional 2D-DP share one dataset cleanly.
  - Intermediate raw episode recording (if used) should stay minimal (RGB frames + joint states + actions + timestamps + metadata JSON).
- **Real-Robot Data Collection (No Teleop Rig)**:
  - Default design for Phase 2: **gravity-compensation kinesthetic teaching (record joint trajectory only) → occlusion-free trajectory replay (record clean RGB + joint state/action)**.
  - Fallback: keyboard or gamepad Cartesian incremental IK teleoperation.
  - Do NOT assume public OpenArm datasets can transfer zero-shot to the lab's real robot.
- **Clean-Slate Implementation (Do NOT Reuse Legacy G1 Repo)**:
  - Do **NOT** copy or adapt code from the older `crseven777/mujoco_vla_project` repository. Audit confirmed it is heavily coupled to Unitree G1, lacks 6-DoF orientation control and contact-rich grasping physics, uses brittle monkey-patches (`sys.argv`, `Module.cuda`, `resnet18`) for legacy standalone ACT, and hides failures behind silent `ZeroActionPolicy` fallbacks.
  - Build minimal, clean, native **OpenArm 1.0 + MuJoCo 3.x + LeRobot** code from scratch.

## 4. Planned Repository Layout

```text
assets/        # OpenArm 1.0 V1 MJCF/URDF and T1/T2 MuJoCo scene XMLs
configs/       # YAML configs (tasks, cameras, controllers, training, eval)
controllers/   # Bimanual IK/PD controllers and T1/T2 scripted experts
envs/          # MuJoCo environments, RGB camera wrapper, episode recorder
scripts/       # Data collection, LeRobot conversion, training, visualization
benchmark/     # Online rollout evaluation, metrics, CSV/plot generation
real/          # Phase 2: openarm_can interface, RGB capture, replay recorder, ACT runner
docs/          # Hardware checklist notes, experiment logs
```

## 5. Engineering & Safety Conventions

- **Config-Driven**: Put joint names, joint limits, camera settings, task randomization ranges, and policy hyperparameters in `configs/*.yaml` rather than hardcoding them in scripts.
- **Minimal, Testable Scripts**: Every script in `scripts/` and `benchmark/` should expose clear CLI arguments (`--help`) and support a fast smoke-test mode (e.g., 1–2 episodes or short duration) for quick verification.
- **Keep Git Clean**: Never commit large datasets (`data/`), model weights (`checkpoints/`, `outputs/`), or rendered videos. Ensure `.gitignore` covers them once created.
- **Real-Robot Safety (Mandatory for all code in `real/`)**:
  - Enforce hard joint position limits before sending any command to `openarm_can`.
  - Enforce per-step maximum joint delta clamping (velocity/step-size safety cap).
  - Always perform a slow interpolated move (soft ramp) from current joint state to initial pose before starting policy control or trajectory replay.
  - Provide an immediate safe-stop path on `KeyboardInterrupt` (`Ctrl+C`) or error (stop sending motion commands / hold safely without sudden torque spikes).
  - Require a dry-run / print-only mode to verify observation shapes and action ranges before enabling live motor commands.

## 6. Agent Working Rules

- Read `README.md` and relevant `configs/` before proposing architectural changes.
- Do not install unnecessary packages or introduce competing frameworks (stick to MuJoCo 3.x, Python 3.10+, LeRobot, PyTorch, OpenCV, `openarm_can`).
- Verify code changes with a minimal runnable check (syntax/import check or headless MuJoCo smoke test) before reporting completion.
- Keep responses and documentation concise, concrete, and aligned with the current phase.
