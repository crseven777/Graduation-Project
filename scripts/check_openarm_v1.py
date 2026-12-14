#!/usr/bin/env python3
"""Verify the configured OpenArm V1 model and run a headless physics smoke test."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(config, steps):
    import mujoco
    import numpy as np

    def same(actual, expected, label):
        require(np.shape(actual) == np.shape(expected), f"{label}: shape mismatch")
        require(np.allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                            rtol=0, atol=1e-10),
                f"{label}: got {actual}, expected {expected}")

    require(sys.version_info >= (3, 10), "Python 3.10+ is required")
    require(mujoco.__version__.split('.')[0] == '3', "MuJoCo 3.x is required")
    require(config['robot'] == 'openarm_v1', "Expected an OpenArm V1 config")
    xml = (ROOT / config['asset']['xml']).resolve()
    require(xml.is_relative_to((ROOT / 'assets/openarm_mujoco/v1').resolve()),
            "XML must be inside assets/openarm_mujoco/v1")
    model = mujoco.MjModel.from_xml_path(str(xml))
    sim = config['simulation']
    for field in ('nq', 'nv', 'nu', 'neq', 'ntendon'):
        require(getattr(model, field) == sim[field], f"Unexpected {field}")
    require(model.nu == 16, "Expected 16 action channels")
    same(model.opt.timestep, sim['timestep'], 'physics timestep')
    same(model.opt.gravity, sim['gravity'], 'gravity')
    require(sim['integrator'] == 'implicitfast' and
            model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
            "Expected implicitfast integrator")
    same(sim['timestep'] * config['control']['physics_steps_per_control'],
         1 / config['control']['frequency_hz'], 'control period')
    require(config['control']['representation'] == 'absolute_joint_position',
            "Expected absolute position targets")

    def get_id(kind, name):
        value = mujoco.mj_name2id(model, kind, name)
        require(value >= 0, f"Missing {kind.name}: {name}")
        return value

    joint_kind = mujoco.mjtObj.mjOBJ_JOINT
    body_kind = mujoco.mjtObj.mjOBJ_BODY
    site_kind = mujoco.mjtObj.mjOBJ_SITE
    channels = config['channels']
    require(len(channels) == 16, "Expected 16 configured channels")
    expected_order = []
    for side in ('left', 'right'):
        expected_order.extend(f'openarm_{side}_joint{i}' for i in range(1, 8))
        expected_order.append(f'openarm_{side}_finger_joint1')
    require([c['joint'] for c in channels] == expected_order,
            "Channel order must be left arm(7), gripper(1), right arm(7), gripper(1)")

    qpos_ids, actuator_ids, all_joint_ids = [], [], []
    for c in channels:
        jid = get_id(joint_kind, c['joint'])
        aid = get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, c['actuator'])
        qpos_ids.append(int(model.jnt_qposadr[jid]))
        actuator_ids.append(aid)
        all_joint_ids.append(jid)
        kind = {'hinge': mujoco.mjtJoint.mjJNT_HINGE,
                'slide': mujoco.mjtJoint.mjJNT_SLIDE}[c['type']]
        require(model.jnt_type[jid] == kind, f"Wrong type: {c['joint']}")
        require(model.jnt_limited[jid], f"Unlimited joint: {c['joint']}")
        same(model.jnt_range[jid], c['joint_range'], c['joint'] + ' range')
        same(model.jnt_axis[jid], c['axis'], c['joint'] + ' axis')
        require(model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT,
                f"Actuator must directly drive a joint: {c['actuator']}")
        require(model.actuator_trnid[aid, 0] == jid, f"Wrong target: {c['actuator']}")
        require(model.actuator_ctrllimited[aid] and model.actuator_forcelimited[aid],
                f"Missing actuator limits: {c['actuator']}")
        same(model.actuator_ctrlrange[aid], c['ctrl_range'], c['actuator'] + ' ctrlrange')
        same(model.actuator_forcerange[aid], c['force_range'], c['actuator'] + ' forcerange')
        same(model.actuator_gear[aid], [1, 0, 0, 0, 0, 0], c['actuator'] + ' gear')
        require(model.actuator_gaintype[aid] == mujoco.mjtGain.mjGAIN_FIXED and
                model.actuator_biastype[aid] == mujoco.mjtBias.mjBIAS_AFFINE and
                model.actuator_dyntype[aid] == mujoco.mjtDyn.mjDYN_NONE,
                f"Expected position servo: {c['actuator']}")
        same(model.actuator_gainprm[aid, 0], c['kp'], c['actuator'] + ' kp')
        same(model.actuator_biasprm[aid, :3], [0, -c['kp'], -c['kv']],
             c['actuator'] + ' position bias')
    require(sorted(actuator_ids) == list(range(model.nu)), "Duplicate/missing actuators")

    finger_pairs = []
    for side, g in config['grippers'].items():
        j1 = get_id(joint_kind, g['driven_joint'])
        j2 = get_id(joint_kind, g['follower_joint'])
        all_joint_ids.append(j2)
        require(model.jnt_type[j2] == mujoco.mjtJoint.mjJNT_SLIDE and model.jnt_limited[j2],
                f"Expected limited follower slide: {side}")
        same(model.jnt_range[j2], g['follower_range'], side + ' follower range')
        same(model.jnt_axis[j2], g['follower_axis'], side + ' follower axis')
        matches = [i for i in range(model.neq)
                   if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
                   and model.eq_obj1id[i] == j1 and model.eq_obj2id[i] == j2]
        require(len(matches) == 1, f"Missing finger equality: {side}")
        eq = matches[0]
        require(model.eq_active0[eq], f"Inactive finger equality: {side}")
        same(model.eq_data[eq, :5], g['equality_polycoef'], side + ' equality')
        tid = get_id(mujoco.mjtObj.mjOBJ_TENDON, g['tendon'])
        start, count = int(model.tendon_adr[tid]), int(model.tendon_num[tid])
        same(model.wrap_objid[start:start + count], [j1, j2], side + ' tendon joints')
        same(model.wrap_type[start:start + count], [mujoco.mjtWrap.mjWRAP_JOINT] * 2,
             side + ' fixed tendon type')
        same(model.wrap_prm[start:start + count], g['tendon_coefficients'], side + ' tendon')
        finger_pairs.append((side, int(model.jnt_qposadr[j1]), int(model.jnt_qposadr[j2])))
    require(sorted(all_joint_ids) == list(range(model.njnt)), "Unverified/duplicate joints")
    require(not np.any(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE), "Base must be fixed")
    base = get_id(body_kind, config['asset']['base_body'])
    require(model.body_parentid[base] == 0 and model.body_jntnum[base] == 0,
            "Expected base welded to world")
    origin = get_id(site_kind, config['asset']['origin_site'])
    same(model.site_pos[origin], config['asset']['origin_position'], 'arm origin')
    get_id(site_kind, config['asset']['world_site'])
    get_id(mujoco.mjtObj.mjOBJ_GEOM, config['asset']['floor_geom'])
    for side, ee in config['end_effectors'].items():
        wrist = get_id(body_kind, ee['wrist_body'])
        hand = get_id(body_kind, ee['hand_body'])
        tcp = get_id(body_kind, ee['tcp_body'])
        site = get_id(site_kind, ee['control_site'])
        require(model.site_bodyid[site] == wrist and model.body_parentid[hand] == wrist
                and model.body_parentid[tcp] == hand, f"Unexpected EE hierarchy: {side}")
        same(model.site_pos[site], ee['site_position_in_wrist'], side + ' wrist site position')
        same(model.site_quat[site], ee['site_quaternion_wxyz'], side + ' wrist site rotation')
        same(model.body_pos[hand], ee['hand_position_in_wrist'], side + ' hand offset')
        same(model.body_pos[tcp], ee['tcp_position_in_hand'], side + ' TCP offset')
    require(config['cameras']['modality'] == 'rgb', "Only RGB observations are supported")
    for name in config['cameras']['names']:
        cid = get_id(mujoco.mjtObj.mjOBJ_CAMERA, name)
        same(model.cam_fovy[cid], config['cameras']['fovy_degrees'], name + ' fovy')

    data = mujoco.MjData(model)
    key = get_id(mujoco.mjtObj.mjOBJ_KEY, sim['home_keyframe'])
    mujoco.mj_resetDataKeyframe(model, data, key)
    same(data.qpos[qpos_ids], [c['home'] for c in channels], 'home state in standard order')
    same(data.ctrl[actuator_ids], [c['home'] for c in channels], 'home targets')
    for _, j1, j2 in finger_pairs:
        same(data.qpos[j1], data.qpos[j2], 'home finger coupling')
    require(np.all(data.qpos >= model.jnt_range[:, 0]) and
            np.all(data.qpos <= model.jnt_range[:, 1]), "Home exceeds joint limits")
    require(np.all(data.ctrl >= model.actuator_ctrlrange[:, 0]) and
            np.all(data.ctrl <= model.actuator_ctrlrange[:, 1]), "Home exceeds ctrl limits")
    mujoco.mj_forward(model, data)
    for step in range(steps):
        mujoco.mj_step(model, data)
        require(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all(),
                f"Nonfinite state at step {step + 1}")
        require(not any(w.number for w in data.warning), f"MuJoCo warning at step {step + 1}")
    same(data.time, steps * model.opt.timestep, 'elapsed simulation time')

    print(f"OpenArm V1 | MuJoCo {mujoco.__version__} | Python {sys.version.split()[0]}")
    print(f"XML: {xml.relative_to(ROOT)}")
    print(f"Fixed base | nq={model.nq}, nv={model.nv}, nu={model.nu}, neq={model.neq}")
    print("Standard order (joint -> actuator | joint range | ctrl range | qpos index):")
    for i, (c, qid) in enumerate(zip(channels, qpos_ids)):
        print(f"  {i:2}: {c['joint']} -> {c['actuator']} | "
              f"{c['joint_range']} | {c['ctrl_range']} {c['unit']} | {qid}")
    print(f"Control: {config['control']['frequency_hz']} Hz, "
          f"{config['control']['physics_steps_per_control']} physics steps/action")
    for side, j1, j2 in finger_pairs:
        print(f"{side} gripper: finger1 directly actuated; finger2 equality follower; "
              f"final coupling residual={abs(data.qpos[j1] - data.qpos[j2]):.3g} m")
    print("EE control sites are at wrists; hand_tcp bodies are 0.1951 m along wrist +Z.")
    print("Floor/lights present; no tabletop/task objects. RGB camera names verified; no rendering.")
    print(f"PASS: verified all joints/actuators/limits; {steps} physics steps, "
          f"{data.time:.3f} simulated seconds; finite state, zero MuJoCo warnings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/openarm_v1.yaml',
                        help='YAML config path (relative paths use the current directory)')
    parser.add_argument('--steps', type=int, default=100, help='Physics steps, at least 1 (default: 100)')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be at least 1')
    try:
        import yaml
        with args.config.open(encoding='utf-8') as stream:
            config = yaml.safe_load(stream)
        check(config, args.steps)
    except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
