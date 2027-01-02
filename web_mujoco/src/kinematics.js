import { CONTROL_CONFIG } from './control-config.js';

// AM-ARM200: six arm joints + one jaw hinge (7 DoF total).
//   joint1 shoulder_pan   (STS3095)  rotates about vertical
//   joint2 shoulder_lift  (STS3095)  pitches the upper arm
//   joint3 elbow_flex     (STS3095)  bends the elbow
//   joint4 wrist_flex     (STS3215)  pitches the wrist
//   joint5 wrist_yaw      (STS3215)  yaws the wrist
//   joint6 wrist_roll     (STS3215)  rolls the wrist
// Limits are mirrored in control_config.json so the PD loop and the sliders
// share one source.
export const ARM_JOINTS = [
  { name: 'joint1', label: 'J1', home: 0, unit: 'rad', color: '#5ee0ff', column: 'left' },
  { name: 'joint2', label: 'J2', home: -0.8, unit: 'rad', color: '#8fd7c1', column: 'left' },
  { name: 'joint3', label: 'J3', home: 1.0, unit: 'rad', color: '#f5d76e', column: 'left' },
  { name: 'joint4', label: 'J4', home: 0.4, unit: 'rad', color: '#ff9f5a', column: 'left' },
  { name: 'joint5', label: 'J5', home: 0, unit: 'rad', color: '#ff7ab6', column: 'right' },
  { name: 'joint6', label: 'J6', home: 0, unit: 'rad', color: '#ffb3e0', column: 'right' }
].map((joint, index) => ({
  ...joint,
  min: CONTROL_CONFIG.jointLimits[index][0],
  max: CONTROL_CONFIG.jointLimits[index][1]
}));

// The jaw is a hinge, not a parallel slide: joint7 is its angle in radians.
// The AM-ARM200 jaw is open at 0 and pinches as the angle goes negative
// (measured from the meshes); the useful range is ~-0.8 (closed) .. 0.5 (open).
export const GRIPPER_JOINTS = [
  { name: 'joint7', label: 'gripper', min: -0.8, max: 0.5, home: 0, unit: 'rad', color: '#d4b3ff', column: 'right' }
];

export function bindJoints(mujoco, model, prefix = '') {
  const type = mujoco.mjtObj.mjOBJ_JOINT.value;
  const entries = [...ARM_JOINTS, ...GRIPPER_JOINTS].map((joint) => {
    const id = mujoco.mj_name2id(model, type, `${prefix}${joint.name}`);
    if (id < 0) throw new Error(`找不到关节 ${joint.name}`);
    return {
      ...joint,
      id,
      qposadr: model.jnt_qposadr[id]
    };
  });
  return {
    prefix,
    all: entries,
    visible: entries.filter((joint) => !joint.hidden),
    byName: Object.fromEntries(entries.map((joint) => [joint.name, joint]))
  };
}

export function readAngles(data, joints) {
  const angles = {};
  joints.all.forEach((joint) => {
    angles[joint.name] = data.qpos[joint.qposadr];
  });
  return angles;
}

export function applyKinematicPose(mujoco, model, data, joints, pose) {
  joints.all.forEach((joint) => {
    if (!Number.isFinite(pose[joint.name])) return;
    const value = Math.min(joint.max, Math.max(joint.min, pose[joint.name]));
    data.qpos[joint.qposadr] = value;
  });
  mujoco.mj_forward(model, data);
}

export function homePose(joints) {
  const pose = {};
  joints.all.forEach((joint) => {
    pose[joint.name] = joint.home;
  });
  return pose;
}
