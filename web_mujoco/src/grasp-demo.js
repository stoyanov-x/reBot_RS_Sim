import { Quaternion, Vector3 } from 'three';
import { ARM_JOINTS, homePose } from './kinematics.js';
import { graspOrientation, planGraspDescent, planGraspPlacement } from './grasp-descent.js';
import { MAX_GRASP_FRAME_AGE_MS, validateGraspReobservation } from './grasp-reobservation.js';
import { createPosePlanner } from './pose-ik.js';
import { motionBlend } from './motion-safety.js';
import { ARM_TAU_LIMIT } from './pd-control.js';

// AM-ARM200 has six arm joints, so the demo routes through the 6-DoF pose
// planner (planGraspDescent / planGraspPlacement) rather than the position-only
// IK path. Boxes declare a yaw period so the jaw axis snaps to a face normal;
// the cylinder has no preferred yaw.
export const VISION_TARGETS = [
  { id: 'red', body: 'red_cube', labelKey: 'vision.red', color: '#ef5260', graspHalfWidth: 0.030, graspYawPeriod: Math.PI / 2 },
  { id: 'blue', body: 'blue_block', labelKey: 'vision.blue', color: '#45aef2', graspHalfWidth: 0.030, graspYawPeriod: Math.PI / 2 },
  { id: 'yellow', body: 'yellow_cylinder', labelKey: 'vision.yellow', color: '#e6d957', graspHalfWidth: 0.025 }
];

export const STORAGE_ZONES = {
  red: { x: 0.26, y: -0.12, z: 0.070 },
  blue: { x: 0.26, y: 0.00, z: 0.072 },
  yellow: { x: 0.26, y: 0.12, z: 0.072 }
};

export const STACK_TARGETS = {
  blue: { x: 0.24, y: 0.10, z: 0.072 },
  red: { x: 0.24, y: 0.10, z: 0.114 },
  yellow: { x: 0.24, y: 0.10, z: 0.156 }
};

// The AM-ARM200 jaw is a hinge: open is a positive angle (fingers apart),
// closed is a negative angle (fingers pinched). Measured from the meshes.
const OPEN_WIDTH = 0.4;
// The jaw at 0 rad still leaves a fingertip gap; a firm pinch needs a negative
// angle (menagerie-style hinge, tuned for the AM-ARM200 gripper).
const CLOSE_WIDTH = -0.6;
// The fixed finger sits a few mm from the TCP along the opening axis, so the
// grasp target is shifted to land that finger on the object's near face.
const FIXED_FINGER_OFFSET = 0.009;
// Extra gap so the fixed finger clears the object during the descent; the moving
// finger then presses the object across this gap when the jaw closes.
const DESCENT_CLEARANCE = 0.004;
// Keep the fingertips above the table during the descent (they sit below the
// TCP). The AM-ARM200 fingertip is ~5 cm past the gripper_end TCP, so the TCP
// must sit ~5 cm ABOVE the object centre for the fingers to wrap the object's
// middle instead of the table.
const GRASP_TIP_CLEARANCE = 0.015;
const GRASP_HEIGHT_ABOVE_CENTRE = 0.05;
// How high the TCP carries the object above the table. The object hangs ~5 cm
// below the TCP (the fingertip offset), so a small lift clears the table; a
// larger one would be a near-horizontal reach the mounted arm cannot hold.
const LIFT_CARRY_HEIGHT = 0.09;
const GRASP_ROTATION_LIMIT = 0.35;
const MOVE_TIMEOUT = 8.0;
const GRASP_ROTATION_TOLERANCE = 0.12;
const PLACE_PRESS_DEPTH = 0.002;
const SUPPORT_SETTLE_TIME = 0.10;
const TOWER_SETTLE_TIME = 0.35;
const DROP_XY_TOLERANCE = 0.015;
const MAX_PLACEMENT_SPEED = 0.035;
const STACK_RETREAT_CLEARANCE = 0.12;
const STACK_DEPART_OFFSET = { x: -0.05, y: -0.08 };
const STACK_READY_POSE = {
  joint1: 0,
  joint2: -0.6,
  joint3: 0.8,
  joint4: 0.8,
  joint5: 0,
  joint6: 0
};
const GRASP_REST_POSE = {
  joint1: 0,
  joint2: -0.8,
  joint3: 1.0,
  joint4: 0.4,
  joint5: 0,
  joint6: 0
};
const REST_JOINT_SPEED = 1.6;
const PREGRASP_PREPARE_TIMEOUT = 2.4;
const PREGRASP_ALIGN_TIMEOUT = 2.2;
const PREGRASP_JOINT_TOLERANCE = 0.055;
const CAMERA_FACING_POSE = {
  ...STACK_READY_POSE,
  joint4: 1.4
};
const REACTION_CENTER_TIMEOUT = 1.8;
const REACTION_JOINT_TOLERANCE = 0.07;
const REACTION_GRIP_TOLERANCE = 0.05;
const STACK_CENTER_TIMEOUT = 1.4;
const HAPPY_REACTION = [
  { hold: 0.48, timeout: 1.00, offset: { joint5: -0.55 } },
  { hold: 0.48, timeout: 1.00, offset: { joint5: 0.55 } },
  { hold: 0.35, timeout: 0.85, offset: {} },
  { hold: 0.65, timeout: 1.15, offset: { joint5: 0.36 } },
  { hold: 0.40, timeout: 1.00, offset: {}, grip: 0 },
  { hold: 0.48, timeout: 1.10, offset: {}, grip: OPEN_WIDTH }
];
const SHY_REACTION = [
  { hold: 0.75, timeout: 1.25, offset: { joint2: -0.10, joint3: 0.06, joint5: 0.34 } },
  { hold: 0.75, timeout: 1.25, offset: { joint2: -0.14, joint3: 0.10, joint5: 0.48 } },
  { hold: 0.50, timeout: 1.00, offset: {} }
];
const STAGE_PROGRESS = {
  idle: 0,
  preparing: 0.025,
  aligning: 0.055,
  centering: 0.04,
  opening: 0.08,
  approach: 0.22,
  reobserving: 0.26,
  'correcting-approach': 0.30,
  descend: 0.38,
  closing: 0.50,
  lift: 0.64,
  transfer: 0.76,
  place: 0.86,
  release: 0.94,
  retreat: 0.97,
  depart: 0.985,
  settling: 0.99,
  returning: 0.995,
  'celebrate-centering': 0.992,
  celebrate: 0.996,
  'shy-centering': 0.992,
  shy: 0.996,
  complete: 1,
  failed: 1
};

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

export function createGraspDemo({
  mujoco,
  model,
  data,
  joints,
  physics,
  ik,
  workspaceOffset = { x: 0, y: 0 },
  visionTargets = VISION_TARGETS,
  storageZones = STORAGE_ZONES,
  getObserverPosition,
  reobserveGrasp,
  onChange
}) {
  const bodyType = mujoco.mjtObj.mjOBJ_BODY.value;
  const geomType = mujoco.mjtObj.mjOBJ_GEOM.value;
  const prefix = joints.prefix || '';
  const tableBodyId = mujoco.mj_name2id(model, bodyType, 'task_table');
  const fingerBodies = new Set([
    mujoco.mj_name2id(model, bodyType, `${prefix}gripper_left`),
    mujoco.mj_name2id(model, bodyType, `${prefix}gripper_right`)
  ]);
  const fixedTipGeom = mujoco.mj_name2id(model, geomType, `${prefix}fixed_jaw_pad_1`);
  const movingTipGeom = mujoco.mj_name2id(model, geomType, `${prefix}moving_jaw_pad_1`);
  // The 6-DoF planner is kinematic: it returns angles whose static gravity
  // torque can exceed the servo's stall torque, and the arm then sags instead
  // of reaching the pose. Reject any solution that needs more than ~70% of the
  // servo's torque so the planned pose is one the servos can actually hold.
  function torqueFeasible(angles) {
    const scratch = new mujoco.MjData(model);
    try {
      for (const { name } of ARM_JOINTS) {
        scratch.qpos[joints.byName[name].qposadr] = angles[name];
      }
      mujoco.mj_forward(model, scratch);
      return ARM_JOINTS.every(({ name }, index) => {
        const dof = model.jnt_dofadr[joints.byName[name].id];
        return Math.abs(scratch.qfrc_bias[dof]) < 0.4 * ARM_TAU_LIMIT[index];
      });
    } finally {
      scratch.delete();
    }
  }
  // World direction the jaw opens along (fixed -> moving fingertip) for a given
  // arm pose. Measured on a scratch data so it matches the pose the arm will
  // actually hold during the descent, not the tilted approach pose.
  function jawOpeningAxisFor(angles) {
    if (fixedTipGeom < 0 || movingTipGeom < 0) return null;
    const scratch = new mujoco.MjData(model);
    try {
      for (const { name } of ARM_JOINTS) {
        scratch.qpos[joints.byName[name].qposadr] = angles[name];
      }
      scratch.qpos[joints.byName.joint7.qposadr] = OPEN_WIDTH;
      mujoco.mj_kinematics(model, scratch);
      const fixed = [0, 1, 2].map((k) => scratch.geom_xpos[fixedTipGeom * 3 + k]);
      const moving = [0, 1, 2].map((k) => scratch.geom_xpos[movingTipGeom * 3 + k]);
      const axis = [0, 1, 2].map((k) => moving[k] - fixed[k]);
      const length = Math.hypot(axis[0], axis[1], axis[2]);
      if (length < 1e-6) return null;
      return { x: axis[0] / length, y: axis[1] / length, z: axis[2] / length };
    } finally {
      scratch.delete();
    }
  }
  // Solve a wrist-down pose at a target position, split into a reorient step
  // above the target and a final vertical drop, so the fingers never sweep
  // through the object while the arm reorients.
  function planWristDownMove(x, y, z, seedAngles) {
    const bearing = Math.atan2(y - (workspaceOffset.y || 0), x - (workspaceOffset.x || 0));
    const radialPitchAxis = new Vector3(-Math.sin(bearing), Math.cos(bearing), 0);
    const planner = createPosePlanner(mujoco, model, data, joints, ik.bodyId);
    try {
      // The STS3215 wrist cannot hold a perfectly vertical grasp against
      // gravity (it needs ~2.4 rad of flex), so prefer a wrist tilted forward
      // about the radial axis; fall back to steeper tilts rather than 0.
      for (const tilt of [35, 30, 40, 25, 20, 10, 0]) {
        const wristDown = new Quaternion().setFromAxisAngle(radialPitchAxis, -tilt * Math.PI / 180)
          .multiply(new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), bearing))
          .multiply(new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), Math.PI / 2));
        const grasp = planner.solve([x, y, z], wristDown, seedAngles);
        if (grasp && grasp.positionError < 0.02 && torqueFeasible(grasp.angles)) {
          return { phase: 'grasp', reorient: grasp.angles, grasp: grasp.angles, tilt };
        }
      }
      return null;
    } finally {
      planner.dispose();
    }
  }
  // Position IK that keeps the fingers pointing down by construction: joints
  // 1-3 place the TCP while joint4 tracks (pi/2 - joint2 - joint3) and the wrist
  // roll stays fixed. More robust than the 6-DoF planner for carrying moves.
  function planWristDownCarry(x, y, z, seedAngles) {
    const scratch = new mujoco.MjData(model);
    const jacp = new mujoco.DoubleBuffer(3 * model.nv);
    const jacr = new mujoco.DoubleBuffer(3 * model.nv);
    try {
      const names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5'];
      const info = Object.fromEntries(names.map((name) => {
        const joint = joints.byName[name];
        return [name, { qposadr: joint.qposadr, dofadr: model.jnt_dofadr[joint.id], min: joint.min, max: joint.max }];
      }));
      const angles = { ...seedAngles };
      for (let iteration = 0; iteration < 90; iteration++) {
        angles.joint4 = Math.min(info.joint4.max, Math.max(info.joint4.min, Math.PI / 2 - angles.joint2 - angles.joint3));
        for (const name of names) {
          scratch.qpos[info[name].qposadr] = Math.min(info[name].max, Math.max(info[name].min, angles[name]));
        }
        mujoco.mj_kinematics(model, scratch);
        mujoco.mj_comPos(model, scratch);
        const error = [
          x - scratch.xpos[ik.bodyId * 3],
          y - scratch.xpos[ik.bodyId * 3 + 1],
          z - scratch.xpos[ik.bodyId * 3 + 2]
        ];
        if (Math.hypot(error[0], error[1], error[2]) < 0.002) break;
        mujoco.mj_jacBody(model, scratch, jacp, jacr, ik.bodyId);
        const jp = jacp.GetView();
        const col = (dofadr) => [jp[dofadr], jp[model.nv + dofadr], jp[2 * model.nv + dofadr]];
        const c1 = col(info.joint1.dofadr);
        const c2 = col(info.joint2.dofadr);
        const c3 = col(info.joint3.dofadr);
        const c4 = col(info.joint4.dofadr);
        // effective columns once joint4 = pi/2 - joint2 - joint3:
        const columns = [c1, [c2[0] - c4[0], c2[1] - c4[1], c2[2] - c4[2]], [c3[0] - c4[0], c3[1] - c4[1], c3[2] - c4[2]]];
        // Levenberg step: solve (J^T J + l I) dq = J^T e, where each `columns[c]`
        // is column c of the 3x3 position Jacobian.
        const A = columns.map((a) => columns.map((b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
        const rhs = columns.map((c) => c[0] * error[0] + c[1] * error[1] + c[2] * error[2]);
        const damping = 0.0015;
        const M = [
          [A[0][0] + damping, A[0][1], A[0][2], rhs[0]],
          [A[1][0], A[1][1] + damping, A[1][2], rhs[1]],
          [A[2][0], A[2][1], A[2][2] + damping, rhs[2]]
        ];
        for (let col = 0; col < 3; col++) {
          let pivot = col;
          for (let row = col + 1; row < 3; row++) if (Math.abs(M[row][col]) > Math.abs(M[pivot][col])) pivot = row;
          [M[col], M[pivot]] = [M[pivot], M[col]];
          if (Math.abs(M[col][col]) < 1e-12) break;
          const div = M[col][col];
          for (let j = col; j <= 3; j++) M[col][j] /= div;
          for (let row = 0; row < 3; row++) {
            if (row === col) continue;
            const factor = M[row][col];
            for (let j = col; j <= 3; j++) M[row][j] -= factor * M[col][j];
          }
        }
        const step = [M[0][3], M[1][3], M[2][3]];
        const maxStep = Math.max(...step.map(Math.abs));
        const gain = Math.min(1, 0.35 / Math.max(maxStep, 1e-6));
        angles.joint1 += gain * step[0];
        angles.joint2 += gain * step[1];
        angles.joint3 += gain * step[2];
      }
      angles.joint4 = Math.min(info.joint4.max, Math.max(info.joint4.min, Math.PI / 2 - angles.joint2 - angles.joint3));
      if (!torqueFeasible(angles)) return null;
      return { phase: 'grasp', reorient: { ...angles }, grasp: { ...angles } };
    } finally {
      scratch.delete();
      jacp.delete();
      jacr.delete();
    }
  }
  // Blend the arm onto a wrist-down move plan; returns true once the final pose
  // has been reached.
  function advanceWristMove(plan, dt, elapsed, rate = 1.2) {
    const phasePose = plan.phase === 'reorient' ? plan.reorient : plan.grasp;
    const blend = Math.min(1, dt * rate);
    ikAngles = Object.fromEntries(ARM_JOINTS.map(({ name }) => [
      name, ikAngles[name] + (phasePose[name] - ikAngles[name]) * blend
    ]));
    physics.setTargets(ikAngles);
    lastError = distance(ik.tcpPosition(), moveTarget);
    if (plan.phase === 'reorient' && (armPoseReached(plan.reorient, 0.07) || elapsed > 2.2)) {
      plan.phase = 'grasp';
    }
    return plan.phase === 'grasp' && armPoseReached(plan.grasp, 0.07);
  }
  const targets = visionTargets.map((target) => {
    const bodyId = mujoco.mj_name2id(model, bodyType, target.body);
    const jointAddress = model.body_jntadr[bodyId];
    return {
      ...target,
      bodyId,
      dofAddress: model.jnt_dofadr[jointAddress]
    };
  });
  if (targets.some((target) => target.bodyId < 0)) {
    throw new Error('抓取演示缺少颜色目标 body');
  }

  let selectedId = targets[0].id;
  let running = false;
  let stage = 'idle';
  let stageStartedAt = 0;
  let lastUpdateAt = 0;
  let ikAngles = {};
  let objectStart = null;
  let pickupObservation = null;
  let observationRequest = null;
  let moveTarget = null;
  let dropTarget = null;
  let mode = 'put-away';
  let stackQueue = [];
  let pendingStackId = null;
  let expectedSupportBodyId = tableBodyId;
  let carryOffset = null;
  let supportContactSince = null;
  let reaction = null;
  let reactionSequence = [];
  let reactionStep = -1;
  let reactionCenterPose = null;
  let pendingFailureReason = '';
  let pregraspPose = null;
  let pregraspAlignedPose = null;
  let alignmentJoint1 = null;
  let graspPlan = null;
  let placementPlan = null;
  let descentPlan = null;
  let hoverPlan = null;
  let transferPlan = null;
  let placePlan = null;
  let liftPlan = null;
  let returnMotion = null;
  let lastError = 0;
  let message = '';

  function selected() {
    return targets.find((target) => target.id === selectedId) || targets[0];
  }

  function bodyPosition(bodyId) {
    return {
      x: data.xpos[bodyId * 3],
      y: data.xpos[bodyId * 3 + 1],
      z: data.xpos[bodyId * 3 + 2]
    };
  }

  function workspacePoint(point) {
    return {
      ...point,
      x: point.x + (workspaceOffset.x || 0),
      y: point.y + (workspaceOffset.y || 0),
      z: point.z + (workspaceOffset.z || 0)
    };
  }

  function selectedLinearSpeed() {
    const start = selected().dofAddress;
    return Math.hypot(data.qvel[start], data.qvel[start + 1], data.qvel[start + 2]);
  }

  function snapshot() {
    return {
      running,
      stage,
      progress: STAGE_PROGRESS[stage] ?? 0,
      selectedId,
      error: lastError,
      message,
      mode,
      objectPosition: bodyPosition(selected().bodyId),
      objectStart,
      carryOffset: carryOffset ? { ...carryOffset } : null,
      reaction,
      reactionStep,
      reactionCenterPose: reactionCenterPose ? { ...reactionCenterPose } : null,
      alignmentJoint1
    };
  }

  function notify() {
    onChange?.(snapshot());
  }

  function enter(next, target = null) {
    stage = next;
    stageStartedAt = data.time;
    moveTarget = target;
    lastError = target ? distance(ik.tcpPosition(), target) : 0;
    notify();
  }

  function setSelected(next) {
    if (running || !targets.some((target) => target.id === next)) return false;
    selectedId = next;
    notify();
    return true;
  }

  function currentArmPose() {
    return Object.fromEntries(
      ARM_JOINTS.map((joint) => [joint.name, data.qpos[joints.byName[joint.name].qposadr]])
    );
  }

  function closestJointAngle(desired, current, joint) {
    const candidates = [-1, 0, 1]
      .map((turn) => desired + turn * Math.PI * 2)
      .filter((angle) => angle >= joint.min && angle <= joint.max);
    if (candidates.length) {
      return candidates.reduce((best, angle) =>
        Math.abs(angle - current) < Math.abs(best - current) ? angle : best
      );
    }
    return Math.min(joint.max, Math.max(joint.min, desired));
  }

  function targetJoint1For(point, current) {
    const relativeX = point.x - (workspaceOffset.x || 0);
    const relativeY = point.y - (workspaceOffset.y || 0);
    const desired = Math.atan2(relativeY, relativeX);
    return closestJointAngle(desired, current, joints.byName.joint1);
  }

  function armPoseReached(pose, tolerance = PREGRASP_JOINT_TOLERANCE) {
    return ARM_JOINTS.every((joint) => {
      const actual = data.qpos[joints.byName[joint.name].qposadr];
      return Math.abs((pose[joint.name] ?? actual) - actual) < tolerance;
    });
  }

  function begin(nextId, nextDropTarget, nextMode = 'put-away', observation = null) {
    selectedId = nextId;
    pendingStackId = null;
    mode = nextMode;
    pickupObservation = observation;
    objectStart = observation ? { ...observation.position } : bodyPosition(selected().bodyId);
    dropTarget = nextDropTarget;
    expectedSupportBodyId =
      nextMode === 'stack' && nextId === 'red'
        ? targets.find((target) => target.id === 'blue').bodyId
        : nextMode === 'stack' && nextId === 'yellow'
          ? targets.find((target) => target.id === 'red').bodyId
          : tableBodyId;
    carryOffset = null;
    graspPlan = null;
    placementPlan = null;
    descentPlan = null;
    hoverPlan = null;
    transferPlan = null;
    placePlan = null;
    liftPlan = null;
    returnMotion = null;
    supportContactSince = null;
    reaction = null;
    reactionSequence = [];
    reactionStep = -1;
    reactionCenterPose = null;
    pendingFailureReason = '';
    ikAngles = currentArmPose();
    pregraspPose = { ...ikAngles };
    alignmentJoint1 = targetJoint1For(objectStart, ikAngles.joint1);
    pregraspAlignedPose = { ...pregraspPose, joint1: alignmentJoint1 };
    message = '';
    lastUpdateAt = data.time;
    physics.setTarget('joint7', OPEN_WIDTH);
    physics.setTargets(pregraspPose);
    enter('preparing');
  }

  function start(next = selectedId, observation = null) {
    if (running || !targets.some(target => target.id === next)) return false;
    if (observation && (observation.source !== 'yolo-rgbd' ||
        !reobserveGrasp || ![observation.position?.x, observation.position?.y, observation.position?.z,
          observation.yaw, observation.timestamp, observation.capturedAtMs].every(Number.isFinite))) return false;
    setSelected(next);
    running = true;
    stackQueue = [];
    begin(next, workspacePoint(storageZones[next]), 'put-away', observation);
    return true;
  }

  function startStack() {
    if (running) return false;
    running = true;
    stackQueue = ['red', 'yellow'];
    begin('blue', workspacePoint(STACK_TARGETS.blue), 'stack');
    return true;
  }

  function cancel(reason = 'cancelled') {
    if (!running && stage === 'idle') return false;
    running = false;
    observationRequest?.abort();
    observationRequest = null;
    stage = 'idle';
    message = reason;
    lastError = 0;
    moveTarget = null;
    stackQueue = [];
    pendingStackId = null;
    mode = 'put-away';
    pickupObservation = null;
    carryOffset = null;
    graspPlan = null;
    placementPlan = null;
    descentPlan = null;
    hoverPlan = null;
    transferPlan = null;
    placePlan = null;
    liftPlan = null;
    returnMotion = null;
    supportContactSince = null;
    reaction = null;
    reactionSequence = [];
    reactionStep = -1;
    reactionCenterPose = null;
    pendingFailureReason = '';
    pregraspPose = null;
    pregraspAlignedPose = null;
    alignmentJoint1 = null;
    notify();
    return true;
  }

  function fail(reason) {
    if (mode === 'stack') {
      pendingFailureReason = reason;
      startReaction('shy');
      return;
    }
    running = false;
    observationRequest?.abort();
    observationRequest = null;
    message = reason;
    physics.setTarget('joint7', OPEN_WIDTH);
    enter('failed');
  }

  function moveStep(dt) {
    const result = ik.servoStep(moveTarget, Math.max(0.001, Math.min(0.035, dt)), ikAngles);
    if (!result) return false;
    ikAngles = result.angles;
    physics.setTargets(ikAngles);
    lastError = distance(ik.tcpPosition(), moveTarget);
    return lastError < 0.006;
  }

  function timedOut() {
    return data.time - stageStartedAt > MOVE_TIMEOUT;
  }

  function followGraspPath(path, elapsed) {
    ikAngles = path.anglesAt(elapsed);
    physics.setTargets(ikAngles);
    lastError = distance(ik.tcpPosition(), moveTarget);
  }

  function objectHasSupportContact() {
    const selectedBodyId = selected().bodyId;
    // Embind returns an owned vector copy; release it and each contact handle.
    const contacts = data.contact;
    try {
      const count = Math.min(data.ncon, contacts.size());
      for (let index = 0; index < count; index += 1) {
        const contact = contacts.get(index);
        if (!contact) continue;
        try {
          const body1 = model.geom_bodyid[contact.geom1];
          const body2 = model.geom_bodyid[contact.geom2];
          if ((body1 === selectedBodyId && body2 === expectedSupportBodyId) ||
            (body2 === selectedBodyId && body1 === expectedSupportBodyId)) return true;
        } finally { contact.delete(); }
      }
    } finally { contacts.delete(); }
    return false;
  }

  function objectHasGripContact(requireBoth = false) {
    const selectedBodyId = selected().bodyId;
    const touchingFingers = new Set();
    const contacts = data.contact;
    try {
      const count = Math.min(data.ncon, contacts.size());
      for (let index = 0; index < count; index += 1) {
        const contact = contacts.get(index);
        if (!contact) continue;
        try {
          const body1 = model.geom_bodyid[contact.geom1];
          const body2 = model.geom_bodyid[contact.geom2];
          const other = body1 === selectedBodyId ? body2 : body2 === selectedBodyId ? body1 : -1;
          if (fingerBodies.has(other)) {
            if (!requireBoth) return true;
            touchingFingers.add(other);
            if (touchingFingers.size === 2) return true;
          }
        } finally { contact.delete(); }
      }
    } finally { contacts.delete(); }
    return false;
  }

  function objectIsAtDropTarget() {
    const object = bodyPosition(selected().bodyId);
    const horizontalError = Math.hypot(object.x - dropTarget.x, object.y - dropTarget.y);
    const verticalError = object.z - dropTarget.z;
    return horizontalError < DROP_XY_TOLERANCE && verticalError > -0.018 && verticalError < 0.030;
  }

  function rememberCarryOffset() {
    const object = bodyPosition(selected().bodyId);
    const tcp = ik.tcpPosition();
    carryOffset = {
      x: object.x - tcp.x,
      y: object.y - tcp.y,
      z: object.z - tcp.z
    };
  }

  function gripAlignedDropTarget(z) {
    const object = bodyPosition(selected().bodyId);
    const tcp = ik.tcpPosition();
    return {
      x: tcp.x + dropTarget.x - object.x,
      y: tcp.y + dropTarget.y - object.y,
      z
    };
  }

  function trackObjectOverDropTarget() {
    const object = bodyPosition(selected().bodyId);
    const tcp = ik.tcpPosition();
    moveTarget.x = tcp.x + dropTarget.x - object.x;
    moveTarget.y = tcp.y + dropTarget.y - object.y;
  }

  function verticalRetreatTarget() {
    const tcp = ik.tcpPosition();
    return {
      x: tcp.x,
      y: tcp.y,
      z: dropTarget.z + (mode === 'stack' ? STACK_RETREAT_CLEARANCE : 0.11)
    };
  }

  function reactionPose(overrides = {}, relative = false) {
    const base = reactionCenterPose || homePose(joints);
    const pose = {
      ...base,
      joint7: OPEN_WIDTH,
      joint_left: OPEN_WIDTH,
      joint_right: OPEN_WIDTH
    };
    Object.entries(overrides).forEach(([name, value]) => {
      if (!relative) {
        pose[name] = value;
        return;
      }
      const joint = joints.byName[name];
      pose[name] = Math.min(joint.max, Math.max(joint.min, base[name] + value));
    });
    return pose;
  }

  function reactionStepPose(step) {
    const pose = reactionPose(step.offset, true);
    if (Number.isFinite(step.grip)) {
      pose.joint7 = step.grip;
      pose.joint_left = step.grip;
      pose.joint_right = step.grip;
    }
    return pose;
  }

  function cameraFacingPose() {
    const pose = { ...CAMERA_FACING_POSE };
    const observer = getObserverPosition?.();
    if (!Number.isFinite(observer?.x) || !Number.isFinite(observer?.y)) return pose;
    const azimuth = Math.atan2(
      observer.y - (workspaceOffset.y || 0),
      observer.x - (workspaceOffset.x || 0)
    );
    const joint = joints.byName.joint1;
    pose.joint1 = Math.min(joint.max, Math.max(joint.min, azimuth));
    return pose;
  }

  function reactionPoseReached(pose) {
    const armReached = armPoseReached(pose, REACTION_JOINT_TOLERANCE);
    const gripReached =
      !Number.isFinite(pose.joint7) ||
      Math.abs(data.qpos[joints.byName.joint7.qposadr] - pose.joint7) < REACTION_GRIP_TOLERANCE;
    return armReached && gripReached;
  }

  function startReaction(nextReaction) {
    reaction = nextReaction;
    reactionSequence = nextReaction === 'happy' ? HAPPY_REACTION : SHY_REACTION;
    reactionStep = -1;
    reactionCenterPose = cameraFacingPose();
    physics.setTargets(reactionPose());
    enter(nextReaction === 'happy' ? 'celebrate-centering' : 'shy-centering');
  }

  function startReactionStep(index) {
    reactionStep = index;
    const step = reactionSequence[index];
    physics.setTargets(reactionStepPose(step));
    enter(reaction === 'happy' ? 'celebrate' : 'shy');
  }

  function finishReaction() {
    running = false;
    if (reaction === 'happy') {
      message = 'stack-complete';
      enter('complete');
    } else {
      message = pendingFailureReason || 'stack-failed';
      enter('failed');
    }
  }

  function updateReaction(now, elapsed) {
    if (reactionStep < 0) {
      if (reactionPoseReached(reactionPose()) || elapsed > REACTION_CENTER_TIMEOUT) {
        startReactionStep(0);
      }
      return;
    }
    const step = reactionSequence[reactionStep];
    const targetPose = reactionStepPose(step);
    if ((elapsed >= step.hold && reactionPoseReached(targetPose)) || elapsed > step.timeout) {
      const next = reactionStep + 1;
      if (next < reactionSequence.length) startReactionStep(next);
      else finishReaction();
    }
  }

  function finishPlacement() {
    if (mode === 'stack' && stackQueue.length > 0) {
      pendingStackId = stackQueue.shift();
      physics.setTargets({
        ...STACK_READY_POSE,
        joint7: OPEN_WIDTH,
        joint_left: OPEN_WIDTH,
        joint_right: OPEN_WIDTH
      });
      enter('centering');
    } else {
      if (mode === 'stack') startReaction('happy');
      else {
        const from = currentArmPose();
        const travel = Math.max(...ARM_JOINTS.map(({ name }) => Math.abs(GRASP_REST_POSE[name] - from[name])));
        returnMotion = { from, duration: Math.max(1.2, 1.875 * travel / REST_JOINT_SPEED) };
        enter('returning');
      }
    }
  }

  function beginReobservation() {
    const request = new AbortController();
    observationRequest = request;
    const requestedAt = data.time;
    const previous = pickupObservation;
    // Hold the arm at the reached high pose while inference is pending.
    physics.setTargets(currentArmPose());
    enter('reobserving');
    const timeout = setTimeout(() => {
      if (observationRequest === request && running) fail('vision-unreliable');
    }, 12000);
    Promise.resolve().then(() => reobserveGrasp(selectedId, request.signal, previous.position)).then((observed) => {
      if (observationRequest !== request || !running) return;
      const reason = request.signal.aborted ? 'vision-unreliable' :
        validateGraspReobservation(previous, observed, selected().graspYawPeriod, requestedAt, performance.now(), data.time);
      if (reason) { fail(reason); return; }
      observationRequest = null;
      pickupObservation = observed;
      objectStart = { ...observed.position };
      ikAngles = currentArmPose();
      enter('correcting-approach', { x: objectStart.x, y: objectStart.y, z: objectStart.z + 0.10 });
    }).catch(() => {
      if (observationRequest === request && running) fail('vision-unreliable');
    }).finally(() => clearTimeout(timeout));
  }

  function beginDescent() {
    const baseTarget = {
      x: objectStart.x,
      y: objectStart.y,
      z: Math.max(objectStart.z + GRASP_HEIGHT_ABOVE_CENTRE, GRASP_TIP_CLEARANCE)
    };
    const target = { ...baseTarget };
    // Reorient the wrist to point down above the object, then drop vertically.
    // The full 6-DoF planner (planGraspDescent) slerps the wrist through the
    // object on the way down, so the descent uses the two-phase planner: a
    // wrist-down solve 10 cm above the target, then a straight drop.
    descentPlan = planWristDownMove(target.x, target.y, target.z, currentArmPose());
    if (!descentPlan) { fail('grasp-pose-unreachable'); return; }
    enter('descend', target);
  }

  function update() {
    if (!running) return snapshot();
    const now = data.time;
    const dt = Math.max(0.001, now - lastUpdateAt);
    lastUpdateAt = now;
    const elapsed = now - stageStartedAt;

    if (stage === 'preparing') {
      if (armPoseReached(pregraspPose) || elapsed > PREGRASP_PREPARE_TIMEOUT) {
        enter('aligning');
      }
    } else if (stage === 'aligning') {
      // Blend the shoulder pan toward the object's bearing instead of stepping
      // it: a step starts a pendulum swing that never settles before the grasp.
      const blend = Math.min(1, dt * 1.2);
      const current = currentArmPose();
      const targetJoint1 = pregraspAlignedPose.joint1;
      physics.setTargets({
        ...current,
        joint1: current.joint1 + (targetJoint1 - current.joint1) * blend
      });
      if (armPoseReached(pregraspAlignedPose) || elapsed > PREGRASP_ALIGN_TIMEOUT) {
        ikAngles = currentArmPose();
        enter('opening');
      }
    } else if (stage === 'centering') {
      if (reactionPoseReached(STACK_READY_POSE) || elapsed > STACK_CENTER_TIMEOUT) {
        begin(pendingStackId, workspacePoint(STACK_TARGETS[pendingStackId]), 'stack');
      }
    } else if (stage === 'opening') {
      const width = data.qpos[joints.byName.joint7.qposadr];
      if ((width > OPEN_WIDTH - 0.05 && elapsed > 0.18) || elapsed > 1.1) {
        if (pickupObservation) {
          // Stop just above the object so the overhead camera can see its top.
          const relativeX = objectStart.x - (workspaceOffset.x || 0);
          const relativeY = objectStart.y - (workspaceOffset.y || 0);
          const radius = Math.hypot(relativeX, relativeY);
          const offset = radius > 0 ? Math.min(0.10, radius * 0.35) / radius : 0;
          enter('approach', { x: objectStart.x - offset * relativeX,
            y: objectStart.y - offset * relativeY, z: objectStart.z + 0.06 });
        } else {
          // Hover above the object first, then drop: a direct blend from the
          // home pose sweeps the gripper through the object. The hover keeps the
          // fingertips clear of the object's top (the fingertip sits ~5 cm below
          // the TCP).
          hoverPlan = planWristDownMove(objectStart.x, objectStart.y, objectStart.z + 0.09, currentArmPose());
          if (!hoverPlan) { fail('grasp-pose-unreachable'); return; }
          enter('approach', { x: objectStart.x, y: objectStart.y, z: objectStart.z + 0.09 });
        }
      }
    } else if (stage === 'approach') {
      if (pickupObservation) {
        if (moveStep(dt)) beginReobservation();
        else if (timedOut()) fail('approach-timeout');
      } else if (hoverPlan) {
        // Blend toward the hover and let the damped arm settle before dropping.
        const moved = advanceWristMove(hoverPlan, dt, elapsed, 0.8);
        const armStill = ARM_JOINTS.every(({ name }) => {
          const dof = model.jnt_dofadr[joints.byName[name].id];
          return Math.abs(data.qvel[dof]) < 0.5;
        });
        if (moved || (elapsed > 2.0 && lastError < 0.05 && armStill)) beginDescent();
        else if (timedOut()) fail('approach-timeout');
      } else {
        if (moveStep(dt)) beginDescent();
        else if (timedOut()) fail('approach-timeout');
      }
    } else if (stage === 'correcting-approach') {
      if (performance.now() - pickupObservation.capturedAtMs > MAX_GRASP_FRAME_AGE_MS) fail('vision-unreliable');
      else if (moveStep(dt)) beginDescent();
      else if (timedOut()) fail('approach-timeout');
    } else if (stage === 'descend') {
      let gripReady;
      if (graspPlan) {
        followGraspPath(graspPlan.descent, elapsed);
        gripReady = elapsed >= graspPlan.descent.duration && lastError < 0.006 &&
          graspOrientation(data, ik.bodyId).angleTo(graspPlan.orientation) < GRASP_ROTATION_TOLERANCE;
      } else if (descentPlan) {
        // Drop onto the grasp pose. The blend is slow enough for the servos to
        // follow without a limit cycle, and the descent is accepted only once
        // the arm is close AND nearly still, so the jaw closes on a settled arm
        // rather than a swinging one.
        const reached = advanceWristMove(descentPlan, dt, elapsed, 1.0);
        const armStill = ARM_JOINTS.every(({ name }) => {
          const dof = model.jnt_dofadr[joints.byName[name].id];
          return Math.abs(data.qvel[dof]) < 0.5;
        });
        gripReady = reached || (elapsed > 1.5 && lastError < 0.05 && armStill);
      } else {
        const hasNearContact = elapsed > 0.15 &&
          distance(ik.tcpPosition(), moveTarget) < 0.018 && objectHasGripContact();
        gripReady = moveStep(dt) || hasNearContact;
      }
      if (gripReady) {
        physics.setTarget('joint7', CLOSE_WIDTH);
        enter('closing');
      } else if (elapsed > (graspPlan?.descent.duration || 0) + MOVE_TIMEOUT) fail('descend-timeout');
    } else if (stage === 'closing') {
      // The jaw closes until it can't (the object blocks it), so detect the grip
      // from both fingers touching rather than a specific jaw angle.
      const width = data.qpos[joints.byName.joint7.qposadr];
      const pinching = objectHasGripContact(true) && width < CLOSE_WIDTH + 0.25;
      if ((elapsed > 0.4 && pinching) || elapsed > 1.5) {
        if (graspPlan && !objectHasGripContact(true)) fail('grasp-missed');
        else {
          // The 6-DoF path lifts via graspPlan.ascent; the position-only path
          // (no graspPlan) lifts via the wrist-down carry IK.
          liftPlan = graspPlan ? null : planWristDownCarry(objectStart.x, objectStart.y, objectStart.z + LIFT_CARRY_HEIGHT, currentArmPose());
          enter('lift', { x: objectStart.x, y: objectStart.y, z: objectStart.z + LIFT_CARRY_HEIGHT });
        }
      }
    } else if (stage === 'lift') {
      if (graspPlan && elapsed < graspPlan.ascent.duration) {
        followGraspPath(graspPlan.ascent, elapsed);
        notify();
        return snapshot();
      }
      const lifted = liftPlan ? advanceWristMove(liftPlan, dt, elapsed) : moveStep(dt);
      if (lifted) {
        const object = bodyPosition(selected().bodyId);
        if (object.z < objectStart.z + 0.035) fail('grasp-missed');
        else {
          rememberCarryOffset();
          const transferTarget = gripAlignedDropTarget(objectStart.z + LIFT_CARRY_HEIGHT);
          transferPlan = graspPlan ? null : planWristDownCarry(transferTarget.x, transferTarget.y, transferTarget.z, currentArmPose());
          enter('transfer', transferTarget);
        }
      } else if (timedOut()) fail('lift-timeout');
    } else if (stage === 'transfer') {
      if (transferPlan) {
        // A slow, smooth carry keeps the pinched object from working loose on
        // the long move between the pick and drop locations.
        if (advanceWristMove(transferPlan, dt, elapsed, 0.55)) {
          if (graspPlan) {
            placementPlan = planGraspPlacement({
              mujoco, model, data, joints, ik, startAngles: currentArmPose(),
              object: { bodyId: selected().bodyId, position: bodyPosition(selected().bodyId) },
              drop: { ...dropTarget, z: dropTarget.z - PLACE_PRESS_DEPTH },
              dropOrientation: graspPlan.dropOrientation, dropSeed: graspPlan.dropSeed
            });
            if (!placementPlan) {
              fail('place-pose-unreachable');
              return snapshot();
            }
            enter('place', placementPlan.target);
          } else {
            const object = bodyPosition(selected().bodyId);
            const tcp = ik.tcpPosition();
            const currentOffsetZ = object.z - tcp.z;
            const placeTarget = gripAlignedDropTarget(dropTarget.z - currentOffsetZ - PLACE_PRESS_DEPTH);
            placePlan = planWristDownCarry(placeTarget.x, placeTarget.y, placeTarget.z, currentArmPose());
            enter('place', placeTarget);
          }
        }
      } else if (moveStep(dt)) {
        if (graspPlan) {
          placementPlan = planGraspPlacement({
            mujoco, model, data, joints, ik, startAngles: currentArmPose(),
            object: { bodyId: selected().bodyId, position: bodyPosition(selected().bodyId) },
            drop: { ...dropTarget, z: dropTarget.z - PLACE_PRESS_DEPTH },
            dropOrientation: graspPlan.dropOrientation, dropSeed: graspPlan.dropSeed
          });
          if (!placementPlan) {
            fail('place-pose-unreachable');
            return snapshot();
          }
          enter('place', placementPlan.target);
        } else {
          const object = bodyPosition(selected().bodyId);
          const tcp = ik.tcpPosition();
          enter('place', gripAlignedDropTarget(dropTarget.z - (object.z - tcp.z) - PLACE_PRESS_DEPTH));
        }
      }
      else if (timedOut()) fail('transfer-timeout');
    } else if (stage === 'place') {
      if (placementPlan) followGraspPath(placementPlan.descent, elapsed);
      else if (placePlan) {
        // Land at the planned pose, then hand off to object tracking with a
        // little extra downward press so the final few millimetres settle the
        // object onto its support (the pinch grip shifts slightly in transit).
        if (advanceWristMove(placePlan, dt, elapsed)) {
          placePlan = null;
          moveTarget.z -= 0.012;
        }
      } else {
        trackObjectOverDropTarget();
        moveStep(dt);
      }
      const supported =
        (!placementPlan || elapsed >= placementPlan.descent.duration) &&
        objectIsAtDropTarget() &&
        objectHasSupportContact() &&
        selectedLinearSpeed() < MAX_PLACEMENT_SPEED;
      if (supported && supportContactSince === null) supportContactSince = now;
      else if (!supported) supportContactSince = null;
      if (supportContactSince !== null && now - supportContactSince >= SUPPORT_SETTLE_TIME) {
        physics.setTarget('joint7', OPEN_WIDTH);
        enter('release');
      } else if (elapsed > (placementPlan?.descent.duration || 0) + MOVE_TIMEOUT) fail('place-timeout');
    } else if (stage === 'release') {
      const width = data.qpos[joints.byName.joint7.qposadr];
      const gripperIsClear = width > OPEN_WIDTH - 0.06;
      if ((elapsed > 0.35 && gripperIsClear) || elapsed > 1.1) {
        enter('retreat', verticalRetreatTarget());
      }
    } else if (stage === 'retreat') {
      if (placementPlan && elapsed < placementPlan.ascent.duration) {
        followGraspPath(placementPlan.ascent, elapsed);
        notify();
        return snapshot();
      }
      if (moveStep(dt)) {
        if (mode === 'stack') {
          enter('depart', {
            x: dropTarget.x + STACK_DEPART_OFFSET.x,
            y: dropTarget.y + STACK_DEPART_OFFSET.y,
            z: moveTarget.z
          });
        } else enter('settling');
      } else if (timedOut()) fail('retreat-timeout');
    } else if (stage === 'depart') {
      if (moveStep(dt)) enter('settling');
      else if (timedOut()) fail('depart-timeout');
    } else if (stage === 'settling') {
      if (
        (elapsed >= TOWER_SETTLE_TIME && selectedLinearSpeed() < MAX_PLACEMENT_SPEED * 0.5) ||
        elapsed > 1.2
      ) finishPlacement();
    } else if (stage === 'returning') {
      const fraction = motionBlend(Math.min(1, elapsed / returnMotion.duration));
      physics.setTargets(Object.fromEntries(ARM_JOINTS.map(({ name }) => [name,
        returnMotion.from[name] + (GRASP_REST_POSE[name] - returnMotion.from[name]) * fraction
      ])));
      if (elapsed >= returnMotion.duration && armPoseReached(GRASP_REST_POSE)) {
        running = false;
        message = 'complete';
        enter('complete');
      } else if (elapsed > returnMotion.duration + MOVE_TIMEOUT) fail('return-timeout');
    } else if (
      stage === 'celebrate-centering' ||
      stage === 'celebrate' ||
      stage === 'shy-centering' ||
      stage === 'shy'
    ) {
      updateReaction(now, elapsed);
    }
    notify();
    return snapshot();
  }

  function reset() {
    running = false;
    observationRequest?.abort();
    observationRequest = null;
    stage = 'idle';
    stageStartedAt = data.time;
    lastUpdateAt = data.time;
    objectStart = null;
    pickupObservation = null;
    moveTarget = null;
    dropTarget = null;
    pendingStackId = null;
    expectedSupportBodyId = tableBodyId;
    carryOffset = null;
    graspPlan = null;
    placementPlan = null;
    returnMotion = null;
    supportContactSince = null;
    reaction = null;
    reactionSequence = [];
    reactionStep = -1;
    reactionCenterPose = null;
    pendingFailureReason = '';
    pregraspPose = null;
    pregraspAlignedPose = null;
    alignmentJoint1 = null;
    lastError = 0;
    message = '';
    notify();
  }

  return {
    targets: targets.map(({ bodyId, ...target }) => ({ ...target })),
    setSelected,
    start,
    startStack,
    cancel,
    update,
    reset,
    state: snapshot,
    isRunning() {
      return running;
    }
  };
}
