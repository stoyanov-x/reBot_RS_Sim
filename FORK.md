# FORK.md — SO-ARM100 port of the reBot RS web sim

This fork of `Yang-Ci/reBot_RS_Sim` retargets the browser MuJoCo simulator
(`web_mujoco/`) from the reBot B601-RS (6 arm joints + slide gripper) to the
**SO-ARM100** (5 arm joints + jaw hinge).

## What changed

| area | change |
| --- | --- |
| model | added `rebotarm_mujoco_rs/models/so_arm100.xml` (from `mujoco_menagerie/trs_so_arm100`, Apache-2.0) and `so100_grasp_scene.xml`; SO STLs copied into `models/meshes/` |
| naming | menagerie bodies/joints renamed into the app's vocabulary: `Base→base_link`, `Rotation_Pitch→link1`, `Upper_Arm→link2`, `Lower_Arm→link3`, `Wrist_Pitch_Roll→link4`, `Fixed_Jaw→gripper_left`, `Moving_Jaw→gripper_right`; joints `Rotation…Wrist_Roll → joint1…joint5`, `Jaw → joint7` |
| actuators | menagerie `<position>` servos replaced by `<motor name="jointN_motor">` (ctrlrange 3.5 N·m, jaw 1.5) so the app's PD loop drives it unchanged |
| TCP | added a massless `gripper_end` body at the jaw (local `0 -0.0866 0`) so `tcp-ik`/`grasp-demo` find the end effector; the z offset is centred in the jaw span |
| camera | added `wrist_rgb` on `gripper_left` looking down at the jaws; `overhead_rgb` moved to `(0.23, 0, 0.62)` for the smaller cell |
| mount | `base_link` carries `quat="0.70710678 0 0 0.70710678"` so the arm faces +X like the original scene |
| scene | table top at z=0 (the arm base plane), 0.30×0.54 m; three objects sized for the pincher (20×20×32 box, 22×14×32 block, 16×32 cylinder); storage zones at x=0.30 |
| kinematics | `ARM_JOINTS` is five joints, `GRIPPER_JOINTS` is the jaw only (no `joint_left`/`joint_right`); jaw min is −0.174 so the hinge can pinch past its 18 mm "closed" gap |
| control config | limits, kp/kd/tauLimit for 5 joints + jaw profile |
| grasp demo | `OPEN_WIDTH`/`CLOSE_WIDTH` are jaw angles; the descent uses a two-phase wrist-down pose solve (reorient above the object, then drop); lift/transfer/place use a 3-joint carry IK that keeps the fingers pointing down; the grasp target is shifted so the fixed finger clears the object and the moving finger presses it shut |

## Removed

The other six scenes and their assets were dropped from `model-variants.js`
(dual arm, rail-tea, AGV, campus, pingpong, stacking). The modules still exist
in `src/` but are no longer reachable from the UI.

## Known open item

**Put away** (one-click grasp) completes for all three objects. **Stack** works
but is intermittent: the SO-ARM100 jaw is an asymmetric hinge (the fixed finger
sits 9 mm off the TCP) with an 18 mm minimum opening, so the pinch on a 20 mm
box is marginal over the long carry from the red object to the stack target.
The manual sim (sliders, TCP drag, both camera feeds, object editing) works.

## Run

```sh
cd web_mujoco
npm install
npm run dev      # http://127.0.0.1:5173/
```
