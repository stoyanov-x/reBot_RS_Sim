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
| TCP | added a massless `gripper_end` body at the jaw (local `0 -0.0866 0.014`) so `tcp-ik`/`grasp-demo` find the end effector |
| camera | added `wrist_rgb` on `gripper_left` looking down at the jaws; `overhead_rgb` moved to `(0.23, 0, 0.62)` for the smaller cell |
| mount | `base_link` carries `quat="0.70710678 0 0 0.70710678"` so the arm faces +X like the original scene |
| scene | table top at z=0 (the arm base plane), 0.30×0.54 m; three objects (red 45 mm cube, blue block, yellow cylinder) with yaw set to face the radial approach; storage zones at x=0.30 |
| kinematics | `ARM_JOINTS` is five joints, `GRIPPER_JOINTS` is the jaw only (no `joint_left`/`joint_right`) |
| control config | limits, kp/kd/tauLimit for 5 joints + jaw profile |
| grasp demo | storage/stack targets, rest/ready poses and the yaw sign re-tuned (`atan2(y,x)`, not `-atan2`); `OPEN_WIDTH` is now a jaw angle; the 6-DoF pose planner is bypassed (`graspYawPeriod` removed) because the SO arm has no 6th joint |
| branding | title, h1, i18n strings (en/zh/ja): "SO-ARM100-Sim"; the RS variant picker reduced to one scene |

## Removed

The other six scenes and their assets were dropped from `model-variants.js`
(dual arm, rail-tea, AGV, campus, pingpong, stacking). The modules still exist
in `src/` but are no longer reachable from the UI.

## Known open item

The **one-click grasp demo** still fails at the descent: with the jaws open
(0.5 rad ≈ 52 mm gap) the fixed finger lands on the top face of the 45 mm cube
(TCP stalls at z≈0.064 with contact). The manual sim (sliders, TCP drag, both
camera feeds, object editing) works. Next step: align the jaw to a cube face
after the approach (the SO arm can do it with joint1 + wrist roll, since the
5-DoF arm has yaw redundancy) or widen the opening past the cube diagonal.

## Run

```sh
cd web_mujoco
npm install
npm run dev      # http://127.0.0.1:5173/
```
