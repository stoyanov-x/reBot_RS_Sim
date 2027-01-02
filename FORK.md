# FORK.md — AM-ARM200 port of the reBot RS web sim

This fork of `Yang-Ci/reBot_RS_Sim` retargets the browser MuJoCo simulator
(`web_mujoco/`) from the reBot B601-RS (6 arm joints + slide gripper) to the
**AM-ARM200** (6 arm joints + jaw hinge).

The AM-ARM200 is not the SO-ARM100: it is 6+1 DoF, ~1 kg, ~52 cm reach,
3× STS3095 (joints 1-3) + 4× STS3215 (joints 4-6 + jaw), Apache-2.0. The
SO-ARM100/SO-ARM101 menagerie models are a different, 5+1-DoF arm.

## Model

- `rebotarm_mujoco_rs/models/am_arm200.xml` — the arm, converted from the
  `liyiteng/AM-ARM` `am-arm200pro` URDF. Link positions, orientations and
  joint axes follow the URDF (cross-checked against `urdf2mjcf`).
- `rebotarm_mujoco_rs/models/am200_grasp_scene.xml` — table, three objects and
  three storage zones in front of the arm.
- Meshes are `meshes/left_*.STL`, copied from the URDF package.

### Deviations from the raw URDF

| deviation | why |
| --- | --- |
| `base_link` rotated +90° about Z (`quat 0.707107 0 0 0.707107`) | the URDF faces the arm along -Y; this fork's scenes have it reach +X |
| `gripper_right` keeps the URDF rpy orientation (`quat 0 0 0.707107 -0.707107`) | the URDF rpy is correct; the earlier 180°-about-Y quat left the fingers unable to oppose |
| `joint7` axis is `1 0 0` instead of the URDF's `0 0 1` | the URDF's `left_gripper` axis is the **servo** axis, parallel to the finger (the real arm drives the jaw through a 4-bar linkage the URDF does not model); driving it directly spins the finger. `1 0 0` is the finger hinge, so the two prongs pinch |

The gripper closes at roughly `joint7 = -0.8` and opens at positive angles;
`joint7 = 0` is ~43 mm between the prong tips.

### Actuators

`joint1..joint6_motor` are the arm servos, `joint7_motor` the jaw. Torque
ranges match the hardware: STS3095 (±9 N·m) on joints 1-3, STS3215 (±3.5 N·m)
on joints 4-6 and the jaw. The PD gains and limits live in
`rebotarm_mujoco_rs/rebotarm_mujoco_rs/control_config.json`.

## Code changes in `web_mujoco/src`

| area | change |
| --- | --- |
| model | `model-variants.js` and `load-model.js` point at `am200_grasp_scene.xml` |
| kinematics | `kinematics.js` declares six arm joints + `joint7` |
| control | `pd-control.js` drives the six arm motors + jaw from `control_config.json` |
| grasp | `grasp-demo.js` plans a torque-feasible wrist-down pose above the object, hovers, then drops (`planWristDownMove` + a settle check); `OPEN_WIDTH`/`CLOSE_WIDTH` are jaw angles for the hinge |
| descent | the fingers run along the gripper's -Y, so `grasp-descent.js` points them down with `DOWN` about the world X axis |
| scene | the arm is mounted above the work surface (`base_link pos="0 0 0.25"`), the table/objects sit in its torque-feasible reach, and the jaw–wrist and wrist–forearm self-collisions are excluded |

The other six scenes and their modules were dropped from `model-variants.js`;
they are unreachable from the UI.

## Open items

- **The grasp still does not complete headlessly.** The geometry, gripper and
  scene are correct, but the arm is a pendulum under these servo torques: at
  the extended reach the wrist flex a vertical grasp needs is past the arm's
  mechanical stop (the wrist-yaw housing folds into the forearm, which the
  scene now excludes), and the position controller reaches a limit cycle that
  stops it settling inside the grasp tolerance. The demo gets to the
  approach/hover stage; the reliable fix is a grasp pose the wrist can hold
  (finger-forward grip) or a stiffer wrist, not more gain tuning.
- The jaw has no explicit pad geoms; contact comes from the jaw collision
  meshes. Adding `fixed_jaw_pad_*` / `moving_jaw_pad_*` boxes would make the
  pinch contact more robust.
- `scripts/smoke-load.mjs` still compiles the RS scene, not the AM-ARM200 one.

## Run

```sh
cd web_mujoco
npm install
npm run dev      # http://127.0.0.1:5173/
```

Headless checks (Node, no browser):

```sh
node scripts/compile-check.mjs        # compiles the scene, exits 0/1
node scripts/grasp-headless.mjs red   # runs one-click grasp, exits 0 on complete
```

CI (`.github/workflows/sim.yml`) gates on the compile check and reports the
three grasp runs.

