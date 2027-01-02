import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '@mujoco/mujoco';
import { bindJoints, homePose } from '../src/kinematics.js';
import { createPhysicsController } from '../src/pd-control.js';
import { createTcpIk } from '../src/tcp-ik.js';
import { createGraspDemo, STORAGE_ZONES } from '../src/grasp-demo.js';

// Headless one-click grasp test for the AM-ARM200 scene. Compiles the model,
// runs the put-away demo for a target and prints the outcome. Exits 0 on
// complete, 1 on any failure or timeout.
//
// Usage: node scripts/grasp-headless.mjs [red|blue|yellow] [--verbose]

const here = path.dirname(fileURLToPath(import.meta.url));
const modelsDir = path.resolve(here, '../../rebotarm_mujoco_rs/models');
const target = process.argv[2] || 'red';
const verbose = process.argv.includes('--verbose');
const STEPS_PER_FRAME = 12;
const MAX_FRAMES = 4000;

const mujoco = await loadMujoco();

const vfs = new mujoco.MjVFS();
const scene = readFileSync(path.join(modelsDir, 'am200_grasp_scene.xml'), 'utf8');
const arm = readFileSync(path.join(modelsDir, 'am_arm200.xml'), 'utf8');
vfs.addBuffer('am200_grasp_scene.xml', new TextEncoder().encode(scene));
vfs.addBuffer('am_arm200.xml', new TextEncoder().encode(arm));
for (const m of new Set([...arm.matchAll(/\sfile="([^"]+\.stl)"/gi)].map((x) => x[1]))) {
  vfs.addBuffer(`meshes/${m}`, readFileSync(path.join(modelsDir, `meshes/${m}`)));
}
const model = mujoco.MjModel.from_xml_string(scene, vfs);
const data = new mujoco.MjData(model);
mujoco.mj_forward(model, data);

const joints = bindJoints(mujoco, model);
const physics = createPhysicsController(mujoco, model, data, joints);
const ik = createTcpIk(mujoco, model, data, joints);

// Start from the home pose like the browser does, then settle.
const home = homePose(joints);
for (const j of joints.all) data.qpos[j.qposadr] = home[j.name];
mujoco.mj_forward(model, data);
physics.setTargets(home);
physics.step(300); // settle on the home pose
mujoco.mj_forward(model, data);

const bodyType = mujoco.mjtObj.mjOBJ_BODY.value;
const bodyId = mujoco.mj_name2id(model, bodyType, { red: 'red_cube', blue: 'blue_block', yellow: 'yellow_cylinder' }[target]);
if (bodyId < 0) throw new Error(`unknown target ${target}`);

let lastStage = null;
const demo = createGraspDemo({
  mujoco, model, data, joints, physics, ik,
  onChange: (state) => {
    if (state.stage !== lastStage) {
      lastStage = state.stage;
      if (verbose) console.log(`[${data.time.toFixed(2)}] ${state.stage} ${state.message || ''}`);
    }
  }
});

demo.start(target);
for (let frame = 0; frame < MAX_FRAMES && demo.isRunning(); frame += 1) {
  demo.update();
  physics.step(STEPS_PER_FRAME);
}

const s = demo.state();
const object = Array.from(data.xpos.subarray(bodyId * 3, bodyId * 3 + 3));
const passed = s.stage === 'complete';
console.log(`${passed ? 'PASS' : 'FAIL'} ${target}: stage=${s.stage}${s.message ? ` (${s.message})` : ''} object=${object.map((v) => v.toFixed(3)).join(',')} zone=${JSON.stringify(STORAGE_ZONES[target])}`);
process.exitCode = passed ? 0 : 1;
