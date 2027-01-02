import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '@mujoco/mujoco';

// Compile the AM-ARM200 scene headlessly and print its joints + actuators.
// Exits 0 when the model compiles, 1 otherwise. Used as the CI gate.

const here = path.dirname(fileURLToPath(import.meta.url));
const modelsDir = path.resolve(here, '../../rebotarm_mujoco_rs/models');

const mujoco = await loadMujoco();
const vfs = new mujoco.MjVFS();
const scene = readFileSync(path.join(modelsDir, 'am200_grasp_scene.xml'), 'utf8');
const arm = readFileSync(path.join(modelsDir, 'am_arm200.xml'), 'utf8');
vfs.addBuffer('am200_grasp_scene.xml', new TextEncoder().encode(scene));
vfs.addBuffer('am_arm200.xml', new TextEncoder().encode(arm));
for (const m of new Set([...arm.matchAll(/\sfile="([^"]+\.stl)"/gi)].map((x) => x[1]))) {
  vfs.addBuffer(`meshes/${m}`, readFileSync(path.join(modelsDir, `meshes/${m}`)));
}

let model;
try {
  model = mujoco.MjModel.from_xml_string(scene, vfs);
} catch (error) {
  console.error(`FAIL: am200_grasp_scene.xml did not compile — ${error.message ?? error}`);
  process.exit(1);
}
const data = new mujoco.MjData(model);
mujoco.mj_forward(model, data);

console.log(`PASS: am200_grasp_scene.xml compiled (bodies=${model.nbody} joints=${model.njnt} actuators=${model.nu} nq=${model.nq})`);
const jointType = mujoco.mjtObj.mjOBJ_JOINT.value;
const actType = mujoco.mjtObj.mjOBJ_ACTUATOR.value;
for (let j = 0; j < model.njnt; j += 1) {
  const name = mujoco.mj_id2name(model, jointType, j);
  console.log(`  joint ${name} range=[${model.jnt_range[j * 2].toFixed(2)}, ${model.jnt_range[j * 2 + 1].toFixed(2)}]`);
}
for (let a = 0; a < model.nu; a += 1) {
  const name = mujoco.mj_id2name(model, actType, a);
  console.log(`  actuator ${name} ctrlrange=[${model.actuator_ctrlrange[a * 2].toFixed(2)}, ${model.actuator_ctrlrange[a * 2 + 1].toFixed(2)}]`);
}
process.exit(0);
