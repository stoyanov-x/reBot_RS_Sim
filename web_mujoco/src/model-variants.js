// One scene: the AM-ARM200 (6 arm joints + jaw hinge). The RS fork carried
// seven variants (dual arm, rail tea, AGV, campus, ping-pong, stacking); those
// scenes, their meshes and their modules were dropped in this fork.
const arm = Object.freeze({
  id: 'arm',
  sceneXml: 'am200_grasp_scene.xml',
  labelKey: 'variant.arm',
  hasAgv: false,
  view: Object.freeze({
    position: [0.85, -0.85, 0.60],
    target: [0.30, 0, 0.16],
    far: 20
  })
});

export const MODEL_VARIANTS = Object.freeze({ arm });

export function selectedModelVariant(search = window.location.search) {
  const id = new URLSearchParams(search).get('variant');
  return MODEL_VARIANTS[id] || MODEL_VARIANTS.arm;
}

export function switchModelVariant(id) {
  const variant = MODEL_VARIANTS[id] || MODEL_VARIANTS.arm;
  const url = new URL(window.location.href);
  url.searchParams.set('variant', variant.id);
  window.location.assign(url);
}
