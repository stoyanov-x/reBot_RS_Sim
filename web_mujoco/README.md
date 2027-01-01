# Web MuJoCo — SO-ARM100

Browser MuJoCo WASM simulator for the SO-ARM100 (5 arm joints + jaw hinge),
ported from the reBot RS sim. See `../FORK.md` for what changed.

```sh
npm install
npm run dev      # http://127.0.0.1:5173/
```

- `so100_grasp_scene.xml` — table, three objects, storage zones, overhead and
  wrist cameras.
- Joint panel, TCP drag, camera feeds and object editing are live.
- Put away (one-click grasp) completes for all three objects; Stack works but
  is intermittent (see FORK.md).
