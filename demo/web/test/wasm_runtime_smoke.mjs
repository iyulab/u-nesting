// WASM runtime smoke test — exercises every strategy through an actual solve
// to catch runtime panics that `cargo check --target wasm32` cannot (Instant/thread).
//
// Usage:
//   1. wasm-pack build crates/wasm --target web --out-dir <pkg> --dev
//   2. node --test demo/web/test/wasm_runtime_smoke.mjs   (set PKG env to pkg dir)
//
// Defaults to ../pkg (the demo's own pkg) when PKG is unset.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, resolve } from 'node:path';
import { controlSpec, build2dRequest, build3dRequest, buildCuttingRequest } from '../request.js';
import { presets2d, presets3d } from '../presets.js';

const here = dirname(fileURLToPath(import.meta.url));
const pkgDir = process.env.PKG ?? resolve(here, '../pkg');
const mod = await import(pathToFileURL(resolve(pkgDir, 'u_nesting_wasm.js')).href);
const { default: init, solve_2d, solve_3d, optimize_cutting_path, available_strategies } = mod;
await init({ module_or_path: readFileSync(resolve(pkgDir, 'u_nesting_wasm_bg.wasm')) });

const STRATEGIES_2D = ['blf', 'nfp', 'ga', 'brkga', 'sa', 'gdrr', 'alns', 'separation'];
const STRATEGIES_3D = ['blf', 'ep', 'block', 'ga', 'brkga', 'sa'];

function req2d(strategy) {
  return ({
    geometries: [
      { id: 'A', polygon: [[0, 0], [40, 0], [40, 30], [0, 30]], quantity: 4 },
      { id: 'B', polygon: [[0, 0], [25, 0], [25, 25], [0, 25]], quantity: 3 },
    ],
    boundary: { width: 200, height: 200 },
    config: { strategy, time_limit_ms: 500 },
  });
}

function req3d(strategy) {
  return ({
    geometries: [{ id: 'mid', dimensions: [30, 20, 25], quantity: 6 }],
    boundary: { dimensions: [100, 100, 100] },
    config: { strategy, time_limit_ms: 500 },
  });
}

test('available_strategies lists each dimension with the settings each strategy reads', () => {
  const s = available_strategies();
  assert.deepEqual(s['2d'].map((i) => i.name), STRATEGIES_2D);
  assert.deepEqual(s['3d'].map((i) => i.name).sort(), [...STRATEGIES_3D].sort());
  for (const info of [...s['2d'], ...s['3d']]) assert.ok(info.reads.includes('spacing'), info.name);
});

for (const strategy of STRATEGIES_2D) {
  test(`solve_2d:${strategy} runs without panic`, () => {
    const out = solve_2d(req2d(strategy)); // throws RuntimeError on wasm panic
    const res = out;
    assert.ok(res, `solve_2d(${strategy}) returned a result`);
  });
}

for (const strategy of STRATEGIES_3D) {
  test(`solve_3d:${strategy} runs without panic`, () => {
    const out = solve_3d(req3d(strategy));
    const res = out;
    assert.ok(res, `solve_3d(${strategy}) returned a result`);
  });
}

// Reconstruct an oriented box footprint from the response orientation label
// (axis permutation, e.g. "zyx"), exactly as the demo self-check does.
function dimsForOrientation(base, label) {
  const axis = { x: 0, y: 1, z: 2 };
  const [a, b, c] = [...label].map((ch) => axis[ch]);
  return [base[a], base[b], base[c]];
}

// A 25x25x80 box only fits a 100x100x30 bin lying down, so the packer must rotate
// it and report the rotated orientation. Before the 0.3.4 fix, EP/GA/BRKGA reported
// the identity "xyz", which reconstructs to a 25x25x80 footprint that overflows the
// 30-tall bin — the exact "out-of-bounds" the demo self-check flagged on 0.3.3.
function req3dRotation(strategy) {
  return ({
    geometries: [{ id: 'tall', dimensions: [25, 25, 80], quantity: 3 }],
    boundary: { dimensions: [100, 100, 30] },
    config: { strategy, time_limit_ms: 500 },
  });
}

for (const strategy of STRATEGIES_3D) {
  test(`solve_3d:${strategy} reports orientation that keeps boxes in bounds`, () => {
    const res = solve_3d(req3dRotation(strategy));
    const base = [25, 25, 80];
    const [bx, by, bz] = [100, 100, 30];
    const e = 1e-6;
    for (const p of res.placements ?? []) {
      const [dx, dy, dz] = dimsForOrientation(base, p.orientation);
      assert.ok(
        p.x + dx <= bx + e && p.y + dy <= by + e && p.z + dz <= bz + e,
        `solve_3d(${strategy}) ${p.id}#${p.instance} out of bounds for reported ` +
          `orientation '${p.orientation}': pos(${p.x},${p.y},${p.z}) dims(${dx},${dy},${dz})`,
      );
    }
  });
}

// Multi-sheet (config.multi_sheet) runtime guard. 20 of 100x100 in a 300x300 sheet
// (9 per sheet) must spill across 3 sheets with nothing unplaced, and every placement
// x must be sheet-LOCAL (∈ [0, 300)) — the contract per-sheet panels render against.
// `cargo check`/FFI tests cannot catch a wasm-only regression in this path.
test('solve_2d:multi_sheet distributes overflow with sheet-local coords', () => {
  const req = ({
    geometries: [
      { id: 'part', polygon: [[0, 0], [100, 0], [100, 100], [0, 100]], quantity: 20 },
    ],
    boundary: { width: 300, height: 300 },
    config: { strategy: 'blf', multi_sheet: true },
  });
  const res = solve_2d(req);
  assert.equal(res.sheets_used, 3, '20 of 100x100 in 300x300 => 3 sheets');
  assert.equal(res.placements.length, 20, 'all 20 instances placed');
  assert.equal(res.unplaced.length, 0, 'nothing unplaced');
  assert.equal(res.total_requested, 20);
  for (const p of res.placements) {
    assert.ok(p.x >= 0 && p.x < 300, `x=${p.x} on sheet ${p.sheet_index} must be sheet-local in [0, 300)`);
    assert.ok(p.sheet_index >= 0 && p.sheet_index < 3, `sheet_index ${p.sheet_index} out of range`);
  }
});

// Default (no multi_sheet) keeps the single-sheet path: overflow stays unplaced.
test('solve_2d:single-sheet default leaves overflow unplaced', () => {
  const req = ({
    geometries: [
      { id: 'part', polygon: [[0, 0], [100, 0], [100, 100], [0, 100]], quantity: 20 },
    ],
    boundary: { width: 300, height: 300 },
    config: { strategy: 'blf' },
  });
  const res = solve_2d(req);
  assert.ok(res.sheets_used <= 1, 'single-sheet uses at most 1 sheet');
  assert.equal(res.total_requested, 20);
  assert.equal(res.unplaced.length, 1, 'overflow surfaces as 1 deduped unplaced id');
});

// A refusal is thrown as an Error carrying the code and the path of the field.
test('a refused request throws with code and parameter', () => {
  assert.throws(
    () => solve_2d({ geometries: [], boundary: { width: 10, height: 10 } }),
    (e) => e instanceof Error && e.code === 'empty_input' && e.parameter === 'geometries',
  );
});

// The page's own requests: what the Run button sends for every preset and
// strategy with the controls as they first appear. The page once sent every
// setting to every strategy, and the solver refuses a setting the strategy does
// not read -- the requests above, written for this file, could not show it.
function shownValues(mode, strategy) {
  const values = {};
  for (const c of controlSpec(available_strategies(), mode, strategy)) values[c.key] = c.value;
  return { ...values, time_limit_ms: 200 };
}

for (const strategy of STRATEGIES_2D) {
  for (const [name, preset] of Object.entries(presets2d)) {
    test(`page request 2d:${strategy}:${name} is answered`, () => {
      const request = build2dRequest(available_strategies(), '2d', strategy, shownValues('2d', strategy),
        preset.geometries, preset.boundary);
      if (strategy === 'separation' && preset.boundary.polygon) {
        // It works on a rectangle only; the page shows the refusal as is.
        assert.throws(() => solve_2d(request), (e) => e.code === 'invalid_option');
        return;
      }
      assert.ok(solve_2d(request).placements.length > 0);
    });
  }
  test(`page request cutting:${strategy} is answered`, () => {
    const { geometries, boundary } = presets2d.withHoles;
    const values = shownValues('cutting', strategy);
    const request = build2dRequest(available_strategies(), 'cutting', strategy, values, geometries, boundary);
    const layout = solve_2d(request);
    const path = optimize_cutting_path(buildCuttingRequest(values, request.geometries, layout));
    assert.ok(path.sequence.length > 0);
  });
}

for (const strategy of STRATEGIES_3D) {
  test(`page request 3d:${strategy} is answered`, () => {
    const { geometries, boundary } = presets3d.boxes;
    const request = build3dRequest(available_strategies(), strategy, shownValues('3d', strategy), geometries, boundary);
    assert.ok(solve_3d(request).placements.length > 0);
  });
}

test('the page shows the population only to a strategy that reads it', () => {
  const keys = (strategy) => controlSpec(available_strategies(), '2d', strategy).map((c) => c.key);
  assert.ok(keys('ga').includes('population_size'));
  assert.ok(!keys('nfp').includes('population_size'));
});
