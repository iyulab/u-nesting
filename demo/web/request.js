// What the demo asks the solver: the controls it shows and the requests it
// builds from them. No DOM and no WebAssembly here, so the tests can run these
// same requests through the package (test/wasm_runtime_smoke.mjs).
//
// A setting the chosen strategy does not read is refused by the solver, not
// ignored. So both the controls and the request keep to what
// `available_strategies()` says the strategy reads.

export const STRATEGY_DIM = { '2d': '2d', '3d': '3d', cutting: '2d' };

// `config: true` marks a setting of the request's `config`; the others belong
// to the geometries, the boundary or the cutting configuration, and every
// strategy honours them.
function allControls(mode) {
  if (mode === '3d') {
    // The solver drops boxes that float (gravity) or rest on too little base
    // (stability). The effect shows with the metaheuristics (GA/SA/BRKGA),
    // which may place unsupported boxes; BLF/EP pack bottom-up.
    return [
      { key: 'time_limit_ms', config: true, label: 'Time limit (ms)', type: 'range', min: 100, max: 8000, step: 100, value: 2000 },
      { key: 'gravity', label: 'Gravity', type: 'toggle', value: false },
      { key: 'stability', label: 'Stability', type: 'toggle', value: false },
      { key: 'max_mass', label: 'Max mass (0 = none)', type: 'number', min: 0, value: 0 },
    ];
  }
  const base = [
    { key: 'spacing', config: true, label: 'Spacing', type: 'range', min: 0, max: 10, step: 0.5, value: 2 },
    { key: 'margin', config: true, label: 'Margin', type: 'range', min: 0, max: 20, step: 1, value: 0 },
    { key: 'population_size', config: true, label: 'Population', type: 'range', min: 10, max: 120, step: 10, value: 50 },
    { key: 'max_generations', config: true, label: 'Generations', type: 'range', min: 10, max: 300, step: 10, value: 100 },
    { key: 'target_utilization', config: true, label: 'Target util (0 = off)', type: 'range', min: 0, max: 1, step: 0.05, value: 0 },
    { key: 'time_limit_ms', config: true, label: 'Time limit (ms)', type: 'range', min: 100, max: 8000, step: 100, value: 2000 },
    { key: 'rotations', label: 'Rotations', type: 'checks', options: [0, 90, 180, 270], value: [0, 90] },
  ];
  if (mode === 'cutting') {
    base.push(
      { key: 'kerf_width', label: 'Kerf width', type: 'range', min: 0, max: 3, step: 0.1, value: 0.5 },
      { key: 'cut_speed', label: 'Cut speed', type: 'range', min: 10, max: 300, step: 10, value: 100 },
      { key: 'rapid_speed', label: 'Rapid speed', type: 'range', min: 50, max: 1000, step: 50, value: 500 },
    );
  }
  return base;
}

// The settings `strategy` reads, from the catalog `available_strategies()` returns.
function readsOf(catalog, mode, strategy) {
  const info = (catalog[STRATEGY_DIM[mode]] || []).find((s) => s.name === strategy);
  return info ? info.reads : [];
}

// The controls to show for a strategy. `values` are settings already chosen:
// a control that stays on screen keeps its value.
export function controlSpec(catalog, mode, strategy, values = {}) {
  const reads = readsOf(catalog, mode, strategy);
  return allControls(mode)
    .filter((c) => !c.config || reads.includes(c.key))
    .map((c) => (c.key in values ? { ...c, value: values[c.key] } : c));
}

// The request's `config`: the settings shown, and no others.
function config(catalog, mode, strategy, values) {
  const out = { strategy };
  for (const c of controlSpec(catalog, mode, strategy)) {
    if (!c.config || !(c.key in values)) continue;
    if (c.key === 'target_utilization' && !(values[c.key] > 0)) continue; // 0 = off
    out[c.key] = values[c.key];
  }
  return out;
}

// `mode` is '2d' or 'cutting': a cutting path starts from a 2D layout.
export function build2dRequest(catalog, mode, strategy, values, geometries, boundary) {
  return {
    geometries: geometries.map((g) => ({ ...g, rotations: values.rotations })),
    boundary,
    config: config(catalog, mode, strategy, values),
  };
}

export function buildCuttingRequest(values, geometries, solveResult) {
  return {
    geometries,
    solve_result: solveResult,
    cutting_config: {
      kerf_width: values.kerf_width,
      cut_speed: values.cut_speed,
      rapid_speed: values.rapid_speed,
    },
  };
}

export function build3dRequest(catalog, strategy, values, geometries, boundary) {
  return {
    geometries,
    boundary: {
      ...boundary,
      gravity: values.gravity,
      stability: values.stability,
      max_mass: values.max_mass > 0 ? values.max_mass : undefined,
    },
    config: config(catalog, '3d', strategy, values),
  };
}
