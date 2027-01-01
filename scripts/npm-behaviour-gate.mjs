// Binding behaviour gate: errors and absent values as a JS caller sees them.
//
// An import-only smoke test proves the package loads, not that any binding
// answers with the documented shape. The host-target tests never build a JS
// `Error` and serialize with serde_json, so what is only observable against
// the built package is whether a refusal arrives as an `Error` carrying
// `code` and its fields, and an absent value as `null` rather than
// `undefined` or `NaN`.
//
//   PKG_NAME=<package-name> node scripts/npm-behaviour-gate.mjs
//
// Run it from a directory where the package is installed -- the publish
// workflow's smoke directory, or any directory with a local build under
// node_modules. The package is resolved from the working directory, not from
// this file. The publish workflow runs it after the README examples and before
// `npm publish`; keeping the assertions in a file rather than in the workflow
// means the same checks can run against a local build before the push that
// publishes, so an assertion the engine no longer satisfies is found there.

import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const pkg = process.env.PKG_NAME
if (!pkg) {
  console.error('usage: PKG_NAME=<package-name> node npm-behaviour-gate.mjs')
  process.exit(2)
}
const requireFromCwd = createRequire(join(process.cwd(), 'noop.js'))
const m = await import(pathToFileURL(requireFromCwd.resolve(pkg)).href)
let checks = 0
const ok = (c, msg) => { checks++; if (!c) throw new Error(msg) }
const refusal = (f) => { try { f() } catch (e) { return e } return null }


const isRefusal = (e, code) => e instanceof Error && e.code === code && typeof e.message === 'string' && e.message.length > 0
const show = (e) => `${JSON.stringify(e)} ${e}`
const square = [[0, 0], [10, 0], [10, 10], [0, 10]]
const problem = () => ({
  geometries: [{ id: 'sq', polygon: square, quantity: 2 }],
  boundary: { width: 30, height: 20 },
  config: { strategy: 'blf', spacing: 1 },
})

// A layout arrives as a plain object; an absent value is `null`.
const solved = m.solve_2d(problem())
ok(solved.success === true && solved.placements.length === 2 && solved.unplaced.length === 0 &&
  solved.stop_reason === 'completed' && typeof solved.utilization === 'number' && solved.error === null,
  `solve_2d: two squares: ${JSON.stringify(solved)}`)
ok(JSON.stringify(m.solve_2d(problem()).placements) === JSON.stringify(solved.placements),
  'solve_2d: a deterministic strategy gives the same layout twice')

// The checker judges it, and a broken layout is a result, not a refusal.
let check = m.check_2d({ problem: problem(), solve_result: solved })
ok(check.feasible === true && check.violations.length === 0, `check_2d: the engine's own layout: ${JSON.stringify(check)}`)
const moved = structuredClone(solved)
moved.placements[1].x = moved.placements[0].x
moved.placements[1].y = moved.placements[0].y
check = m.check_2d({ problem: problem(), solve_result: moved })
ok(check.feasible === false && check.violations.length === 1 && check.violations[0].code === 'overlap' &&
  check.violations[0].placement === 0 && check.violations[0].other === 1, `check_2d: one piece on another: ${JSON.stringify(check)}`)

// What does not fit is reported, not dropped.
const tight = problem()
tight.geometries[0].quantity = 9
const partial = m.solve_2d(tight)
ok(partial.success === true && partial.placements.length < 9 && partial.unplaced.join() === 'sq' &&
  m.check_2d({ problem: tight, solve_result: partial }).feasible === true, `solve_2d: more copies than fit: ${JSON.stringify(partial)}`)

// 3D: the same, with boxes.
const packing = {
  geometries: [{ id: 'box', dimensions: [10, 10, 10], quantity: 3 }],
  boundary: { dimensions: [30, 10, 10] },
  config: { strategy: 'blf' },
}
const packed = m.solve_3d(packing)
ok(packed.success === true && packed.placements.length === 3 && packed.unplaced.length === 0 && typeof packed.stop_reason === 'string',
  `solve_3d: three boxes in a row: ${JSON.stringify(packed)}`)
ok(m.check_3d({ problem: packing, solve_result: packed }).feasible === true, 'check_3d: the engine\'s own packing')

// A refusal is an Error carrying `code` and the fields behind it.
let p = problem()
p.geometries[0].quantity = 0
let e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'geometries[0].quantity' && e.min === 1 && e.got === 0,
  `quantity 0: ${show(e)}`)
p = problem()
p.config.spacing = -1
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'config.spacing' && e.min === 0 && e.got === -1, `spacing -1: ${show(e)}`)
p = problem()
p.geometries = []
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'empty_input') && e.parameter === 'geometries', `no geometries: ${show(e)}`)
p = problem()
p.config.strategy = 'annealing'
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'unknown_option') && e.parameter === 'config.strategy' && e.got === 'annealing' && e.expected.includes('blf'),
  `an unknown strategy: ${show(e)}`)
p = problem()
p.config.strategy = 'ep'
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'invalid_option') && e.parameter === 'config.strategy', `a 3D strategy in a 2D request: ${show(e)}`)
p = problem()
p.geometries[0].polygon = [[0, 0], [10, NaN], [10, 10], [0, 10]]
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'value_not_finite') && typeof e.parameter === 'string' && e.parameter.startsWith('geometries[0].polygon'),
  `a NaN vertex: ${show(e)}`)
p = problem()
p.geometries[0].polygon = [[0, 0], [10, 0]]
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'invalid_geometry') && e.id === 'sq', `a two-vertex polygon: ${show(e)}`)
p = problem()
p.geometries.push({ id: 'sq', polygon: square })
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'duplicate_id') && e.id === 'sq' && e.first === 0 && e.index === 1, `a repeated id: ${show(e)}`)
p = problem()
p.boundary = { width: 30 }
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'invalid_boundary'), `half a boundary: ${show(e)}`)
p = problem()
p.geometries[0].quantity = 2.5
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'malformed_input') && e.parameter === 'geometries[0].quantity', `quantity 2.5: ${show(e)}`)
p = problem()
p.geometries.push(['b', square])
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'malformed_input') && e.parameter === 'geometries[1]', `an array as a geometry: ${show(e)}`)
p = problem()
p.geometries[0].quantity = -1
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'geometries[0].quantity' && e.min === 1 && e.got === -1,
  `quantity -1 is out of range like 0, not malformed: ${show(e)}`)
p = problem()
p.config.no_such_option = 1
e = refusal(() => m.solve_2d(p))
ok(isRefusal(e, 'malformed_input'), `an unknown key: ${show(e)}`)
e = refusal(() => m.solve_2d(JSON.stringify(problem())))
ok(isRefusal(e, 'malformed_input') && e.parameter === 'request', `a JSON string: ${show(e)}`)
e = refusal(() => m.check_2d(JSON.stringify({ problem: problem(), solve_result: solved })))
ok(isRefusal(e, 'malformed_input'), `check_2d: a JSON string: ${show(e)}`)
e = refusal(() => m.solve_3d({ ...packing, config: { strategy: 'blf', multi_sheet: true } }))
ok(isRefusal(e, 'invalid_option') && e.parameter === 'config.multi_sheet', `solve_3d: multi_sheet: ${show(e)}`)

// The catalogues.
const strategies = m.available_strategies()
ok(JSON.stringify(strategies).includes('"blf"') && JSON.stringify(strategies).includes('"alns"'),
  `available_strategies: ${JSON.stringify(strategies).slice(0, 300)}`)
ok(/^\d+\.\d+\.\d+/.test(m.version()), `version: ${m.version()}`)
const catalogue = m.codes()
const refusals = new Set(catalogue.refusals.map((r) => r.code))
for (const code of ['parameter_out_of_range', 'empty_input', 'unknown_option', 'invalid_option', 'value_not_finite',
  'invalid_geometry', 'duplicate_id', 'invalid_boundary', 'malformed_input', 'internal']) {
  ok(refusals.has(code), `codes() lists the refusal ${code}`)
}
const overlap = catalogue.violations.find((v) => v.code === 'overlap')
ok(overlap && overlap.fields.includes('placement') && overlap.fields.includes('other') && overlap.checkers.includes('check_2d'),
  `codes() lists the violation overlap: ${JSON.stringify(overlap)}`)

console.log(`behaviour gate: ok (${checks} checks)`)
