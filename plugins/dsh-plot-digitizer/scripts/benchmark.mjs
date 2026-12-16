import { mkdir, writeFile } from 'node:fs/promises'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createRaster, drawDisc, drawLine, encodeJpeg, encodePng } from '../src/image.js'
import { decodeImage } from '../src/image.js'
import { extractRaster } from '../src/extract.js'
import { normalizeCalibration, pixelToData } from '../src/calibrate.js'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const W = 800
const H = 600
const RED = [214, 39, 40]
const BLUE = [31, 119, 180]
const GREEN = [44, 160, 44]
const AXIS = [35, 35, 35, 255]

function baseCal(axis = {}) {
  return { origin: [80, 520], xPoint: [720, 520], yPoint: [80, 80], xOrigin: 0, xValue: 10, yOrigin: 0, yValue: 100, xScale: 'linear', yScale: 'linear', ...axis }
}

function toPixel(cal, x, y) {
  const u = cal.xScale === 'log' ? Math.log10(x / cal.xOrigin) / Math.log10(cal.xValue / cal.xOrigin) : (x - cal.xOrigin) / (cal.xValue - cal.xOrigin)
  const v = cal.yScale === 'log' ? Math.log10(y / cal.yOrigin) / Math.log10(cal.yValue / cal.yOrigin) : (y - cal.yOrigin) / (cal.yValue - cal.yOrigin)
  return [cal.origin[0] + u * (cal.xPoint[0] - cal.origin[0]) + v * (cal.yPoint[0] - cal.origin[0]), cal.origin[1] + u * (cal.xPoint[1] - cal.origin[1]) + v * (cal.yPoint[1] - cal.origin[1])]
}

function drawAxes(image, cal, { legend = false } = {}) {
  drawLine(image, 80, 520, 720, 520, AXIS, 2)
  drawLine(image, 80, 520, 80, 80, AXIS, 2)
  for (let i = 0; i <= 10; i++) {
    const x = 80 + i * 64
    drawLine(image, x, 520, x, 514, AXIS, 1)
  }
  for (let i = 0; i <= 10; i++) {
    const y = 520 - i * 44
    drawLine(image, 80, y, 86, y, AXIS, 1)
  }
  if (legend) drawLine(image, 600, 30, 700, 30, RED, 3)
}

function drawSeries(image, cal, f, { color = RED, mode = 'line', samples = 0, radius = 2.2, xMin = 0, xMax = 10 } = {}) {
  if (mode === 'markers') {
    const n = samples || 11
    for (let i = 0; i < n; i++) {
      const x = xMin + (xMax - xMin) * i / (n - 1)
      const [px, py] = toPixel(cal, x, f(x))
      drawDisc(image, px, py, radius, [...color, 255])
    }
  } else {
    const n = samples || 1400
    let prev = null
    for (let i = 0; i < n; i++) {
      const x = xMin + (xMax - xMin) * i / (n - 1)
      const [px, py] = toPixel(cal, x, f(x))
      if (prev) drawLine(image, prev[0], prev[1], px, py, [...color, 255], 2.2)
      prev = [px, py]
    }
  }
}

function makeCase(def) {
  const cal = baseCal(def.axis || {})
  const image = createRaster(W, H)
  drawAxes(image, cal, { legend: def.legend })
  for (const other of def.others || []) drawSeries(image, cal, other.f, { color: other.color, mode: other.mode || 'line', radius: other.radius || 2.2 })
  drawSeries(image, cal, def.f, { color: def.color || RED, mode: def.mode || 'line', samples: def.samples, radius: def.radius || 2.2, xMin: def.xMin, xMax: def.xMax })
  let bytes = encodePng(image)
  let format = 'png'
  if (def.jpeg) { bytes = encodeJpeg(image, def.jpeg); format = 'jpeg' }
  return { ...def, cal, bytes, format }
}

const cases = []
const add = (name, f, extra = {}) => cases.push({ name, f, ...extra })
add('linear rising line', (x) => 8 + 8.2 * x)
add('linear falling line', (x) => 92 - 7.4 * x)
add('quadratic curve', (x) => 5 + 0.9 * x * x)
add('sine wave', (x) => 50 + 32 * Math.sin(x * 0.9))
add('damped oscillation', (x) => 50 + 38 * Math.exp(-0.18 * x) * Math.cos(x * 1.4))
add('step function', (x) => x < 3 ? 20 : x < 6 ? 55 : 82)
add('steep line', (x) => 10 + 8.4 * x, { axis: { xValue: 10, yValue: 100 } })
add('log y axis', (x) => 0.2 * Math.pow(5, x), { axis: { yOrigin: 0.1, yValue: 1000, yScale: 'log' } })
add('log-log power law', (x) => 0.5 * Math.pow(x + 0.2, 1.3), { xMin: 0.1, xMax: 10, axis: { xOrigin: 0.1, xValue: 10, yOrigin: 0.1, yValue: 100, xScale: 'log', yScale: 'log' } })
add('jpeg q92 line', (x) => 12 + 7.2 * x, { jpeg: 92 })
add('jpeg q85 line', (x) => 88 - 6.5 * x, { jpeg: 85 })
add('jpeg q92 markers', (x) => 15 + 7.5 * x, { mode: 'markers', jpeg: 92 })
add('markers linear', (x) => 10 + 8 * x, { mode: 'markers' })
add('markers small radius', (x) => 20 + 5 * x, { mode: 'markers', radius: 1.6 })
add('markers large radius', (x) => 85 - 6 * x, { mode: 'markers', radius: 4 })
add('markers log y', (x) => 0.3 * Math.pow(2.2, x), { mode: 'markers', axis: { yOrigin: 0.1, yValue: 1000, yScale: 'log' } })
add('markers dense 21', (x) => 50 + 30 * Math.sin(x * 0.8), { mode: 'markers', samples: 21 })
add('markers sparse 7', (x) => 10 + 9 * x, { mode: 'markers', samples: 7 })
add('legend outside ROI', (x) => 15 + 6.5 * x, { legend: true })
add('two series red on blue', (x) => 20 + 7 * x, { others: [{ f: (x) => 85 - 7 * x, color: BLUE }] })
add('three series red on blue/green', (x) => 50 + 25 * Math.sin(x * 0.7), { others: [{ f: (x) => 15 + 6 * x, color: BLUE }, { f: (x) => 90 - 5 * x, color: GREEN }] })
add('two marker series', (x) => 12 + 8 * x, { mode: 'markers', others: [{ f: (x) => 88 - 8 * x, color: BLUE, mode: 'markers' }] })
add('nonlinear saturation', (x) => 95 * (1 - Math.exp(-x * 0.55)))
add('linear with flat tail', (x) => Math.min(90, 10 + 12 * x))

const results = []
for (const def of cases) {
  const c = makeCase(def)
  const decoded = decodeImage(c.bytes)
  const roi = { x: 80, y: 80, width: 641, height: 441 }
  const out = extractRaster(decoded, { calibration: c.cal, color: '#d62728', tolerance: c.jpeg ? 78 : 48, mode: c.mode || 'auto', roi, background: '#ffffff', backgroundTolerance: 22 })
  const cal = normalizeCalibration(c.cal)
  const yRange = c.cal.yScale === 'log' ? Math.log10(c.cal.yValue / c.cal.yOrigin) : c.cal.yValue - c.cal.yOrigin
  let sum = 0
  let max = 0
  let used = 0
  for (const p of out.points) {
    const x = pixelToData(cal, p.pixelX, p.pixelY).x
    if (!(x >= 0 && x <= 10)) continue
    const expected = c.f(x)
    if (!(expected > 0)) continue
    const err = c.cal.yScale === 'log' ? Math.abs(Math.log10(p.y / expected)) / yRange : Math.abs(p.y - expected) / yRange
    sum += err
    max = Math.max(max, err)
    used++
  }
  const mae = used ? sum / used * 100 : 100
  const maxPct = max * 100
  results.push({ name: c.name, format: c.format, mode: c.mode || 'auto', resolvedMode: out.resolvedMode, points: out.points.length, used, maePct: Number(mae.toFixed(4)), maxPct: Number(maxPct.toFixed(4)), highShare: out.points.length ? Number(((out.stats.confidence.high || 0) / out.points.length).toFixed(3)) : 0, warnings: out.warnings.length })
}

const maes = results.map((r) => r.maePct).sort((a, b) => a - b)
const median = maes.length % 2 ? maes[Math.floor(maes.length / 2)] : (maes[maes.length / 2 - 1] + maes[maes.length / 2]) / 2
const failed = results.filter((r) => r.maePct > 2 || r.points === 0)
const summary = { cases: results.length, medianMaePct: Number(median.toFixed(4)), meanMaePct: Number((maes.reduce((a, b) => a + b, 0) / maes.length).toFixed(4)), worstMaePct: Math.max(...maes), failureRatePct: Number((failed.length / results.length * 100).toFixed(1)), failed: failed.map((r) => r.name) }
await mkdir(resolve(root, 'docs'), { recursive: true })
await writeFile(resolve(root, 'docs/benchmark-results.json'), JSON.stringify({ summary, results }, null, 2) + '\n')
const lines = [
  '# Synthetic accuracy benchmark',
  '',
  'This benchmark is intentionally reproducible and deterministic. It is **not** a substitute for ground-truth validation on published paper figures: the plots are generated from known functions, so the expected values are exact. Use the numbers to judge extraction error on in-scope plots, not to claim accuracy on arbitrary real papers.',
  '',
  `- Cases: **${summary.cases}**`,
  `- Median MAE: **${summary.medianMaePct}%** of the y-axis range`,
  `- Mean MAE: **${summary.meanMaePct}%**`,
  `- Worst MAE: **${summary.worstMaePct}%**`,
  `- Failure rate (MAE > 2% or zero points): **${summary.failureRatePct}%**`,
  '',
  '| # | Case | Format | Requested mode | Resolved | Points | MAE % of y-range | Max % | High-confidence share |',
  '| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |',
  ...results.map((r, i) => `| ${i + 1} | ${r.name} | ${r.format} | ${r.mode} | ${r.resolvedMode} | ${r.points} | ${r.maePct} | ${r.maxPct} | ${r.highShare} |`),
  '',
  '## Scope and known limits',
  '',
  '- Single-panel 2-D Cartesian plots; linear or log10 axes; one solid-color series per extraction.',
  '- PNG and JPEG inputs. JPEG compression shifts edge colors, so the benchmark uses a wider tolerance for JPEG cases.',
  '- Anti-aliased lines are summarized by the weighted centroid of matching pixels in each image column; marker mode uses connected-component centroids.',
  '- Overlapping series, gradients, error bars, multi-panel figures, polar/ternary plots, and heatmaps are out of scope. Manual correction in the workbench is required when the overlay shows a mismatch.',
  '- Real-paper validation with independently digitized ground truth has not been completed. Treat this as a v0.1 benchmark and verify the overlay before using extracted numbers.',
  '',
  'Run `npm run benchmark` to regenerate this file and `docs/benchmark-results.json`.',
  '',
]
await writeFile(resolve(root, 'docs/BENCHMARK.md'), lines.join('\n'))
console.log(JSON.stringify(summary, null, 2))
for (const r of results) console.log(`${r.name.padEnd(32)} ${String(r.points).padStart(4)} pts  MAE ${String(r.maePct).padStart(7)}%  max ${String(r.maxPct).padStart(7)}%  ${r.resolvedMode}`)
