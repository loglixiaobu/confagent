import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createRaster, drawDisc, drawLine, encodeJpeg, encodePng } from '../src/image.js'
import { decodeImage } from '../src/image.js'
import { normalizeCalibration, pixelToData, dataToPixel, pixelSpreadToData } from '../src/calibrate.js'
import { extractRaster, inspectRaster, toCsv, buildOverlaySvg } from '../src/extract.js'
import { apply } from '../src/index.js'
import { WORKBENCH_HTML } from '../src/workbench.generated.js'

const RED = [214, 39, 40]
const BLUE = [31, 119, 180]
const linearCal = { origin: [50, 450], xPoint: [550, 450], yPoint: [50, 50], xOrigin: 0, xValue: 10, yOrigin: 0, yValue: 100, xScale: 'linear', yScale: 'linear' }

function makePlot({ width = 600, height = 500, series = 'line', color = RED, background = [255, 255, 255, 255], legend = false } = {}) {
  const image = createRaster(width, height, background)
  const axis = [40, 40, 40, 255]
  drawLine(image, 50, 450, 550, 450, axis, 2)
  drawLine(image, 50, 450, 50, 50, axis, 2)
  for (let i = 0; i <= 10; i++) {
    const x = 50 + i * 50
    drawLine(image, x, 450, x, 445, axis, 1)
  }
  for (let i = 0; i <= 10; i++) {
    const y = 450 - i * 40
    drawLine(image, 50, y, 55, y, axis, 1)
  }
  if (series === 'line') {
    for (let x = 50; x <= 550; x++) {
      const t = (x - 50) / 500
      const y = 450 - t * 400
      drawDisc(image, x, y, 1.25, [...color, 255])
    }
  } else {
    for (let i = 0; i <= 10; i++) {
      const x = 50 + i * 50
      const y = 450 - i * 40
      drawDisc(image, x, y, 5, [...color, 255])
    }
  }
  if (legend) {
    drawLine(image, 420, 30, 520, 30, color, 3)
  }
  return image
}

test('linear calibration maps pixels to data and back', () => {
  const cal = normalizeCalibration(linearCal)
  assert.deepEqual({ ...pixelToData(cal, 50, 450), inside: undefined }, { x: 0, y: 0, u: 0, v: 0, inside: undefined })
  assert.ok(Math.abs(pixelToData(cal, 550, 450).x - 10) < 1e-9)
  assert.ok(Math.abs(pixelToData(cal, 50, 50).y - 100) < 1e-9)
  const mid = pixelToData(cal, 300, 250)
  assert.ok(Math.abs(mid.x - 5) < 1e-9)
  assert.ok(Math.abs(mid.y - 50) < 1e-9)
  const [px, py] = dataToPixel(cal, 7.5, 25)
  assert.ok(Math.abs(px - 425) < 1e-9)
  assert.ok(Math.abs(py - 350) < 1e-9)
  assert.ok(pixelSpreadToData(cal, 300, 250, 2).x > 0)
})

test('log calibration handles positive values on both axes', () => {
  const cal = normalizeCalibration({ origin: [50, 450], xPoint: [550, 450], yPoint: [50, 50], xOrigin: 1, xValue: 1000, yOrigin: 0.1, yValue: 10, xScale: 'log', yScale: 'log' })
  const mid = pixelToData(cal, 300, 250)
  assert.ok(Math.abs(mid.x - Math.sqrt(1000)) < 1e-6)
  assert.ok(Math.abs(mid.y - 1) < 1e-9)
  assert.throws(() => normalizeCalibration({ ...linearCal, xScale: 'log', xOrigin: 0 }), /positive/i)
  assert.throws(() => normalizeCalibration({ ...linearCal, xPoint: [50, 450] }), /collinear|too close/i)
})

test('inspectRaster finds dominant colors and axis candidates', () => {
  const image = makePlot()
  const out = inspectRaster(image, { path: 'synthetic.png' })
  assert.equal(out.image.width, 600)
  assert.equal(out.image.height, 500)
  assert.ok(out.dominantColors.some((c) => c.hex === '#ffffff' || c.hex === '#d62728' || c.hex === '#1f77b4'))
  assert.ok(out.axisCandidates.horizontal.length >= 1)
  assert.ok(out.axisCandidates.vertical.length >= 1)
  assert.ok(out.axisCandidates.horizontal.some((a) => Math.abs(a.pixelY - 450) <= 2))
  assert.ok(out.axisCandidates.vertical.some((a) => Math.abs(a.pixelX - 50) <= 2))
  assert.ok(out.plotBox && out.plotBox.width > 400)
})

test('line extraction recovers a known linear series', () => {
  const image = makePlot()
  const out = extractRaster(image, { calibration: linearCal, color: '#d62728', tolerance: 40, mode: 'line', roi: { x: 50, y: 50, width: 501, height: 401 } })
  assert.equal(out.resolvedMode, 'line')
  assert.ok(out.points.length > 450)
  assert.ok(out.stats.confidence.high / out.points.length > 0.8)
  let total = 0
  for (const p of out.points) {
    const expected = (p.pixelX - 50) / 500 * 10
    total += Math.abs(p.x - expected)
  }
  assert.ok(total / out.points.length < 0.01)
  assert.ok(out.points.every((p) => p.spreadPx >= 0 && Number.isFinite(p.uncertaintyX) && Number.isFinite(p.uncertaintyY)))
})

test('marker extraction and auto mode recover discrete points', () => {
  const image = makePlot({ series: 'markers' })
  const out = extractRaster(image, { calibration: linearCal, color: '#d62728', tolerance: 40, mode: 'auto', roi: { x: 50, y: 50, width: 501, height: 401 } })
  assert.equal(out.resolvedMode, 'markers')
  assert.equal(out.points.length, 11)
  for (const p of out.points) {
    const ix = Math.round((p.pixelX - 50) / 50)
    assert.ok(Math.abs(p.x - ix) < 0.08)
    assert.ok(Math.abs(p.y - ix * 10) < 0.8)
  }
})

test('auto mode chooses line for a continuous curve', () => {
  const image = makePlot()
  const out = extractRaster(image, { calibration: linearCal, color: '#d62728', tolerance: 40, mode: 'auto', roi: { x: 50, y: 50, width: 501, height: 401 } })
  assert.equal(out.resolvedMode, 'line')
})

test('ROI excludes a same-color legend outside the plot area', () => {
  const image = makePlot({ legend: true })
  const out = extractRaster(image, { calibration: linearCal, color: '#d62728', tolerance: 40, mode: 'line', roi: { x: 50, y: 50, width: 501, height: 401 } })
  assert.ok(out.points.every((p) => p.pixelY >= 50 && p.pixelY <= 450))
  assert.ok(out.points.every((p) => p.pixelY >= 50 && p.pixelY <= 450))
})

test('log y extraction recovers a geometric series', () => {
  const image = createRaster(600, 500)
  drawLine(image, 50, 450, 550, 450, [40, 40, 40, 255], 2)
  drawLine(image, 50, 450, 50, 50, [40, 40, 40, 255], 2)
  for (let x = 50; x <= 550; x++) drawDisc(image, x, 450 - (x - 50) * 0.8, 1.25, [...BLUE, 255])
  const out = extractRaster(image, { calibration: { ...linearCal, yOrigin: 0.1, yValue: 10, yScale: 'log' }, color: '#1f77b4', tolerance: 40, mode: 'line', roi: { x: 50, y: 50, width: 501, height: 401 } })
  const mid = out.points.reduce((best, p) => Math.abs(p.pixelX - 300) < Math.abs(best.pixelX - 300) ? p : best, out.points[0])
  assert.ok(Math.abs(mid.y - 1) < 0.03)
})

test('JPEG input decodes and tolerates compression noise', () => {
  const png = makePlot()
  const jpegBytes = encodeJpeg(png, 92)
  const decoded = decodeImage(jpegBytes)
  assert.equal(decoded.format, 'jpeg')
  const out = extractRaster(decoded, { calibration: linearCal, color: '#d62728', tolerance: 80, mode: 'line', roi: { x: 50, y: 50, width: 501, height: 401 } })
  assert.ok(out.points.length > 400)
  let total = 0
  for (const p of out.points) total += Math.abs(p.y - ((p.pixelX - 50) / 500 * 100))
  assert.ok(total / out.points.length < 1.5)
  assert.ok(out.warnings.some((w) => /JPEG/.test(w)))
})

test('CSV and SVG overlay expose provenance-friendly output', () => {
  const image = makePlot()
  const out = extractRaster(image, { calibration: linearCal, color: '#d62728', tolerance: 40, mode: 'line', roi: { x: 50, y: 50, width: 501, height: 401 } })
  const csv = toCsv(out.points)
  assert.match(csv, /^x,y,pixel_x,pixel_y,spread_px,uncertainty_x,uncertainty_y,confidence,component_pixels\n/)
  assert.ok(csv.split('\n').length > 400)
  const svg = buildOverlaySvg(image, encodePng(image), out)
  assert.match(svg, /<svg /)
  assert.match(svg, /data:image\/png;base64,/)
  assert.ok((svg.match(/<circle /g) || []).length > 400)
})

test('host tools register, write files, and resolve relative output directories', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'dsh-plot-test-'))
  try {
    const image = makePlot()
    const imagePath = join(dir, 'figure.png')
    await import('node:fs/promises').then((fs) => fs.writeFile(imagePath, encodePng(image)))
    const tools = {}
    const ctx = { get: () => ({ get: () => dir }), tools: { register(tool) { tools[tool.name] = tool } } }
    apply(ctx)
    assert.deepEqual(Object.keys(tools).sort(), ['plot_extract', 'plot_inspect', 'plot_workbench'])
    const inspected = await tools.plot_inspect.execute({ image: 'figure.png' }, { agent: { session: {} } })
    assert.equal(inspected.image.width, 600)
    assert.equal(typeof inspected.image.sha256, 'string')
    const extracted = await tools.plot_extract.execute({ image: 'figure.png', color: '#d62728', calibration: linearCal, tolerance: 40, mode: 'line', roi: { x: 50, y: 50, width: 501, height: 401 }, outputDir: 'out', label: 'demo' }, { agent: { session: {} } })
    assert.ok(extracted.files.csv.startsWith(join(dir, 'out')))
    const provenance = JSON.parse(await readFile(extracted.files.json, 'utf8'))
    assert.equal(provenance.tool, 'dsh-plot-digitizer')
    assert.equal(provenance.image.sha256, inspected.image.sha256)
    assert.equal(provenance.calibration.xValue, 10)
    assert.ok(provenance.points.length > 400)
    assert.ok((await stat(extracted.files.overlay)).size > 1000)
    const workbench = await tools.plot_workbench.execute({}, { agent: { session: {} } })
    assert.ok((await stat(workbench.path)).size > 20000)
    assert.match(await readFile(workbench.path, 'utf8'), /Plot digitizer workbench/)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('workbench is self-contained and its script parses', () => {
  assert.match(WORKBENCH_HTML, /<canvas id="canvas"/)
  assert.match(WORKBENCH_HTML, /Extract series/)
  assert.doesNotMatch(WORKBENCH_HTML, /https?:\/\/(?!www\.w3\.org)/)
  const script = WORKBENCH_HTML.match(/<script>([\s\S]*)<\/script>/)[1]
  assert.doesNotThrow(() => new Function(script))
})
