import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, dirname, extname, isAbsolute, join, resolve } from 'node:path'
import { decodeImage } from './image.js'
import { ALGORITHM_VERSION, buildOverlaySvg, extractRaster, inspectRaster, sha256, toCsv } from './extract.js'
import { WORKBENCH_HTML } from './workbench.generated.js'

export const name = 'plot-digitizer'
export const inject = ['tools']

function expandHome(value) {
  if (typeof value !== 'string') return value
  if (value === '~') return homedir()
  if (value.startsWith('~/') || value.startsWith('~\\')) return join(homedir(), value.slice(2))
  return value
}

function workspaceOf(ctx, exec) {
  try {
    const wd = ctx.get?.('workingDirectory')
    const session = exec?.agent?.session
    if (wd && session) {
      const dir = wd.get(session)
      if (typeof dir === 'string' && dir) return dir
    }
    const cwd = exec?.agent?.cwd
    if (typeof cwd === 'string' && cwd) return cwd
  } catch {}
  return process.cwd()
}

function resolveUserPath(ctx, exec, value) {
  const expanded = expandHome(value)
  if (typeof expanded !== 'string' || !expanded.trim()) throw Object.assign(new Error('A file path is required.'), { code: 'MISSING_PATH' })
  return isAbsolute(expanded) ? resolve(expanded) : resolve(workspaceOf(ctx, exec), expanded)
}

function safeBase(value, fallback = 'plot') {
  const raw = String(value || fallback).replace(/[<>:"/\\|?*\u0000-\u001f]/g, '-').replace(/\s+/g, ' ').trim().replace(/^\.+$/, '')
  return (raw || fallback).slice(0, 80)
}

async function loadRaster(path) {
  let buffer
  try {
    buffer = await readFile(path)
  } catch (error) {
    throw Object.assign(new Error(`Cannot read image: ${path} (${error.code || error.message})`), { code: 'IMAGE_READ_FAILED' })
  }
  let image
  try {
    image = decodeImage(buffer)
  } catch (error) {
    throw Object.assign(new Error(error.message || 'Unsupported image.'), { code: error.code || 'UNSUPPORTED_IMAGE' })
  }
  return { buffer, image }
}

function inspectText(value) {
  const lines = [
    `Image: ${value.image.path}`,
    `Dimensions: ${value.image.width} × ${value.image.height} px (${value.image.format}, ${value.image.bytes} bytes)`,
    `SHA-256: ${value.image.sha256}`,
    `Estimated background: ${value.background}`,
    `Dominant colors: ${value.dominantColors.slice(0, 8).map((c) => `${c.hex} (${(c.share * 100).toFixed(1)}%)`).join(', ')}`,
  ]
  if (value.plotBox && typeof value.plotBox.width === 'number') lines.push(`Suggested plot box: x=${value.plotBox.x}, y=${value.plotBox.y}, width=${value.plotBox.width}, height=${value.plotBox.height}`)
  if (value.axisCandidates.horizontal.length) lines.push(`Horizontal axis candidates (pixelY): ${value.axisCandidates.horizontal.map((a) => a.pixelY).join(', ')}`)
  if (value.axisCandidates.vertical.length) lines.push(`Vertical axis candidates (pixelX): ${value.axisCandidates.vertical.map((a) => a.pixelX).join(', ')}`)
  if (value.warnings.length) lines.push(`Warnings: ${value.warnings.join(' | ')}`)
  lines.push('Axis candidates are suggestions only. Confirm three calibration pixels in the workbench or pass them to plot_extract.')
  return lines.join('\n')
}

function extractText(value) {
  const s = value.stats
  const lines = [
    `Extracted ${s.count} points (${value.resolvedMode} mode, algorithm ${value.algorithmVersion}).`,
    `Image: ${value.image.path} (${value.image.width} × ${value.image.height}, ${value.image.format})`,
    `Series color: ${value.options.color}, tolerance ${value.options.tolerance}, ROI ${value.options.roi.x},${value.options.roi.y} ${value.options.roi.width}×${value.options.roi.height}`,
    `Confidence: high ${s.confidence.high || 0}, medium ${s.confidence.medium || 0}, low ${s.confidence.low || 0}; median pixel spread ${s.medianSpreadPx === null ? '—' : s.medianSpreadPx.toFixed(2)} px`,
  ]
  if (value.files) {
    lines.push(`CSV: ${value.files.csv}`)
    lines.push(`Provenance JSON: ${value.files.json}`)
    lines.push(`Overlay SVG: ${value.files.overlay}`)
  }
  if (value.warnings.length) lines.push(`Warnings: ${value.warnings.join(' | ')}`)
  lines.push('Verify the overlay before using the numbers. For manual correction, run plot_workbench and edit points there.')
  return lines.join('\n')
}

const inspectTool = {
  name: 'plot_inspect',
  description: 'Inspect a PNG/JPEG paper figure before digitizing: image dimensions and hash, dominant colors, estimated background, and long contrasting rows/columns that may be axes. Read-only; it does not guess calibration.',
  parameters: {
    type: 'object',
    additionalProperties: false,
    properties: {
      image: { type: 'string', description: 'PNG or JPEG file path. Relative paths resolve from the current workspace.' },
    },
    required: ['image'],
  },
  output: {
    schema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        ok: { type: 'boolean' },
        image: { type: 'object', additionalProperties: true },
        background: { type: 'string' },
        dominantColors: { type: 'array', items: { type: 'object', additionalProperties: true } },
        axisCandidates: { type: 'object', additionalProperties: true },
        plotBox: { type: 'object', additionalProperties: true },
        warnings: { type: 'array', items: { type: 'string' } },
        notes: { type: 'array', items: { type: 'string' } },
      },
    },
    render: (_args, value) => [{ type: 'text', text: inspectText(value) }],
  },
  timeoutMs: 30_000,
  isConcurrencySafe: () => true,
  async execute(args, exec) {
    const path = resolveUserPath(ctxRef, exec, args?.image)
    const { buffer, image } = await loadRaster(path)
    const result = inspectRaster(image, { path, sha256: sha256(buffer), bytes: buffer.length })
    return { ...result, plotBox: result.plotBox || {}, image: { ...result.image, path, sha256: sha256(buffer), bytes: buffer.length } }
  },
}

const extractTool = {
  name: 'plot_extract',
  description: 'Extract one colored series from a single-panel 2-D Cartesian plot image. Supply three pixel calibration points (origin, x-axis point, y-axis point), their data values, and the series color. Writes CSV, provenance JSON, and an overlay SVG. Deterministic, local, no model calls.',
  parameters: {
    type: 'object',
    additionalProperties: false,
    properties: {
      image: { type: 'string', description: 'PNG or JPEG file path. Relative paths resolve from the current workspace.' },
      color: { type: 'string', description: 'Series color as #rrggbb. plot_inspect lists dominant colors.' },
      calibration: {
        type: 'object',
        additionalProperties: false,
        description: 'Affine axis calibration in pixel coordinates. origin is the data origin; xPoint/yPoint are known points on each axis; xValue/yValue are the data values at those points.',
        properties: {
          origin: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
          xPoint: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
          yPoint: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 },
          xOrigin: { type: 'number', description: 'Data value at origin on x. Defaults to 0 (linear) or 1 (log).' },
          yOrigin: { type: 'number', description: 'Data value at origin on y. Defaults to 0 (linear) or 1 (log).' },
          xValue: { type: 'number', description: 'Data value at xPoint.' },
          yValue: { type: 'number', description: 'Data value at yPoint.' },
          xScale: { type: 'string', enum: ['linear', 'log', 'log10'] },
          yScale: { type: 'string', enum: ['linear', 'log', 'log10'] },
        },
        required: ['origin', 'xPoint', 'yPoint', 'xValue', 'yValue'],
      },
      tolerance: { type: 'number', minimum: 1, maximum: 255, description: 'RGB Euclidean color tolerance. Default 45. Raise for JPEG/anti-aliased lines; lower if another series is picked up.' },
      background: { type: 'string', description: 'Optional #rrggbb background to exclude. Defaults to the image border mode.' },
      backgroundTolerance: { type: 'number', minimum: 0, maximum: 255, description: 'Background exclusion tolerance. Default 22.' },
      roi: {
        type: 'object',
        additionalProperties: false,
        description: 'Pixel rectangle to search. Exclude legends and labels. Defaults to the full image.',
        properties: { x: { type: 'number' }, y: { type: 'number' }, width: { type: 'number' }, height: { type: 'number' } },
        required: ['x', 'y', 'width', 'height'],
      },
      mode: { type: 'string', enum: ['auto', 'line', 'markers'], description: 'auto chooses markers for compact blobs and line otherwise. Default auto.' },
      minComponentPixels: { type: 'number', minimum: 1, description: 'Minimum connected-component size for marker mode. Default 4.' },
      maxPoints: { type: 'number', minimum: 1, maximum: 20000, description: 'Maximum points to return. Default 5000.' },
      outputDir: { type: 'string', description: 'Directory for CSV/JSON/SVG. Relative paths resolve from the workspace. Default <workspace>/plot-digitizer-output.' },
      label: { type: 'string', description: 'File name stem. Defaults to the image basename.' },
    },
    required: ['image', 'color', 'calibration'],
  },
  output: {
    schema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        ok: { type: 'boolean' },
        image: { type: 'object', additionalProperties: true },
        mode: { type: 'string' },
        resolvedMode: { type: 'string' },
        algorithmVersion: { type: 'string' },
        calibration: { type: 'object', additionalProperties: true },
        options: { type: 'object', additionalProperties: true },
        stats: { type: 'object', additionalProperties: true },
        warnings: { type: 'array', items: { type: 'string' } },
        points: { type: 'array', items: { type: 'object', additionalProperties: true } },
        files: { type: 'object', additionalProperties: true },
      },
    },
    render: (_args, value) => [{ type: 'text', text: extractText(value) }],
  },
  timeoutMs: 60_000,
  isConcurrencySafe: () => true,
  async execute(args, exec) {
    const imagePath = resolveUserPath(ctxRef, exec, args?.image)
    const { buffer, image } = await loadRaster(imagePath)
    const result = extractRaster(image, args)
    const workspace = workspaceOf(ctxRef, exec)
    const outputDir = args?.outputDir ? resolveUserPath(ctxRef, exec, args.outputDir) : join(workspace, 'plot-digitizer-output')
    await mkdir(outputDir, { recursive: true })
    const stem = safeBase(args?.label || basename(imagePath, extname(imagePath)))
    const files = {
      csv: join(outputDir, `${stem}-series.csv`),
      json: join(outputDir, `${stem}-series.json`),
      overlay: join(outputDir, `${stem}-overlay.svg`),
    }
    const provenance = {
      schemaVersion: 1,
      tool: 'dsh-plot-digitizer',
      algorithmVersion: ALGORITHM_VERSION,
      createdAt: new Date().toISOString(),
      image: { path: imagePath, sha256: sha256(buffer), width: image.width, height: image.height, format: image.format, bytes: buffer.length },
      calibration: result.calibration,
      options: result.options,
      mode: result.mode,
      resolvedMode: result.resolvedMode,
      stats: result.stats,
      warnings: result.warnings,
      points: result.points,
    }
    await writeFile(files.csv, toCsv(result.points), 'utf8')
    await writeFile(files.json, JSON.stringify(provenance, null, 2) + '\n', 'utf8')
    await writeFile(files.overlay, buildOverlaySvg(image, buffer, result), 'utf8')
    return {
      ...result,
      image: { path: imagePath, sha256: provenance.image.sha256, width: image.width, height: image.height, format: image.format, bytes: buffer.length },
      files,
    }
  },
}

const workbenchTool = {
  name: 'plot_workbench',
  description: 'Write a self-contained local HTML workbench for clicking axis calibration points, sampling a series color, previewing extracted points, dragging/adding/deleting corrections, and exporting CSV or JSON. The page makes no network requests.',
  parameters: {
    type: 'object',
    additionalProperties: false,
    properties: {
      outputPath: { type: 'string', description: 'HTML file to write. Relative paths resolve from the workspace. Default <workspace>/plot-digitizer-workbench.html.' },
    },
  },
  output: {
    schema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        ok: { type: 'boolean' },
        path: { type: 'string' },
        bytes: { type: 'number' },
        note: { type: 'string' },
      },
    },
    render: (_args, value) => [{ type: 'text', text: `Workbench written: ${value.path}\nOpen it in a browser, load a PNG/JPEG, click three calibration points, sample the series color, and extract. Everything runs locally; no network requests.` }],
  },
  timeoutMs: 15_000,
  isConcurrencySafe: () => true,
  async execute(args, exec) {
    const path = args?.outputPath ? resolveUserPath(ctxRef, exec, args.outputPath) : join(workspaceOf(ctxRef, exec), 'plot-digitizer-workbench.html')
    await mkdir(dirname(path), { recursive: true })
    await writeFile(path, WORKBENCH_HTML, 'utf8')
    return { ok: true, path, bytes: Buffer.byteLength(WORKBENCH_HTML), note: 'Open this file in a browser. It is self-contained and local-only.' }
  },
}

let ctxRef

export function apply(ctx) {
  ctxRef = ctx
  ctx.tools.register(inspectTool)
  ctx.tools.register(extractTool)
  ctx.tools.register(workbenchTool)
}
