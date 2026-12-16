import { createHash } from 'node:crypto'
import { colorDistance, detectBackground, dominantColors, parseColor, toHex } from './color.js'
import { calibrationSummary, normalizeCalibration, pixelSpreadToData, pixelToData } from './calibrate.js'

export const ALGORITHM_VERSION = '1.0.0'

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value))
}

function median(values) {
  if (!values.length) return 0
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

function normalizeRoi(input, image) {
  if (input === undefined || input === null) return { x: 0, y: 0, width: image.width, height: image.height }
  let x, y, width, height
  if (Array.isArray(input)) [x, y, width, height] = input
  else ({ x, y, width, height } = input)
  if (![x, y, width, height].every((n) => typeof n === 'number' && Number.isFinite(n))) throw Object.assign(new Error('roi must be {x,y,width,height} or [x,y,width,height].'), { code: 'INVALID_ROI' })
  const x0 = clamp(Math.round(x), 0, image.width - 1)
  const y0 = clamp(Math.round(y), 0, image.height - 1)
  const x1 = clamp(Math.round(x + width), x0 + 1, image.width)
  const y1 = clamp(Math.round(y + height), y0 + 1, image.height)
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
}

function buildMask(image, options) {
  const { color, tolerance, background, backgroundTolerance, roi } = options
  const mask = new Uint8Array(roi.width * roi.height)
  const weights = new Float32Array(roi.width * roi.height)
  let matches = 0
  for (let y = 0; y < roi.height; y++) {
    for (let x = 0; x < roi.width; x++) {
      const i = ((roi.y + y) * image.width + (roi.x + x)) * 4
      if (image.data[i + 3] < 16) continue
      const rgb = [image.data[i], image.data[i + 1], image.data[i + 2]]
      if (colorDistance(rgb, background) <= backgroundTolerance) continue
      const d = colorDistance(rgb, color)
      if (d > tolerance) continue
      mask[y * roi.width + x] = 1
      weights[y * roi.width + x] = 1 - d / (tolerance + 1)
      matches++
    }
  }
  return { mask, weights, matches }
}

function connectedComponents(mask, weights, width, height) {
  const seen = new Uint8Array(mask.length)
  const components = []
  const stack = new Int32Array(mask.length)
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || seen[start]) continue
    let top = 0
    stack[top++] = start
    seen[start] = 1
    let size = 0
    let sumX = 0
    let sumY = 0
    let sumW = 0
    let sumXX = 0
    let sumYY = 0
    let minX = width
    let maxX = -1
    let minY = height
    let maxY = -1
    while (top > 0) {
      const idx = stack[--top]
      const x = idx % width
      const y = (idx - x) / width
      const w = weights[idx] || 0.01
      size++
      sumX += x * w
      sumY += y * w
      sumW += w
      sumXX += x * x * w
      sumYY += y * y * w
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy
        if (ny < 0 || ny >= height) continue
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue
          const nx = x + dx
          if (nx < 0 || nx >= width) continue
          const nidx = ny * width + nx
          if (mask[nidx] && !seen[nidx]) {
            seen[nidx] = 1
            stack[top++] = nidx
          }
        }
      }
    }
    const cx = sumX / sumW
    const cy = sumY / sumW
    const variance = Math.max(0, sumXX / sumW - cx * cx) + Math.max(0, sumYY / sumW - cy * cy)
    const spread = Math.sqrt(variance)
    const boxArea = (maxX - minX + 1) * (maxY - minY + 1)
    components.push({ size, cx, cy, spread, minX, maxX, minY, maxY, compactness: size / boxArea })
  }
  return components
}

function confidenceForLine(count, spread) {
  if (count >= 2 && spread <= 2.5) return 'high'
  if (count >= 1 && spread <= 6) return 'medium'
  return 'low'
}

function confidenceForMarker(component, roi) {
  const limit = Math.max(3, Math.min(roi.width, roi.height) * 0.25)
  if (component.size >= 8 && component.compactness >= 0.35 && component.spread <= limit) return 'high'
  if (component.size >= 4) return 'medium'
  return 'low'
}

function makePoint(cal, roi, pixelX, pixelY, spreadPx, componentPixels, confidence) {
  const data = pixelToData(cal, pixelX, pixelY)
  const uncertainty = pixelSpreadToData(cal, pixelX, pixelY, spreadPx)
  return {
    x: data.x,
    y: data.y,
    pixelX,
    pixelY,
    spreadPx,
    uncertaintyX: uncertainty.x,
    uncertaintyY: uncertainty.y,
    confidence,
    componentPixels,
    inside: data.inside,
  }
}

function summarize(points, roi, warnings) {
  const confidence = { high: 0, medium: 0, low: 0 }
  for (const p of points) confidence[p.confidence] = (confidence[p.confidence] || 0) + 1
  const xs = points.map((p) => p.x)
  const ys = points.map((p) => p.y)
  const spreads = points.map((p) => p.spreadPx)
  return {
    count: points.length,
    xMin: xs.length ? Math.min(...xs) : null,
    xMax: xs.length ? Math.max(...xs) : null,
    yMin: ys.length ? Math.min(...ys) : null,
    yMax: ys.length ? Math.max(...ys) : null,
    medianSpreadPx: spreads.length ? median(spreads) : null,
    confidence,
    lowConfidenceShare: points.length ? confidence.low / points.length : 0,
    outsideCalibratedRange: points.filter((p) => !p.inside).length,
    roi,
    warnings,
  }
}

/**
 * Inspect an image: dominant colors, background, and long contrasting rows /
 * columns that are likely axes or frame lines. No calibration is guessed.
 */
export function inspectRaster(image, meta = {}) {
  const background = detectBackground(image)
  const colors = dominantColors(image, { limit: 12 })
  const bgLum = 0.2126 * background[0] + 0.7152 * background[1] + 0.0722 * background[2]
  const contrastThreshold = Math.max(55, Math.abs(bgLum - 128) * 0.35 + 55)
  const rowCounts = new Uint32Array(image.height)
  const rowMin = new Int32Array(image.height).fill(image.width)
  const rowMax = new Int32Array(image.height).fill(-1)
  const colCounts = new Uint32Array(image.width)
  const colMin = new Int32Array(image.width).fill(image.height)
  const colMax = new Int32Array(image.width).fill(-1)
  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) {
      const i = (y * image.width + x) * 4
      if (image.data[i + 3] < 16) continue
      const d = colorDistance([image.data[i], image.data[i + 1], image.data[i + 2]], background)
      if (d < contrastThreshold) continue
      rowCounts[y]++
      if (x < rowMin[y]) rowMin[y] = x
      if (x > rowMax[y]) rowMax[y] = x
      colCounts[x]++
      if (y < colMin[x]) colMin[x] = y
      if (y > colMax[x]) colMax[x] = y
    }
  }
  const group = (counts, mins, maxs, minLength) => {
    const out = []
    let start = -1
    for (let i = 0; i <= counts.length; i++) {
      const hit = i < counts.length && counts[i] >= minLength
      if (hit && start < 0) start = i
      if (!hit && start >= 0) {
        const end = i - 1
        let best = start
        let maxCount = 0
        let lo = Infinity
        let hi = -1
        for (let j = start; j <= end; j++) {
          if (counts[j] > maxCount) {
            maxCount = counts[j]
            best = j
          }
          if (counts[j] > 0) {
            lo = Math.min(lo, mins[j])
            hi = Math.max(hi, maxs[j])
          }
        }
        out.push({ center: Math.round((start + end) / 2), start: lo, end: hi, length: maxCount, thickness: end - start + 1 })
        start = -1
      }
    }
    return out.sort((a, b) => b.length - a.length).slice(0, 8)
  }
  const horizontal = group(rowCounts, rowMin, rowMax, Math.max(20, Math.round(image.width * 0.35))).map((g) => ({ pixelY: g.center, startX: g.start, endX: g.end, length: g.length, thickness: g.thickness }))
  const vertical = group(colCounts, colMin, colMax, Math.max(20, Math.round(image.height * 0.35))).map((g) => ({ pixelX: g.center, startY: g.start, endY: g.end, length: g.length, thickness: g.thickness }))
  let plotBox = null
  if (horizontal.length >= 1 && vertical.length >= 1) {
    const xs = vertical.map((v) => v.pixelX)
    const ys = horizontal.map((h) => h.pixelY)
    const left = Math.min(...xs, ...horizontal.map((h) => h.startX))
    const right = Math.max(...xs, ...horizontal.map((h) => h.endX))
    const top = Math.min(...ys, ...vertical.map((v) => v.startY))
    const bottom = Math.max(...ys, ...vertical.map((v) => v.endY))
    plotBox = { x: left, y: top, width: right - left, height: bottom - top }
  }
  const warnings = []
  if (image.width < 320 || image.height < 240) warnings.push('Low-resolution image: pixel uncertainty will be large relative to the axis range.')
  if (image.format === 'jpeg') warnings.push('JPEG compression alters edge colors; use a generous tolerance and verify the overlay.')
  return {
    ok: true,
    image: { ...meta, width: image.width, height: image.height, format: image.format },
    background: toHex(background),
    dominantColors: colors,
    axisCandidates: { horizontal, vertical },
    plotBox,
    warnings,
    notes: [
      'Axis candidates are long contrasting rows/columns, not a calibration. Confirm them against the image.',
      'plotBox is a suggestion only; exclude legends and labels with roi.',
    ],
  }
}

/**
 * Extract one colored series from a single 2-D Cartesian panel.
 * @param {{width:number,height:number,data:Uint8Array,format:string}} image
 * @param {any} options
 */
export function extractRaster(image, options = {}) {
  const cal = normalizeCalibration(options.calibration)
  const color = parseColor(options.color)
  const tolerance = clamp(Number(options.tolerance ?? 45), 1, 255)
  const background = options.background ? parseColor(options.background) : detectBackground(image)
  const backgroundTolerance = clamp(Number(options.backgroundTolerance ?? 22), 0, 255)
  const roi = normalizeRoi(options.roi, image)
  const requestedMode = options.mode ?? 'auto'
  if (!['auto', 'line', 'markers'].includes(requestedMode)) throw Object.assign(new Error('mode must be "auto", "line" or "markers".'), { code: 'INVALID_MODE' })
  const minComponentPixels = Math.max(1, Math.round(Number(options.minComponentPixels ?? 4)))
  const maxPoints = Math.max(1, Math.min(20000, Math.round(Number(options.maxPoints ?? 5000))))
  const warnings = []
  if (image.width < 320 || image.height < 240) warnings.push('Low-resolution image: pixel uncertainty will be large relative to the axis range.')
  if (image.format === 'jpeg') warnings.push('JPEG compression alters edge colors; use a generous tolerance and verify the overlay.')
  if (colorDistance(color, background) < 35) warnings.push('Series color is close to the estimated background; increase color contrast or set background explicitly.')
  const { mask, weights, matches } = buildMask(image, { color, tolerance, background, backgroundTolerance, roi })
  let resolvedMode = requestedMode
  let components = null
  if (requestedMode === 'auto') {
    components = connectedComponents(mask, weights, roi.width, roi.height)
    const substantial = components.filter((c) => c.size >= minComponentPixels)
    const medianSize = median(substantial.map((c) => c.size))
    const medianCompactness = median(substantial.map((c) => c.compactness))
    resolvedMode = substantial.length >= 5 && medianSize <= 80 && medianCompactness >= 0.25 ? 'markers' : 'line'
    warnings.push(`Auto mode selected "${resolvedMode}" from ${substantial.length} components (median size ${medianSize || 0}px, median compactness ${medianCompactness.toFixed(2)}).`)
  }
  const points = []
  if (resolvedMode === 'markers') {
    if (!components) components = connectedComponents(mask, weights, roi.width, roi.height)
    for (const component of components) {
      if (component.size < minComponentPixels) continue
      const px = roi.x + component.cx
      const py = roi.y + component.cy
      const confidence = confidenceForMarker(component, roi)
      points.push(makePoint(cal, roi, px, py, component.spread, component.size, confidence))
    }
    points.sort((a, b) => a.pixelX - b.pixelX || a.pixelY - b.pixelY)
  } else {
    const maxColumnThickness = Math.max(12, Math.round(roi.height * 0.55))
    for (let x = 0; x < roi.width; x++) {
      let sumW = 0
      let sumY = 0
      let count = 0
      for (let y = 0; y < roi.height; y++) {
        const idx = y * roi.width + x
        if (!mask[idx]) continue
        const w = weights[idx] || 0.01
        sumW += w
        sumY += y * w
        count++
      }
      if (!count || count > maxColumnThickness) continue
      const meanY = sumY / sumW
      let variance = 0
      for (let y = 0; y < roi.height; y++) {
        const idx = y * roi.width + x
        if (!mask[idx]) continue
        const w = weights[idx] || 0.01
        variance += w * (y - meanY) * (y - meanY)
      }
      const spread = Math.sqrt(variance / sumW)
      const px = roi.x + x
      const py = roi.y + meanY
      points.push(makePoint(cal, roi, px, py, spread, count, confidenceForLine(count, spread)))
    }
    points.sort((a, b) => a.pixelX - b.pixelX)
  }
  let truncated = false
  if (points.length > maxPoints) {
    const step = points.length / maxPoints
    const kept = []
    for (let i = 0; i < maxPoints; i++) kept.push(points[Math.floor(i * step)])
    points.length = 0
    points.push(...kept)
    truncated = true
    warnings.push(`Output truncated from ${Math.round(points.length * step)} to ${maxPoints} points; narrow the ROI or raise maxPoints.`)
  }
  if (!points.length) warnings.push('No pixels matched. Check the series color, tolerance, background, and ROI; plot_inspect lists dominant colors.')
  if (points.some((p) => !p.inside)) warnings.push('Some extracted points fall outside the calibrated axis rectangle; check the three calibration points.')
  const lowShare = points.length ? points.filter((p) => p.confidence === 'low').length / points.length : 0
  if (lowShare > 0.35) warnings.push('Many points have low confidence (large pixel spread or tiny components). Review or correct them in the workbench.')
  if (matches === 0) warnings.push('No pixels in the ROI are within tolerance of the requested color.')
  const stats = summarize(points, roi, warnings)
  stats.matchedPixels = matches
  stats.truncated = truncated
  return {
    ok: true,
    mode: requestedMode,
    resolvedMode,
    algorithmVersion: ALGORITHM_VERSION,
    calibration: calibrationSummary(cal),
    options: { color: toHex(color), tolerance, background: toHex(background), backgroundTolerance, roi, minComponentPixels, maxPoints },
    stats,
    warnings,
    points,
  }
}

export function sha256(buffer) {
  return createHash('sha256').update(buffer).digest('hex')
}

function csvCell(value) {
  if (value === null || value === undefined) return ''
  const text = typeof value === 'number' ? (Number.isFinite(value) ? String(Number(value.toPrecision(12))) : '') : String(value)
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
}

export function toCsv(points) {
  const header = ['x', 'y', 'pixel_x', 'pixel_y', 'spread_px', 'uncertainty_x', 'uncertainty_y', 'confidence', 'component_pixels']
  const rows = points.map((p) => [p.x, p.y, p.pixelX, p.pixelY, p.spreadPx, p.uncertaintyX, p.uncertaintyY, p.confidence, p.componentPixels].map(csvCell).join(','))
  return [header.join(','), ...rows].join('\n') + '\n'
}

function escapeXml(value) {
  return String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
}

export function buildOverlaySvg(image, imageBuffer, result) {
  const mime = image.format === 'jpeg' ? 'image/jpeg' : 'image/png'
  const base64 = Buffer.from(imageBuffer).toString('base64')
  const cal = result.calibration
  const color = result.options.color
  const roi = result.options.roi
  const points = result.points.map((p) => `<circle cx="${p.pixelX.toFixed(2)}" cy="${p.pixelY.toFixed(2)}" r="2.2" fill="${color}" stroke="#ffffff" stroke-width="0.8" data-confidence="${p.confidence}"/>`).join('')
  const axes = [
    `<line x1="${cal.origin[0]}" y1="${cal.origin[1]}" x2="${cal.xPoint[0]}" y2="${cal.xPoint[1]}" stroke="#2563eb" stroke-width="1.5" stroke-dasharray="6 4"/>`,
    `<line x1="${cal.origin[0]}" y1="${cal.origin[1]}" x2="${cal.yPoint[0]}" y2="${cal.yPoint[1]}" stroke="#16a34a" stroke-width="1.5" stroke-dasharray="6 4"/>`,
    `<circle cx="${cal.origin[0]}" cy="${cal.origin[1]}" r="4" fill="none" stroke="#111827" stroke-width="1.5"/>`,
    `<circle cx="${cal.xPoint[0]}" cy="${cal.xPoint[1]}" r="4" fill="none" stroke="#2563eb" stroke-width="1.5"/>`,
    `<circle cx="${cal.yPoint[0]}" cy="${cal.yPoint[1]}" r="4" fill="none" stroke="#16a34a" stroke-width="1.5"/>`,
  ].join('')
  return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="${image.width}" height="${image.height}" viewBox="0 0 ${image.width} ${image.height}">\n<title>Plot digitizer overlay: ${escapeXml(result.stats.count)} extracted points</title>\n<image href="data:${mime};base64,${base64}" x="0" y="0" width="${image.width}" height="${image.height}"/>\n<rect x="${roi.x}" y="${roi.y}" width="${roi.width}" height="${roi.height}" fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="4 4"/>\n${axes}\n${points}\n</svg>\n`
}
