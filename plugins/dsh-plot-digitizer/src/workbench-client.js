(() => {
  'use strict'
  const $ = (id) => document.getElementById(id)
  const canvas = $('canvas')
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  const state = {
    file: null,
    bytes: null,
    hash: null,
    imageData: null,
    width: 0,
    height: 0,
    mode: 'origin',
    calibration: { origin: null, xPoint: null, yPoint: null },
    color: '#d62728',
    tolerance: 45,
    background: null,
    roi: null,
    points: [],
    warnings: [],
    stats: null,
    resolvedMode: null,
    selected: -1,
    undo: [],
    drag: null,
    roiDrag: null,
  }

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v))
  const fmt = (v, digits = 6) => (v === null || v === undefined || !Number.isFinite(Number(v)) ? '—' : Number(v).toPrecision(digits).replace(/\.?0+$/, ''))
  const median = (arr) => {
    if (!arr.length) return 0
    const s = [...arr].sort((a, b) => a - b)
    const m = Math.floor(s.length / 2)
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
  }
  const hexToRgb = (hex) => {
    let h = String(hex || '').trim().replace(/^#/, '')
    if (h.length === 3) h = h.split('').map((c) => c + c).join('')
    if (!/^[0-9a-fA-F]{6}$/.test(h)) return null
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]
  }
  const rgbToHex = (rgb) => '#' + rgb.map((v) => clamp(Math.round(v), 0, 255).toString(16).padStart(2, '0')).join('')
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
  const pixelAt = (x, y) => {
    const ix = clamp(Math.round(x), 0, state.width - 1)
    const iy = clamp(Math.round(y), 0, state.height - 1)
    const i = (iy * state.width + ix) * 4
    return [state.imageData.data[i], state.imageData.data[i + 1], state.imageData.data[i + 2]]
  }
  const sha256 = async (buffer) => {
    try {
      const digest = await crypto.subtle.digest('SHA-256', buffer)
      return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('')
    } catch {
      return null
    }
  }
  const detectBackground = () => {
    const buckets = new Map()
    const band = Math.max(1, Math.round(Math.min(state.width, state.height) * 0.015))
    const add = (x, y) => {
      const rgb = pixelAt(x, y)
      const key = ((rgb[0] >> 4) << 8) | ((rgb[1] >> 4) << 4) | (rgb[2] >> 4)
      const b = buckets.get(key) || { r: 0, g: 0, b: 0, n: 0 }
      b.r += rgb[0]; b.g += rgb[1]; b.b += rgb[2]; b.n++
      buckets.set(key, b)
    }
    for (let y = 0; y < state.height; y++) for (let d = 0; d < band; d++) { add(d, y); add(state.width - 1 - d, y) }
    for (let x = 0; x < state.width; x++) for (let d = 0; d < band; d++) { add(x, d); add(x, state.height - 1 - d) }
    let best = null
    for (const b of buckets.values()) if (!best || b.n > best.n) best = b
    return best ? [Math.round(best.r / best.n), Math.round(best.g / best.n), Math.round(best.b / best.n)] : [255, 255, 255]
  }
  const dominantColors = () => {
    const buckets = new Map()
    const data = state.imageData.data
    for (let i = 0; i < data.length; i += 4) {
      if (data[i + 3] < 16) continue
      const key = ((data[i] >> 4) << 8) | ((data[i + 1] >> 4) << 4) | (data[i + 2] >> 4)
      const b = buckets.get(key) || { r: 0, g: 0, b: 0, n: 0 }
      b.r += data[i]; b.g += data[i + 1]; b.b += data[i + 2]; b.n++
      buckets.set(key, b)
    }
    return [...buckets.values()].sort((a, b) => b.n - a.n).slice(0, 10).map((b) => ({ hex: rgbToHex([b.r / b.n, b.g / b.n, b.b / b.n]), n: b.n }))
  }
  const getCalibration = () => {
    const xScale = $('xScale').value === 'log' ? 'log' : 'linear'
    const yScale = $('yScale').value === 'log' ? 'log' : 'linear'
    const num = (id) => Number($(id).value)
    return {
      origin: state.calibration.origin,
      xPoint: state.calibration.xPoint,
      yPoint: state.calibration.yPoint,
      xOrigin: num('xOrigin'), xValue: num('xPointValue'),
      yOrigin: num('yOrigin'), yValue: num('yPointValue'),
      xScale, yScale,
    }
  }
  const validateCalibration = (cal) => {
    if (!cal.origin || !cal.xPoint || !cal.yPoint) throw new Error('Pick the origin, x-axis point, and y-axis point on the image first.')
    if (![cal.xOrigin, cal.xValue, cal.yOrigin, cal.yValue].every(Number.isFinite)) throw new Error('Enter finite numeric values for both axes.')
    if (cal.xValue === cal.xOrigin || cal.yValue === cal.yOrigin) throw new Error('The two values on each axis must differ.')
    if (cal.xScale === 'log' && (cal.xOrigin <= 0 || cal.xValue <= 0)) throw new Error('Logarithmic x axes need positive values.')
    if (cal.yScale === 'log' && (cal.yOrigin <= 0 || cal.yValue <= 0)) throw new Error('Logarithmic y axes need positive values.')
    const vx = [cal.xPoint[0] - cal.origin[0], cal.xPoint[1] - cal.origin[1]]
    const vy = [cal.yPoint[0] - cal.origin[0], cal.yPoint[1] - cal.origin[1]]
    const det = vx[0] * vy[1] - vx[1] * vy[0]
    if (Math.abs(det) < 1e-9) throw new Error('Calibration points are collinear; choose distinct points.')
    return { ...cal, vectorX: vx, vectorY: vy, determinant: det }
  }
  const pixelToData = (cal, px, py) => {
    const rx = px - cal.origin[0]
    const ry = py - cal.origin[1]
    const u = (rx * cal.vectorY[1] - ry * cal.vectorY[0]) / cal.determinant
    const v = (cal.vectorX[0] * ry - cal.vectorX[1] * rx) / cal.determinant
    const inv = (ratio, origin, target, scale) => scale === 'log' ? origin * Math.pow(target / origin, ratio) : origin + ratio * (target - origin)
    return { x: inv(u, cal.xOrigin, cal.xValue, cal.xScale), y: inv(v, cal.yOrigin, cal.yValue, cal.yScale), inside: u >= -0.02 && u <= 1.02 && v >= -0.02 && v <= 1.02 }
  }
  const pixelSpreadToData = (cal, px, py, spread) => {
    if (!(spread > 0)) return { x: 0, y: 0 }
    const c = pixelToData(cal, px, py)
    return {
      x: Math.max(Math.abs(pixelToData(cal, px + spread, py).x - c.x), Math.abs(pixelToData(cal, px - spread, py).x - c.x)),
      y: Math.max(Math.abs(pixelToData(cal, px, py + spread).y - c.y), Math.abs(pixelToData(cal, px, py - spread).y - c.y)),
    }
  }
  const makePoint = (cal, px, py, spread, componentPixels, confidence) => {
    const d = pixelToData(cal, px, py)
    const u = pixelSpreadToData(cal, px, py, spread)
    return { x: d.x, y: d.y, pixelX: px, pixelY: py, spreadPx: spread, uncertaintyX: u.x, uncertaintyY: u.y, confidence, componentPixels, inside: d.inside }
  }
  const recomputePoint = (cal, p) => {
    const d = pixelToData(cal, p.pixelX, p.pixelY)
    p.x = d.x; p.y = d.y; p.inside = d.inside
  }

  const draw = () => {
    if (!state.imageData) return
    ctx.putImageData(state.imageData, 0, 0)
    if (state.roi) {
      ctx.save()
      ctx.setLineDash([5, 4])
      ctx.strokeStyle = '#f59e0b'
      ctx.lineWidth = 1.5
      ctx.strokeRect(state.roi.x, state.roi.y, state.roi.width, state.roi.height)
      ctx.restore()
    }
    const cal = state.calibration
    const drawAxis = (a, b, color) => {
      if (!a || !b) return
      ctx.save()
      ctx.setLineDash([7, 4])
      ctx.strokeStyle = color
      ctx.lineWidth = 1.5
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke()
      ctx.setLineDash([])
      ctx.beginPath(); ctx.arc(a[0], a[1], 4, 0, Math.PI * 2); ctx.stroke()
      ctx.beginPath(); ctx.arc(b[0], b[1], 4, 0, Math.PI * 2); ctx.stroke()
      ctx.restore()
    }
    drawAxis(cal.origin, cal.xPoint, '#2563eb')
    drawAxis(cal.origin, cal.yPoint, '#16a34a')
    const color = hexToRgb(state.color) || [214, 39, 40]
    for (let i = 0; i < state.points.length; i++) {
      const p = state.points[i]
      ctx.save()
      ctx.beginPath()
      ctx.arc(p.pixelX, p.pixelY, i === state.selected ? 4.5 : 2.4, 0, Math.PI * 2)
      ctx.fillStyle = `rgb(${color[0]},${color[1]},${color[2]})`
      ctx.fill()
      ctx.lineWidth = i === state.selected ? 2 : 0.9
      ctx.strokeStyle = i === state.selected ? '#111827' : '#ffffff'
      ctx.stroke()
      ctx.restore()
    }
  }

  const eventPixel = (event) => {
    const rect = canvas.getBoundingClientRect()
    return {
      x: clamp((event.clientX - rect.left) * state.width / rect.width, 0, state.width - 1),
      y: clamp((event.clientY - rect.top) * state.height / rect.height, 0, state.height - 1),
    }
  }
  const nearestPoint = (px, py, radius = 9) => {
    let best = -1
    let bestD = radius * radius
    for (let i = 0; i < state.points.length; i++) {
      const p = state.points[i]
      const d = (p.pixelX - px) ** 2 + (p.pixelY - py) ** 2
      if (d <= bestD) { bestD = d; best = i }
    }
    return best
  }
  const pushUndo = () => {
    state.undo.push(JSON.stringify(state.points))
    if (state.undo.length > 80) state.undo.shift()
  }
  const recomputeStats = () => {
    const confidence = { high: 0, medium: 0, low: 0, manual: 0 }
    for (const p of state.points) confidence[p.confidence] = (confidence[p.confidence] || 0) + 1
    const spreads = state.points.map((p) => p.spreadPx).filter(Number.isFinite)
    state.stats = {
      ...(state.stats || {}),
      count: state.points.length,
      confidence,
      medianSpreadPx: spreads.length ? median(spreads) : null,
      lowConfidenceShare: state.points.length ? (confidence.low || 0) / state.points.length : 0,
      outsideCalibratedRange: state.points.filter((p) => !p.inside).length,
    }
  }
  const renderStats = () => {
    const s = state.stats
    if (!s) { $('stats').innerHTML = '<span class="muted">No extraction yet.</span>'; return }
    const c = s.confidence || {}
    $('stats').innerHTML = `<strong>${s.count}</strong> points · mode <code>${state.resolvedMode || '—'}</code> · high ${c.high || 0} / medium ${c.medium || 0} / low ${c.low || 0}${c.manual ? ` / manual ${c.manual}` : ''} · median spread ${fmt(s.medianSpreadPx, 3)} px`
    const warnings = state.warnings || []
    $('warnings').innerHTML = warnings.length ? '<ul>' + warnings.map((w) => `<li>${w.replace(/[<>&]/g, (ch) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;' }[ch]))}</li>`).join('') + '</ul>' : '<span class="muted">No warnings.</span>'
  }
  const renderTable = () => {
    const body = $('pointBody')
    const limit = Math.min(state.points.length, 2000)
    let html = ''
    for (let i = 0; i < limit; i++) {
      const p = state.points[i]
      html += `<tr data-index="${i}" class="${i === state.selected ? 'selected' : ''}"><td>${i + 1}</td><td>${fmt(p.x, 8)}</td><td>${fmt(p.y, 8)}</td><td>${fmt(p.pixelX, 6)}, ${fmt(p.pixelY, 6)}</td><td>${p.confidence}</td></tr>`
    }
    body.innerHTML = html
    $('tableNote').textContent = state.points.length > limit ? `Showing first ${limit} of ${state.points.length} points. Export includes all.` : ''
    for (const row of body.querySelectorAll('tr')) row.addEventListener('click', () => { state.selected = Number(row.dataset.index); draw(); renderTable() })
    $('exportCsv').disabled = !state.points.length
    $('exportJson').disabled = !state.points.length
    $('deletePoint').disabled = state.selected < 0
  }
  const setHint = (text) => { $('hint').textContent = text }
  const setMode = (mode, hint) => {
    state.mode = mode
    for (const id of ['pickOrigin', 'pickX', 'pickY', 'pickColor', 'pickBackground', 'drawRoi', 'addPoint', 'editPoints']) $(id).classList.toggle('active', false)
    const map = { origin: 'pickOrigin', xPoint: 'pickX', yPoint: 'pickY', series: 'pickColor', background: 'pickBackground', roi: 'drawRoi', add: 'addPoint', edit: 'editPoints' }
    if (map[mode]) $(map[mode]).classList.add('active')
    setHint(hint || '')
  }
  const updateCalibrationLabels = () => {
    const c = state.calibration
    $('originPixel').textContent = c.origin ? `${fmt(c.origin[0], 6)}, ${fmt(c.origin[1], 6)}` : 'not picked'
    $('xPixel').textContent = c.xPoint ? `${fmt(c.xPoint[0], 6)}, ${fmt(c.xPoint[1], 6)}` : 'not picked'
    $('yPixel').textContent = c.yPoint ? `${fmt(c.yPoint[0], 6)}, ${fmt(c.yPoint[1], 6)}` : 'not picked'
  }
  const renderSwatches = () => {
    const wrap = $('swatches')
    wrap.innerHTML = ''
    for (const c of dominantColors()) {
      const b = document.createElement('button')
      b.type = 'button'
      b.className = 'swatch'
      b.style.background = c.hex
      b.title = `${c.hex} · ${(c.n / (state.width * state.height) * 100).toFixed(1)}%`
      b.setAttribute('aria-label', `Use color ${c.hex}`)
      b.addEventListener('click', () => { state.color = c.hex; $('color').value = c.hex; draw() })
      wrap.appendChild(b)
    }
  }

  const runExtract = () => {
    if (!state.imageData) { setHint('Load a PNG or JPEG first.'); return }
    let cal
    try { cal = validateCalibration(getCalibration()) } catch (e) { setHint(e.message); return }
    const color = hexToRgb(state.color)
    if (!color) { setHint('Enter a valid hex color.'); return }
    const background = state.background || detectBackground()
    const tolerance = clamp(Number(state.tolerance) || 45, 1, 255)
    const backgroundTolerance = 22
    const roi = state.roi || { x: 0, y: 0, width: state.width, height: state.height }
    const requestedMode = $('mode').value
    const warnings = []
    if (state.width < 320 || state.height < 240) warnings.push('Low-resolution image: pixel uncertainty will be large relative to the axis range.')
    if (state.file && /jpe?g/i.test(state.file.type || state.file.name)) warnings.push('JPEG compression alters edge colors; use a generous tolerance and verify the overlay.')
    if (distance(color, background) < 35) warnings.push('Series color is close to the estimated background; increase color contrast or pick a different background.')
    const mask = new Uint8Array(roi.width * roi.height)
    const weights = new Float32Array(roi.width * roi.height)
    let matches = 0
    for (let y = 0; y < roi.height; y++) {
      for (let x = 0; x < roi.width; x++) {
        const rgb = pixelAt(roi.x + x, roi.y + y)
        if (distance(rgb, background) <= backgroundTolerance) continue
        const d = distance(rgb, color)
        if (d > tolerance) continue
        mask[y * roi.width + x] = 1
        weights[y * roi.width + x] = 1 - d / (tolerance + 1)
        matches++
      }
    }
    const components = () => {
      const seen = new Uint8Array(mask.length)
      const stack = new Int32Array(mask.length)
      const out = []
      for (let start = 0; start < mask.length; start++) {
        if (!mask[start] || seen[start]) continue
        let top = 0
        stack[top++] = start
        seen[start] = 1
        let size = 0, sumX = 0, sumY = 0, sumW = 0, sumXX = 0, sumYY = 0, minX = roi.width, maxX = -1, minY = roi.height, maxY = -1
        while (top) {
          const idx = stack[--top]
          const x = idx % roi.width
          const y = (idx - x) / roi.width
          const w = weights[idx] || 0.01
          size++; sumX += x * w; sumY += y * w; sumW += w; sumXX += x * x * w; sumYY += y * y * w
          if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue
            const nx = x + dx, ny = y + dy
            if (nx < 0 || ny < 0 || nx >= roi.width || ny >= roi.height) continue
            const ni = ny * roi.width + nx
            if (mask[ni] && !seen[ni]) { seen[ni] = 1; stack[top++] = ni }
          }
        }
        const cx = sumX / sumW, cy = sumY / sumW
        const spread = Math.sqrt(Math.max(0, sumXX / sumW - cx * cx) + Math.max(0, sumYY / sumW - cy * cy))
        out.push({ size, cx, cy, spread, compactness: size / ((maxX - minX + 1) * (maxY - minY + 1)) })
      }
      return out
    }
    let resolvedMode = requestedMode
    let comps = null
    if (requestedMode === 'auto') {
      comps = components()
      const substantial = comps.filter((c) => c.size >= 4)
      const ms = median(substantial.map((c) => c.size))
      const mc = median(substantial.map((c) => c.compactness))
      resolvedMode = substantial.length >= 5 && ms <= 80 && mc >= 0.25 ? 'markers' : 'line'
      warnings.push(`Auto mode selected "${resolvedMode}" from ${substantial.length} components (median size ${ms || 0}px, median compactness ${mc.toFixed(2)}).`)
    }
    let points = []
    if (resolvedMode === 'markers') {
      if (!comps) comps = components()
      for (const c of comps) {
        if (c.size < 4) continue
        const confidence = c.size >= 8 && c.compactness >= 0.35 && c.spread <= Math.max(3, Math.min(roi.width, roi.height) * 0.25) ? 'high' : c.size >= 4 ? 'medium' : 'low'
        points.push(makePoint(cal, roi.x + c.cx, roi.y + c.cy, c.spread, c.size, confidence))
      }
      points.sort((a, b) => a.pixelX - b.pixelX || a.pixelY - b.pixelY)
    } else {
      const maxThickness = Math.max(12, Math.round(roi.height * 0.55))
      for (let x = 0; x < roi.width; x++) {
        let sumW = 0, sumY = 0, count = 0
        for (let y = 0; y < roi.height; y++) { const idx = y * roi.width + x; if (mask[idx]) { const w = weights[idx] || 0.01; sumW += w; sumY += y * w; count++ } }
        if (!count || count > maxThickness) continue
        const meanY = sumY / sumW
        let variance = 0
        for (let y = 0; y < roi.height; y++) { const idx = y * roi.width + x; if (mask[idx]) { const w = weights[idx] || 0.01; variance += w * (y - meanY) * (y - meanY) } }
        const spread = Math.sqrt(variance / sumW)
        const confidence = count >= 2 && spread <= 2.5 ? 'high' : count >= 1 && spread <= 6 ? 'medium' : 'low'
        points.push(makePoint(cal, roi.x + x, roi.y + meanY, spread, count, confidence))
      }
      points.sort((a, b) => a.pixelX - b.pixelX)
    }
    if (points.length > 5000) {
      const step = points.length / 5000
      const kept = []
      for (let i = 0; i < 5000; i++) kept.push(points[Math.floor(i * step)])
      points = kept
      warnings.push('Output truncated to 5000 points; narrow the ROI or use the host tool with a higher maxPoints.')
    }
    if (!points.length) warnings.push('No pixels matched. Check the series color, tolerance, background, and ROI; the swatches list dominant colors.')
    if (points.some((p) => !p.inside)) warnings.push('Some extracted points fall outside the calibrated axis rectangle; check the three calibration points.')
    const lowShare = points.length ? points.filter((p) => p.confidence === 'low').length / points.length : 0
    if (lowShare > 0.35) warnings.push('Many points have low confidence (large pixel spread or tiny components). Review or correct them.')
    state.points = points
    state.warnings = warnings
    state.resolvedMode = resolvedMode
    state.selected = -1
    state.undo = []
    state.stats = { count: points.length, matchedPixels: matches, roi }
    recomputeStats()
    draw(); renderStats(); renderTable()
    setMode('edit', points.length ? 'Extraction finished. Drag a point to correct it, or use “Add point”.' : 'No points extracted. Adjust color, tolerance, or ROI and try again.')
  }

  const exportCsv = () => {
    const header = ['x', 'y', 'pixel_x', 'pixel_y', 'spread_px', 'uncertainty_x', 'uncertainty_y', 'confidence', 'component_pixels']
    const cell = (v) => {
      if (v === null || v === undefined) return ''
      const s = typeof v === 'number' ? (Number.isFinite(v) ? String(Number(v.toPrecision(12))) : '') : String(v)
      return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
    }
    const rows = state.points.map((p) => [p.x, p.y, p.pixelX, p.pixelY, p.spreadPx, p.uncertaintyX, p.uncertaintyY, p.confidence, p.componentPixels].map(cell).join(','))
    download('plot-series.csv', [header.join(','), ...rows].join('\n') + '\n', 'text/csv;charset=utf-8')
  }
  const exportJson = () => {
    let cal = null
    try { cal = getCalibration() } catch {}
    const payload = {
      schemaVersion: 1,
      tool: 'dsh-plot-digitizer',
      algorithmVersion: '1.0.0',
      createdAt: new Date().toISOString(),
      image: { name: state.file ? state.file.name : null, sha256: state.hash, width: state.width, height: state.height },
      calibration: cal,
      options: { color: state.color, tolerance: state.tolerance, background: state.background ? rgbToHex(state.background) : null, roi: state.roi || { x: 0, y: 0, width: state.width, height: state.height }, mode: state.resolvedMode, manualEdits: state.points.some((p) => p.confidence === 'manual') },
      stats: state.stats,
      warnings: state.warnings,
      points: state.points,
    }
    download('plot-series.json', JSON.stringify(payload, null, 2) + '\n', 'application/json')
  }
  const download = (name, text, mime) => {
    const blob = new Blob([text], { type: mime })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  $('file').addEventListener('change', async (event) => {
    const file = event.target.files && event.target.files[0]
    if (!file) return
    if (!/image\/(png|jpeg)/i.test(file.type) && !/\.(png|jpe?g)$/i.test(file.name)) { setHint('Choose a PNG or JPEG image.'); return }
    try {
      const buffer = await file.arrayBuffer()
      const url = URL.createObjectURL(file)
      const img = new Image()
      img.onload = () => {
        URL.revokeObjectURL(url)
        state.file = file; state.bytes = buffer; state.hash = null
        state.width = img.naturalWidth; state.height = img.naturalHeight
        canvas.width = state.width; canvas.height = state.height
        const off = document.createElement('canvas'); off.width = state.width; off.height = state.height
        const octx = off.getContext('2d', { willReadFrequently: true }); octx.drawImage(img, 0, 0)
        state.imageData = octx.getImageData(0, 0, state.width, state.height)
        state.calibration = { origin: null, xPoint: null, yPoint: null }
        state.roi = null; state.background = null; state.points = []; state.warnings = []; state.stats = null; state.resolvedMode = null; state.selected = -1; state.undo = []
        sha256(buffer).then((h) => { state.hash = h })
        renderSwatches(); updateCalibrationLabels(); draw(); renderStats(); renderTable()
        setMode('origin', `Loaded ${state.width} × ${state.height}. Pick the origin (bottom-left of the plot axes).`)
      }
      img.onerror = () => { URL.revokeObjectURL(url); setHint('Could not decode this image. Try a PNG or JPEG.') }
      img.src = url
    } catch (e) { setHint('Could not read the file: ' + e.message) }
  })

  $('pickOrigin').addEventListener('click', () => setMode('origin', 'Click the origin: the intersection of the x and y axes.'))
  $('pickX').addEventListener('click', () => setMode('xPoint', 'Click a known point on the x axis (usually the right end).'))
  $('pickY').addEventListener('click', () => setMode('yPoint', 'Click a known point on the y axis (usually the top end).'))
  $('pickColor').addEventListener('click', () => setMode('series', 'Click the series in the image to sample its color.'))
  $('pickBackground').addEventListener('click', () => setMode('background', 'Click the plot background to exclude it.'))
  $('drawRoi').addEventListener('click', () => setMode('roi', 'Drag a rectangle around the plot area, excluding legends and labels.'))
  $('addPoint').addEventListener('click', () => setMode('add', 'Click the image to add a manual point.'))
  $('editPoints').addEventListener('click', () => setMode('edit', 'Drag a point to correct it; click a row in the table to select it.'))
  $('extract').addEventListener('click', runExtract)
  $('exportCsv').addEventListener('click', exportCsv)
  $('exportJson').addEventListener('click', exportJson)
  $('deletePoint').addEventListener('click', () => {
    if (state.selected < 0) return
    pushUndo(); state.points.splice(state.selected, 1); state.selected = -1; recomputeStats(); draw(); renderStats(); renderTable()
  })
  $('undo').addEventListener('click', () => {
    if (!state.undo.length) return
    state.points = JSON.parse(state.undo.pop()); state.selected = -1; recomputeStats(); draw(); renderStats(); renderTable()
  })
  $('fullRoi').addEventListener('click', () => {
    state.roi = null; for (const id of ['roiX', 'roiY', 'roiW', 'roiH']) $(id).value = ''; draw()
  })
  $('applyRoi').addEventListener('click', () => {
    if (!state.imageData) return
    const x = Number($('roiX').value), y = Number($('roiY').value), w = Number($('roiW').value), h = Number($('roiH').value)
    if (![x, y, w, h].every(Number.isFinite) || w <= 0 || h <= 0) { setHint('ROI needs finite x, y, width, height with positive size.'); return }
    const x0 = clamp(Math.round(x), 0, state.width - 1), y0 = clamp(Math.round(y), 0, state.height - 1)
    state.roi = { x: x0, y: y0, width: clamp(Math.round(x + w), x0 + 1, state.width) - x0, height: clamp(Math.round(y + h), y0 + 1, state.height) - y0 }
    draw(); setHint('ROI applied.')
  })
  $('color').addEventListener('input', (e) => { state.color = e.target.value; draw() })
  $('tolerance').addEventListener('input', (e) => { state.tolerance = Number(e.target.value); $('toleranceValue').textContent = String(state.tolerance) })
  $('mode').addEventListener('change', () => { setHint('Mode changed. Run extraction again to apply it.') })
  for (const id of ['xOrigin', 'xPointValue', 'yOrigin', 'yPointValue', 'xScale', 'yScale']) $(id).addEventListener('change', () => { if (state.points.length) setHint('Calibration changed. Run extraction again to refresh data coordinates.') })

  canvas.addEventListener('mousedown', (event) => {
    if (!state.imageData) return
    const p = eventPixel(event)
    if (state.mode === 'roi') { state.roiDrag = { x0: p.x, y0: p.y }; state.roi = { x: p.x, y: p.y, width: 1, height: 1 }; draw(); return }
    if (state.mode === 'edit') {
      const idx = nearestPoint(p.x, p.y)
      if (idx >= 0) { state.selected = idx; state.drag = { index: idx }; pushUndo(); draw(); renderTable() }
      else { state.selected = -1; draw(); renderTable() }
      return
    }
    if (state.mode === 'add') {
      pushUndo()
      const cal = validateCalibration(getCalibration())
      const point = makePoint(cal, p.x, p.y, 0, 1, 'manual')
      state.points.push(point); state.selected = state.points.length - 1
      recomputeStats(); draw(); renderStats(); renderTable(); setHint('Manual point added. Drag it to adjust, or click again to add another.')
      return
    }
    if (state.mode === 'origin') state.calibration.origin = [p.x, p.y]
    else if (state.mode === 'xPoint') state.calibration.xPoint = [p.x, p.y]
    else if (state.mode === 'yPoint') state.calibration.yPoint = [p.x, p.y]
    else if (state.mode === 'series') {
      const rgb = [0, 0, 0]
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const c = pixelAt(p.x + dx, p.y + dy); rgb[0] += c[0]; rgb[1] += c[1]; rgb[2] += c[2] }
      state.color = rgbToHex(rgb.map((v) => v / 9)); $('color').value = state.color
    } else if (state.mode === 'background') state.background = pixelAt(p.x, p.y)
    updateCalibrationLabels(); draw()
    if (state.mode !== 'series' && state.mode !== 'background') setMode('edit', 'Calibration point set. Pick the next point or run extraction.')
  })
  canvas.addEventListener('mousemove', (event) => {
    if (!state.imageData) return
    const p = eventPixel(event)
    if (state.roiDrag) {
      const x = Math.min(state.roiDrag.x0, p.x), y = Math.min(state.roiDrag.y0, p.y)
      state.roi = { x: Math.round(x), y: Math.round(y), width: Math.max(1, Math.round(Math.abs(p.x - state.roiDrag.x0))), height: Math.max(1, Math.round(Math.abs(p.y - state.roiDrag.y0))) }
      draw(); return
    }
    if (state.drag) {
      const point = state.points[state.drag.index]
      point.pixelX = p.x; point.pixelY = p.y
      try { recomputePoint(validateCalibration(getCalibration()), point) } catch {}
      draw()
    }
  })
  window.addEventListener('mouseup', () => {
    if (state.roiDrag) {
      state.roiDrag = null
      $('roiX').value = state.roi.x; $('roiY').value = state.roi.y; $('roiW').value = state.roi.width; $('roiH').value = state.roi.height
      setMode('edit', 'ROI drawn. Run extraction to apply it.')
    }
    if (state.drag) { state.drag = null; recomputeStats(); renderStats(); renderTable() }
  })
  window.addEventListener('keydown', (event) => {
    const tag = (event.target && event.target.tagName) || ''
    if (/INPUT|TEXTAREA|SELECT/.test(tag)) return
    if ((event.key === 'Delete' || event.key === 'Backspace') && state.selected >= 0) { event.preventDefault(); $('deletePoint').click() }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') { event.preventDefault(); $('undo').click() }
    if (event.key === 'Escape') setMode('edit', '')
  })
  setMode('origin', 'Load a PNG or JPEG plot to begin. Everything stays in this browser tab.')
})()
