/**
 * Affine axis calibration for a single 2-D Cartesian panel.
 *
 * The caller supplies three pixel positions (origin, a point on the x axis,
 * and a point on the y axis) and the data values at those points. The two
 * axis vectors need not be perfectly horizontal/vertical, which lets the same
 * model handle slightly skewed scans. The transform is invertible unless the
 * three points are collinear.
 */

function fail(message, code = 'INVALID_CALIBRATION') {
  throw Object.assign(new Error(message), { code })
}

function point(value, name) {
  if (!Array.isArray(value) || value.length !== 2 || !value.every((n) => typeof n === 'number' && Number.isFinite(n))) {
    fail(`${name} must be a [pixelX, pixelY] pair of finite numbers.`)
  }
  return [value[0], value[1]]
}

function finite(value, name) {
  if (typeof value !== 'number' || !Number.isFinite(value)) fail(`${name} must be a finite number.`)
  return value
}

function scaleName(value) {
  if (value === undefined || value === null) return 'linear'
  if (value !== 'linear' && value !== 'log' && value !== 'log10') fail(`Scale must be "linear" or "log".`)
  return value === 'log10' ? 'log' : value
}

function forward(value, origin, target, scale) {
  if (scale === 'log') {
    if (value <= 0 || origin <= 0 || target <= 0) fail('Logarithmic axes require strictly positive origin and point values.')
    return Math.log10(value / origin) / Math.log10(target / origin)
  }
  return (value - origin) / (target - origin)
}

function inverse(ratio, origin, target, scale) {
  if (scale === 'log') return origin * Math.pow(target / origin, ratio)
  return origin + ratio * (target - origin)
}

/** @param {any} input */
export function normalizeCalibration(input) {
  if (!input || typeof input !== 'object') fail('calibration is required.')
  const origin = point(input.origin, 'calibration.origin')
  const xPoint = point(input.xPoint, 'calibration.xPoint')
  const yPoint = point(input.yPoint, 'calibration.yPoint')
  const xScale = scaleName(input.xScale)
  const yScale = scaleName(input.yScale)
  const xOrigin = finite(input.xOrigin ?? (xScale === 'log' ? 1 : 0), 'calibration.xOrigin')
  const yOrigin = finite(input.yOrigin ?? (yScale === 'log' ? 1 : 0), 'calibration.yOrigin')
  const xValue = finite(input.xValue, 'calibration.xValue')
  const yValue = finite(input.yValue, 'calibration.yValue')
  if (xValue === xOrigin) fail('calibration.xValue must differ from the x origin value.')
  if (yValue === yOrigin) fail('calibration.yValue must differ from the y origin value.')
  if (xScale === 'log' && (xOrigin <= 0 || xValue <= 0)) fail('Logarithmic x axes require positive values.')
  if (yScale === 'log' && (yOrigin <= 0 || yValue <= 0)) fail('Logarithmic y axes require positive values.')
  const vx = [xPoint[0] - origin[0], xPoint[1] - origin[1]]
  const vy = [yPoint[0] - origin[0], yPoint[1] - origin[1]]
  const det = vx[0] * vy[1] - vx[1] * vy[0]
  if (Math.abs(det) < 1e-9) fail('Calibration points are collinear; choose distinct origin, x-axis and y-axis points.')
  if (Math.hypot(vx[0], vx[1]) < 2 || Math.hypot(vy[0], vy[1]) < 2) fail('Calibration axis points are too close to the origin.')
  return {
    origin,
    xPoint,
    yPoint,
    xOrigin,
    yOrigin,
    xValue,
    yValue,
    xScale,
    yScale,
    vectorX: vx,
    vectorY: vy,
    determinant: det,
  }
}

/** Convert a pixel position to data coordinates. @param {ReturnType<typeof normalizeCalibration>} cal */
export function pixelToData(cal, px, py) {
  const rx = px - cal.origin[0]
  const ry = py - cal.origin[1]
  const u = ((rx * cal.vectorY[1] - ry * cal.vectorY[0]) / cal.determinant) || 0
  const v = ((cal.vectorX[0] * ry - cal.vectorX[1] * rx) / cal.determinant) || 0
  return {
    x: inverse(u, cal.xOrigin, cal.xValue, cal.xScale),
    y: inverse(v, cal.yOrigin, cal.yValue, cal.yScale),
    u,
    v,
    inside: u >= -0.02 && u <= 1.02 && v >= -0.02 && v <= 1.02,
  }
}

/** Convert data coordinates back to a pixel position. @param {ReturnType<typeof normalizeCalibration>} cal */
export function dataToPixel(cal, x, y) {
  const u = forward(x, cal.xOrigin, cal.xValue, cal.xScale)
  const v = forward(y, cal.yOrigin, cal.yValue, cal.yScale)
  return [cal.origin[0] + u * cal.vectorX[0] + v * cal.vectorY[0], cal.origin[1] + u * cal.vectorX[1] + v * cal.vectorY[1]]
}

/** Approximate data-space uncertainty for a pixel-space spread. */
export function pixelSpreadToData(cal, px, py, spreadPx) {
  if (!(spreadPx > 0)) return { x: 0, y: 0 }
  const center = pixelToData(cal, px, py)
  const dx = Math.max(
    Math.abs(pixelToData(cal, px + spreadPx, py).x - center.x),
    Math.abs(pixelToData(cal, px - spreadPx, py).x - center.x),
  )
  const dy = Math.max(
    Math.abs(pixelToData(cal, px, py + spreadPx).y - center.y),
    Math.abs(pixelToData(cal, px, py - spreadPx).y - center.y),
  )
  return { x: dx, y: dy }
}

export function calibrationSummary(cal) {
  return {
    origin: cal.origin,
    xPoint: cal.xPoint,
    yPoint: cal.yPoint,
    xOrigin: cal.xOrigin,
    yOrigin: cal.yOrigin,
    xValue: cal.xValue,
    yValue: cal.yValue,
    xScale: cal.xScale,
    yScale: cal.yScale,
  }
}
