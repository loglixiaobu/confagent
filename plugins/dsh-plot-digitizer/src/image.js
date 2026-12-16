import { PNG } from 'pngjs'
import jpeg from 'jpeg-js'

/** @typedef {{ width: number, height: number, data: Uint8Array, format: 'png' | 'jpeg' }} RasterImage */

export function sniffFormat(buffer) {
  if (buffer.length >= 8 && buffer[0] === 0x89 && buffer[1] === 0x50 && buffer[2] === 0x4e && buffer[3] === 0x47) return 'png'
  if (buffer.length >= 3 && buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) return 'jpeg'
  return null
}

/**
 * Decode a PNG or JPEG image into RGBA pixels. WebP/PDF/SVG are deliberately
 * not accepted: the first release is limited to raster plots that can be
 * decoded deterministically without native binaries.
 * @param {Uint8Array | Buffer} input
 * @returns {RasterImage}
 */
export function decodeImage(input) {
  const buffer = Buffer.isBuffer(input) ? input : Buffer.from(input)
  const format = sniffFormat(buffer)
  if (format === 'png') {
    const png = PNG.sync.read(buffer)
    return { width: png.width, height: png.height, data: new Uint8Array(png.data), format }
  }
  if (format === 'jpeg') {
    const decoded = jpeg.decode(buffer, { useTArray: true, formatAsRGBA: true, maxMemoryUsageInMB: 512 })
    return { width: decoded.width, height: decoded.height, data: new Uint8Array(decoded.data), format }
  }
  throw Object.assign(new Error('Unsupported image format. Use a PNG or JPEG file.'), { code: 'UNSUPPORTED_IMAGE' })
}

/** @param {RasterImage} image */
export function encodePng(image) {
  const png = new PNG({ width: image.width, height: image.height })
  png.data = Buffer.from(image.data.buffer, image.data.byteOffset, image.data.byteLength)
  return PNG.sync.write(png)
}

/** @param {RasterImage} image @param {number} [quality] */
export function encodeJpeg(image, quality = 88) {
  return Buffer.from(jpeg.encode({ data: Buffer.from(image.data.buffer, image.data.byteOffset, image.data.byteLength), width: image.width, height: image.height }, quality).data)
}

/** @param {RasterImage} image @param {number} x @param {number} y */
export function pixelAt(image, x, y) {
  const ix = Math.max(0, Math.min(image.width - 1, Math.round(x)))
  const iy = Math.max(0, Math.min(image.height - 1, Math.round(y)))
  const i = (iy * image.width + ix) * 4
  return [image.data[i], image.data[i + 1], image.data[i + 2], image.data[i + 3]]
}

export function createRaster(width, height, rgba = [255, 255, 255, 255]) {
  const data = new Uint8Array(width * height * 4)
  for (let i = 0; i < data.length; i += 4) {
    data[i] = rgba[0]
    data[i + 1] = rgba[1]
    data[i + 2] = rgba[2]
    data[i + 3] = rgba[3]
  }
  return { width, height, data, format: 'png' }
}

/** @param {RasterImage} image @param {number} x @param {number} y @param {[number, number, number, number]} rgba */
export function setPixel(image, x, y, rgba) {
  const ix = Math.round(x)
  const iy = Math.round(y)
  if (ix < 0 || iy < 0 || ix >= image.width || iy >= image.height) return
  const i = (iy * image.width + ix) * 4
  image.data[i] = rgba[0]
  image.data[i + 1] = rgba[1]
  image.data[i + 2] = rgba[2]
  image.data[i + 3] = rgba[3] ?? 255
}

/** Draw a soft-edged line by stamping a small antialiased disc along the segment. */
export function drawLine(image, x0, y0, x1, y1, rgba, width = 2) {
  if (![x0, y0, x1, y1].every(Number.isFinite)) return
  const dx = x1 - x0
  const dy = y1 - y0
  const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) * 2))
  if (!Number.isFinite(steps)) return
  const r = Math.max(0.5, width / 2)
  for (let s = 0; s <= steps; s++) {
    const x = x0 + (dx * s) / steps
    const y = y0 + (dy * s) / steps
    const xMin = Math.floor(x - r - 1)
    const xMax = Math.ceil(x + r + 1)
    const yMin = Math.floor(y - r - 1)
    const yMax = Math.ceil(y + r + 1)
    for (let py = yMin; py <= yMax; py++) {
      for (let px = xMin; px <= xMax; px++) {
        if (px < 0 || py < 0 || px >= image.width || py >= image.height) continue
        const d = Math.hypot(px - x, py - y)
        const coverage = Math.max(0, Math.min(1, r + 0.5 - d))
        if (coverage <= 0) continue
        const i = (py * image.width + px) * 4
        const a = (rgba[3] ?? 255) / 255
        const alpha = coverage * a
        image.data[i] = Math.round(image.data[i] * (1 - alpha) + rgba[0] * alpha)
        image.data[i + 1] = Math.round(image.data[i + 1] * (1 - alpha) + rgba[1] * alpha)
        image.data[i + 2] = Math.round(image.data[i + 2] * (1 - alpha) + rgba[2] * alpha)
        image.data[i + 3] = Math.max(image.data[i + 3], Math.round(255 * alpha))
      }
    }
  }
}

/** @param {RasterImage} image @param {number} cx @param {number} cy @param {number} radius @param {[number, number, number, number]} rgba */
export function drawDisc(image, cx, cy, radius, rgba) {
  if (![cx, cy, radius].every(Number.isFinite)) return
  const xMin = Math.floor(cx - radius - 1)
  const xMax = Math.ceil(cx + radius + 1)
  const yMin = Math.floor(cy - radius - 1)
  const yMax = Math.ceil(cy + radius + 1)
  for (let y = yMin; y <= yMax; y++) {
    for (let x = xMin; x <= xMax; x++) {
      const d = Math.hypot(x - cx, y - cy)
      const coverage = Math.max(0, Math.min(1, radius + 0.5 - d))
      if (coverage <= 0) continue
      const i = (y * image.width + x) * 4
      const a = (rgba[3] ?? 255) / 255
      const alpha = coverage * a
      image.data[i] = Math.round(image.data[i] * (1 - alpha) + rgba[0] * alpha)
      image.data[i + 1] = Math.round(image.data[i + 1] * (1 - alpha) + rgba[1] * alpha)
      image.data[i + 2] = Math.round(image.data[i + 2] * (1 - alpha) + rgba[2] * alpha)
      image.data[i + 3] = Math.max(image.data[i + 3], Math.round(255 * alpha))
    }
  }
}
