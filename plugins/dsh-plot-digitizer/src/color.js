/** @param {string} value */
export function parseColor(value) {
  if (typeof value !== 'string') throw Object.assign(new Error('Color must be a hex string such as #d62728.'), { code: 'INVALID_COLOR' })
  let hex = value.trim().replace(/^#/, '')
  if (hex.length === 3) hex = hex.split('').map((c) => c + c).join('')
  if (!/^[0-9a-fA-F]{6}$/.test(hex)) throw Object.assign(new Error(`Invalid hex color: ${value}`), { code: 'INVALID_COLOR' })
  return [parseInt(hex.slice(0, 2), 16), parseInt(hex.slice(2, 4), 16), parseInt(hex.slice(4, 6), 16)]
}

/** @param {number[]} rgb */
export function toHex(rgb) {
  return '#' + rgb.slice(0, 3).map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('')
}

/** @param {number[]} a @param {number[]} b */
export function colorDistance(a, b) {
  const dr = a[0] - b[0]
  const dg = a[1] - b[1]
  const db = a[2] - b[2]
  return Math.sqrt(dr * dr + dg * dg + db * db)
}

/** Perceptual-ish weighted distance used only for confidence, not masking. */
export function perceivedDistance(a, b) {
  const dr = a[0] - b[0]
  const dg = a[1] - b[1]
  const db = a[2] - b[2]
  return Math.sqrt(2 * dr * dr + 4 * dg * dg + 3 * db * db) / 3
}

/** @param {number[]} rgb */
export function luminance(rgb) {
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/**
 * Quantize to 4 bits per channel and return the most frequent opaque colors.
 * This is intentionally simple and deterministic; it is a picker aid, not a
 * segmentation model.
 * @param {{width:number,height:number,data:Uint8Array}} image
 * @param {{limit?:number, ignoreNearWhite?:boolean, ignoreNearBlack?:boolean}} [options]
 */
export function dominantColors(image, options = {}) {
  const limit = Math.max(1, Math.min(32, options.limit ?? 8))
  const ignoreNearWhite = options.ignoreNearWhite ?? false
  const ignoreNearBlack = options.ignoreNearBlack ?? false
  const buckets = new Map()
  let opaque = 0
  for (let i = 0; i < image.data.length; i += 4) {
    if (image.data[i + 3] < 16) continue
    const r = image.data[i]
    const g = image.data[i + 1]
    const b = image.data[i + 2]
    const lum = luminance([r, g, b])
    if (ignoreNearWhite && lum > 245) continue
    if (ignoreNearBlack && lum < 18) continue
    opaque++
    const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4)
    let bucket = buckets.get(key)
    if (!bucket) {
      bucket = { r: 0, g: 0, b: 0, count: 0 }
      buckets.set(key, bucket)
    }
    bucket.r += r
    bucket.g += g
    bucket.b += b
    bucket.count++
  }
  return [...buckets.values()]
    .sort((a, b) => b.count - a.count)
    .slice(0, limit)
    .map((b) => ({ hex: toHex([b.r / b.count, b.g / b.count, b.b / b.count]), rgb: [Math.round(b.r / b.count), Math.round(b.g / b.count), Math.round(b.b / b.count)], share: opaque ? b.count / opaque : 0 }))
}

/**
 * Estimate the background from the image border. The mode of quantized border
 * colors is robust to axis lines and labels that touch an edge.
 * @param {{width:number,height:number,data:Uint8Array}} image
 */
export function detectBackground(image) {
  const buckets = new Map()
  const band = Math.max(1, Math.round(Math.min(image.width, image.height) * 0.015))
  const add = (x, y) => {
    const i = (y * image.width + x) * 4
    if (image.data[i + 3] < 16) return
    const r = image.data[i]
    const g = image.data[i + 1]
    const b = image.data[i + 2]
    const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4)
    let bucket = buckets.get(key)
    if (!bucket) {
      bucket = { r: 0, g: 0, b: 0, count: 0 }
      buckets.set(key, bucket)
    }
    bucket.r += r
    bucket.g += g
    bucket.b += b
    bucket.count++
  }
  for (let y = 0; y < image.height; y++) {
    for (let d = 0; d < band; d++) {
      add(d, y)
      add(image.width - 1 - d, y)
    }
  }
  for (let x = 0; x < image.width; x++) {
    for (let d = 0; d < band; d++) {
      add(x, d)
      add(x, image.height - 1 - d)
    }
  }
  let best = null
  for (const bucket of buckets.values()) if (!best || bucket.count > best.count) best = bucket
  if (!best) return [255, 255, 255]
  return [Math.round(best.r / best.count), Math.round(best.g / best.count), Math.round(best.b / best.count)]
}
