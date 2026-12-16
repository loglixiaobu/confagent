import { mkdir, writeFile } from 'node:fs/promises'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createRaster, drawDisc, drawLine, encodePng } from '../src/image.js'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const W = 900
const H = 620
const image = createRaster(W, H)
const axis = [40, 40, 40, 255]
const red = [214, 39, 40, 255]
const blue = [31, 119, 180, 255]
const green = [44, 160, 44, 255]
drawLine(image, 90, 540, 820, 540, axis, 2.2)
drawLine(image, 90, 540, 90, 70, axis, 2.2)
for (let i = 0; i <= 10; i++) {
  const x = 90 + i * 73
  drawLine(image, x, 540, x, 532, axis, 1.2)
  const y = 540 - i * 47
  drawLine(image, 90, y, 98, y, axis, 1.2)
}
// A known red curve: y = 8 + 8.2x, x in [0, 10], y in [0, 100].
for (let i = 0; i <= 1200; i++) {
  const x = i / 120
  const y = 8 + 8.2 * x
  const px = 90 + (x / 10) * 730
  const py = 540 - (y / 100) * 470
  drawDisc(image, px, py, 1.55, red)
}
// A second blue series and a green series, so the demo shows why color selection matters.
for (let i = 0; i <= 1200; i++) {
  const x = i / 120
  const y = 88 - 6.2 * x
  const px = 90 + (x / 10) * 730
  const py = 540 - (y / 100) * 470
  drawDisc(image, px, py, 1.55, blue)
}
for (let i = 0; i <= 1200; i++) {
  const x = i / 120
  const y = 50 + 28 * Math.sin(x * 0.8)
  const px = 90 + (x / 10) * 730
  const py = 540 - (y / 100) * 470
  drawDisc(image, px, py, 1.55, green)
}
await mkdir(resolve(root, 'examples'), { recursive: true })
await writeFile(resolve(root, 'examples/demo-plot.png'), encodePng(image))
console.log('wrote examples/demo-plot.png')
