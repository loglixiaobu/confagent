import { chromium } from 'playwright-core'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import { readFile, writeFile } from 'node:fs/promises'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const browser = await chromium.launch({ executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true })
const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } })
const errors = []
page.on('pageerror', (e) => errors.push(String(e)))
await page.goto('file:///' + resolve(root, 'examples/plot-digitizer-workbench.html').replace(/\\/g, '/'))
await page.setInputFiles('#file', resolve(root, 'examples/demo-plot.png'))
await page.waitForFunction(() => document.querySelector('#hint')?.textContent.includes('Loaded 900'))
const box = await page.locator('#canvas').boundingBox()
const clickPixel = async (px, py) => {
  await page.mouse.click(box.x + (px / 900) * box.width, box.y + (py / 620) * box.height)
}
await page.click('#pickOrigin'); await clickPixel(90, 540)
await page.click('#pickX'); await clickPixel(820, 540)
await page.click('#pickY'); await clickPixel(90, 70)
await page.fill('#xOrigin', '0'); await page.fill('#xPointValue', '10'); await page.fill('#yOrigin', '0'); await page.fill('#yPointValue', '100')
await page.locator('#color').evaluate((el) => { el.value = '#d62728'; el.dispatchEvent(new Event('input', { bubbles: true })) })
await page.selectOption('#mode', 'line')
await page.click('#extract')
await page.waitForFunction(() => document.querySelectorAll('#pointBody tr').length > 100, null, { timeout: 20000 })
const stats = await page.locator('#stats').innerText()
const rows = await page.locator('#pointBody tr').count()
const warnings = await page.locator('#warnings').innerText()
const downloadPromise = page.waitForEvent('download')
await page.click('#exportCsv')
const download = await downloadPromise
const csvPath = await download.path()
const csv = await readFile(csvPath, 'utf8')
await page.screenshot({ path: resolve(root, 'examples/workbench-screenshot.png'), fullPage: true })
await browser.close()
console.log(JSON.stringify({ stats, rows, warnings, csvLines: csv.split('\n').length, csvHeader: csv.split('\n')[0], pageErrors: errors }, null, 2))
if (errors.length) process.exitCode = 1
if (rows < 100 || !/^x,y,pixel_x/.test(csv)) process.exitCode = 1
