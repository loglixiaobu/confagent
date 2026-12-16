# dsh-plot-digitizer

**Agent-native local plot digitization for DeepSeek Harness.** Calibrate the axes on a paper figure, extract one colored series, correct individual points, and export CSV with reproducible provenance.

![Plot digitizer workbench](examples/workbench-screenshot.png)

- **No model calls, no uploads, no telemetry.** Pixel analysis runs locally in the DSH Host or in the self-contained workbench page.
- **Built for the last mile.** The workbench lets you click the origin and one point on each axis, sample the series color, preview the extraction, drag or add points, and export the corrected series.
- **Provenance is part of the output.** Every extraction writes CSV, a JSON record (image SHA-256, calibration, ROI, color, tolerance, per-point pixel spread and uncertainty), and an overlay SVG.

> **Positioning.** This is not a replacement for WebPlotDigitizer or Engauge. It is an agent-native, scriptable, local-first digitizer for the common case where you already have a single-panel PNG/JPEG figure and want the numbers plus a reviewable trail inside DSH. The main incumbent is still WebPlotDigitizer; choose this when you want the extraction to stay in your DSH session and be reproducible from a tool call.

## Install

From the community market, install the **Plot digitizer** entry once it is listed. For a local checkout, add the `plugins/dsh-plot-digitizer` directory through **Plugins → Add plugin** or install the release tarball:

```sh
dsh plugin --profile desktop add https://github.com/loglixiaobu/confagent/releases/download/v0.1.0/dsh-plot-digitizer-0.1.0.tgz
```

The bundle declares `dsh.bundle.patch` and targets DSH `>=0.2.0-rc.1 <0.4.0-0`; it was developed against DSH `0.3.0-rc.2`.

## Quick start

### 1. Generate the local workbench

Ask the agent to run `plot_workbench`. It writes `plot-digitizer-workbench.html` in the current workspace. Open that file in a browser — it is self-contained and makes no network requests.

1. Load a PNG or JPEG paper figure.
2. Click **Pick origin**, **Pick x-axis point**, and **Pick y-axis point**; enter the data values at those points. Choose linear or log10 for each axis.
3. Sample the series color from the image or pick a swatch, set a tolerance, and optionally drag an ROI that excludes legends and labels.
4. Press **Extract series**. Review the overlay, warnings, confidence column, and per-point uncertainty.
5. Correct the result: drag a point in **Edit points**, click **Add point** to fill a gap, or select a table row and press Delete. **Undo** is available.
6. Export CSV or JSON. The JSON includes the image SHA-256, calibration, color, tolerance, ROI, algorithm version, warnings, and per-point uncertainty.

### 2. Ask the agent to extract directly

`plot_inspect` returns dimensions, dominant colors, background, and likely axis rows/columns. Pass three calibration pixels and a color to `plot_extract`:

```json
{
  "image": "figures/fig3.png",
  "color": "#d62728",
  "calibration": {
    "origin": [80, 520],
    "xPoint": [720, 520],
    "yPoint": [80, 80],
    "xOrigin": 0,
    "xValue": 10,
    "yOrigin": 0,
    "yValue": 100,
    "xScale": "linear",
    "yScale": "linear"
  },
  "roi": { "x": 80, "y": 80, "width": 641, "height": 441 },
  "tolerance": 45,
  "mode": "auto"
}
```

`origin` is the data origin (usually the bottom-left corner of the axes). `xPoint` and `yPoint` are any two known pixels on the x and y axes; `xValue`/`yValue` are the data values at those pixels. The transform is affine, so slightly skewed scans still work. For a log axis, set `xScale`/`yScale` to `"log"` and supply positive origin and point values (defaults: `1` and `10`-style positive values; e.g. `yOrigin: 0.1, yValue: 1000`).

## Tools

| Tool | What it does |
| --- | --- |
| `plot_inspect` | Read-only image inspection: dimensions, SHA-256, dominant colors, estimated background, long contrasting rows/columns that may be axes, and a suggested plot box. It does not guess calibration. |
| `plot_extract` | Deterministic extraction of one colored series. Writes `<stem>-series.csv`, `<stem>-series.json`, and `<stem>-overlay.svg` under `plot-digitizer-output` by default. |
| `plot_workbench` | Writes the self-contained HTML workbench for manual calibration, preview, point correction, and export. |

### Modes

- `auto` (default): uses connected components to choose `markers` for compact blobs, otherwise `line`.
- `line`: for each image column, computes the weighted centroid of matching pixels and reports its vertical spread.
- `markers`: connected-component centroids, filtered by `minComponentPixels`.

### Confidence and uncertainty

Each point carries `confidence` (`high`, `medium`, `low`, or `manual`), `spreadPx`, `uncertaintyX`, `uncertaintyY`, and `componentPixels`. Line points are `high` when at least two pixels match and their weighted vertical spread is at most 2.5 px; marker points are `high` when the component is at least 8 px, reasonably compact, and not elongated. Low-confidence points are flagged in `warnings`; always inspect the overlay before using the numbers.

## Scope and known limits

**In scope (v0.1):** single-panel 2-D Cartesian plots; PNG and JPEG; linear or log10 axes; one solid-color line or marker series per extraction; manual calibration and ROI; manual correction in the workbench.

**Out of scope:** multi-panel figures, 3-D plots, polar/ternary plots, heatmaps and gradients, stacked or overlapping series, error-bar-only series, automatic axis detection, and automatic legend removal. JPEG compression shifts edge colors; use a wider tolerance and verify the overlay. Anti-aliased or very thick lines can bias the centroid; narrow the ROI or correct points manually. A step discontinuity naturally produces a large per-point error at the jump even when the rest of the series is accurate.

**Accuracy evidence.** The repository contains a 24-case synthetic benchmark with exact ground truth (`docs/BENCHMARK.md`). Current run: median MAE **0.0318%** of the y-axis range, mean **0.0337%**, worst per-case MAE **0.1087%**, failure rate **0%** (failure = MAE > 2% or zero points). The worst single-point error is at a step discontinuity. **Real-paper validation with independently digitized ground truth has not been completed**; treat this as a v0.1 benchmark and verify outputs. See `docs/DEMAND.md` for the demand review and its caveats.

## Privacy and safety

- No network calls, telemetry, or model requests are made by the plugin.
- Images are read only from the path you pass. Outputs are written only under the requested output directory (default: `<workspace>/plot-digitizer-output`).
- The workbench runs entirely in the browser tab; files are read with the browser File API and exports are generated locally.
- The plugin never edits the source image.

## Development

```sh
npm install
npm run build       # bundles lib/index.js and embeds the workbench HTML
npm test            # node --test tests/*.test.mjs
npm run benchmark   # regenerates docs/BENCHMARK.md and docs/benchmark-results.json
npm pack            # builds dsh-plot-digitizer-0.1.0.tgz
```

Source layout:

- `src/calibrate.js` — affine pixel/data calibration, linear and log10.
- `src/image.js` — PNG/JPEG decoding and synthetic drawing helpers.
- `src/color.js` — color parsing, dominant colors, background estimation.
- `src/extract.js` — masks, line/marker extraction, confidence, CSV/JSON/SVG builders.
- `src/index.js` — DSH Host tools `plot_inspect`, `plot_extract`, `plot_workbench`.
- `src/workbench-client.js` + `src/workbench-template.html` — local-only browser workbench.
- `scripts/benchmark.mjs` — reproducible synthetic accuracy benchmark.

## 中文简介

**dsh-plot-digitizer** 是 DeepSeek Harness 的本地论文曲线图取数插件。它把单幅二维坐标图（PNG/JPEG，线性或 log10 轴）中的一条彩色曲线或标记点提取为 CSV 数据，并同时生成带来源信息的 JSON 和叠加预览 SVG。

- 在 DSH 里运行 `plot_workbench`，打开生成的 `plot-digitizer-workbench.html`，依次点选原点、x 轴点、y 轴点，输入对应数值，取色后即可提取；可拖动、添加、删除数据点后导出。
- 也可以直接让 agent 调用 `plot_inspect` 和 `plot_extract`。
- 所有计算在本地完成，不联网、不调用模型、不上传图片。
- 仅支持单面板二维笛卡尔图；多面板、极坐标、热力图、堆叠/重叠曲线、误差棒、自动坐标轴识别不在 v0.1 范围内。使用前请核对叠加预览。
- 24 个合成基准图的中位 MAE 为 y 轴范围的 0.0318%，最差单图 MAE 0.1087%；**尚未完成真实论文图的独立真值验证**，请把结果当作 v0.1 证据并人工核对。

## License

MIT © 2026 loglixiaobu. See [LICENSE](LICENSE).
