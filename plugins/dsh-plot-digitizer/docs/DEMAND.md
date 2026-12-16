# Demand and utility review

**Status:** independent subagent review completed on 2026-12-16. Verdict: **APPROVE (conditional), 7/10 utility and demand**. The conditions are listed below; this document records what was implemented and what remains unproven.

## Problem

Students and researchers often need the numeric values behind a published figure — for meta-analysis, baseline comparison, systematic review, lab reports, or reproducing an experiment — while the paper only publishes the image. Today the workaround is to eyeball values or leave DSH for a dedicated digitizer such as WebPlotDigitizer or Engauge.

## Who has the pain

Researchers and graduate students reading empirical papers, especially in ML/NLP and other empirical fields where figures carry the main comparison. The need recurs whenever a paper reports a curve instead of a table.

## Evidence

- The public [awesome-dsh-plugin](https://github.com/awesome-dsh-plugin/awesome-dsh-plugin) catalog was parsed locally: **15,841 entries** across 23 categories. Searches for `WebPlotDigitizer`, `Engauge`, `plot digitizer`, `chart reader`, `graph reader`, `axis calibration`, and `image to CSV` found **no obvious direct competitor**.
- This is a gap signal, **not** proof of demand. The category is validated by established external tools (WebPlotDigitizer, Engauge), not by the catalog search alone.
- Closest DSH plugins are adjacent, not substitutes:
  - `PerryLink/dsh-pdf-table` extracts tables from text-layer PDFs, not plotted curves.
  - `550AW/dsh-pdf-to-image` rasterizes PDF pages.
  - `Anionex/dsh-vision-toolkit` is model-dependent image Q&A/OCR, not calibrated numeric extraction.
  - `66-zhimeng/dsh-chart-lab`, `yasaxiwind/dsh-data-console`, `hherosoul/dsh-smart-charts`, `pordlm/py-academic-fig-skill` go **data → chart**, the opposite direction.
  - `field209/dsh-figgenie-paper-diagram` draws paper figures.

## Why this plugin instead of WebPlotDigitizer

It is **agent-native, scriptable, local-first, and reproducible inside DSH**: the same extraction can be requested by a tool call, rerun with a recorded image hash and calibration, and reviewed as CSV + JSON + overlay. It is not positioned as a full replacement for WebPlotDigitizer or Engauge; users who need interactive auto-detection, multi-panel handling, or complex axis types should use a dedicated digitizer.

## Independent review

The reviewer was a separate subagent with no implementation role. It examined the demand analysis and the closest existing plugins. Its verdict and strongest reasons:

> **Verdict: APPROVE (conditional) — 7/10 for utility and demand.** The pain is credible; the DSH-specific demand and accuracy claims are not yet proven.
>
> 1. Real recurring pain: recovering numeric series from published figures is an established research task.
> 2. The gap is plausible, but the evidence is weak: “15,841 entries, 0 hits” only shows no obvious DSH catalog match; the real incumbent is WebPlotDigitizer. Differentiate through scriptable extraction, local privacy, provenance, and reproducibility.
> 3. v1 is feasible if honestly scoped: single-panel, high-contrast plots with manual calibration; no LLM/network; human-in-the-loop verification is mandatory.

### Conditions and disposition

| Reviewer condition | Disposition |
| --- | --- |
| Rewrite the demand claim with the “no known competitor, not proof of demand” caveat and add a differentiation statement against WebPlotDigitizer. | Done in this document and the README. |
| Add a benchmark, uncertainty/confidence specification, and manual-correction workflow. | Done: `docs/BENCHMARK.md` (24 synthetic cases), confidence/uncertainty fields in CSV/JSON, and the workbench supports drag/add/delete/undo. |
| Publish explicit non-goals and failure modes in the plugin description. | Done in `locale/en.json`, `locale/zh.json`, and the README. |
| Accuracy gate on at least 20 **real paper plots** with ground truth; report MAE and failure rate. | **Not completed.** The current benchmark is 24 synthetic plots with exact ground truth. Real-paper validation with independently digitized ground truth remains future work and is called out in the README and benchmark. |
| Local-only workbench: no network/telemetry, no arbitrary filesystem access, safe path handling. | Done: the workbench is self-contained, uses the browser File API, and has no network calls; host tools read only the requested image and write under the requested output directory. |

## v0.1 scope

Single-panel 2-D Cartesian plots; PNG/JPEG; linear or log10 axes; one solid-color line or marker series per extraction; manual calibration and ROI; manual correction in the workbench; CSV + JSON provenance + overlay SVG.

## Non-goals and failure modes

Multi-panel figures, 3-D, polar/ternary, heatmaps, gradients, stacked or overlapping series, error-bar-only series, automatic axis detection, and automatic legend removal are out of scope. JPEG compression, anti-aliasing, thick lines, low resolution, and step discontinuities can bias extracted values; the plugin surfaces warnings and per-point uncertainty and requires the user to verify the overlay. Real-paper accuracy is not yet independently validated.

## Validation plan

1. Synthetic benchmark: `npm run benchmark` (24 cases, exact ground truth).
2. Unit/integration tests: `npm test` (calibration, line/marker extraction, log axes, JPEG, ROI, host tools, workbench syntax).
3. Next: independently digitize at least 20 in-scope real paper figures and report median MAE, failure rate, and failure categories; narrow scope if the gate is not met.
