"""Build the ABE 598 final report and the final scorecard: results -> filled HTML -> PDF via headless Edge.

    uv run --no-sync python reports/final/build.py            # HTML, PDF and results/scorecard.md
    uv run --no-sync python reports/final/build.py --no-pdf   # HTML and scorecard only

Every number in the report and in results/scorecard.md is read from a results file at build time:
    results/model_v1.json, selector_eval.json, real_data_summary.json, verification_eval.json,
    b1_idle_retime.json, closed_loop_summary.md and closed_loop_table.csv, boom_control_eval.md,
    speed_control_eval.md, forecast_eval.json, hybrid_eval.md, app_check.json (written by
    experiments/report_screenshots.py), test_suite.json, e2e_check.json, closed_loop_spray.json,
    closed_loop_summary_2026-10-18.md (the first evaluation), verification_summary.md, config/spec.yaml, the files read by late_extensions.py,
    Docs/ai_usage_log.md, Docs/decisions.md, experiments/figures/*.png
A missing input stops the build. Typed numbers are limited to SHOT_FEEDBACK below and to facts quoted from
the decision log in template.html (0.14 pp renderer check, 87 % to 8 % drift of D10, milestone dates).
Placeholders in template.html use {{name}}. Captions use "Table #key." / "Figure #key." and prose uses
@tab:key / @fig:key; numbers are assigned in document order. Citations are written [R:key,key]; the
reference list is numbered in order of first citation, and an unknown or uncited key stops the build.
The PDF is printed twice: the second time with the page numbers of the contents list filled in.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
FIG_SRC = [ROOT / "experiments" / "figures"]
FIG_DST = HERE / "figures"
SCORECARD_MD = RESULTS / "scorecard.md"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
MAX_W = 1600
MAX_W_APP = 2400                 # app screenshots: about 340 dpi across the text width
PDF_LIMIT_MB = 12
JPEG_THRESHOLD = 700 * 1024      # PNGs still larger than this after resizing become JPEG

# Per-card reader timing re-measured on 2026-10-19 (same protocol as results/verification_eval.json:
# 30 renderer test cards, warm-up, min of 3 calls, B1 on CPU).
B1_IDLE_RETIME: dict = {}     # filled in build() by idle_retime()

# ----------------------------------------------------------------------------- typed constants (with sources)
# Read off experiments/figures/app_feedback_tab.png ("What feedback changed"), the same run as
# screenshot_setup_run in app_check.json; app_section() stops if the KPI of that run disagrees.
SHOT_FEEDBACK = {"changed": 3, "n": 40, "met_with": 33, "met_without": 33}
SUITE: dict = {}              # filled in build() from results/test_suite.json


# ----------------------------------------------------------------------------- helpers
def load_json(name: str) -> dict:
    p = RESULTS / name
    if not p.exists():
        raise SystemExit(f"results/{name} is required")
    return json.loads(p.read_text(encoding="utf-8"))


def read_md(name: str) -> str:
    p = RESULTS / name
    if not p.exists():
        raise SystemExit(f"results/{name} is required")
    return p.read_text(encoding="utf-8")


def idle_retime() -> dict:
    """results/b1_idle_retime.json -> {"cpu", "load", "b0", "b1", "b1_single"}."""
    d = load_json("b1_idle_retime.json")
    return {"cpu": d["cpu"], "load": d.get("cpu_load_note", ""), "b0": d["min_of_3"]["b0"], "b1": d["min_of_3"]["b1"],
            "b1_single": d.get("single_call", {}).get("b1")}


def suite_text() -> str:
    return (f'{SUITE["passed"]} passed and {SUITE["skipped"]} skipped on {day(SUITE["date"])} '
            f'({html.escape(SUITE["machine"])}; the test functions expand to these cases through parametrization)')


def day(iso: str) -> str:
    """'2026-11-30' -> 'November 30, 2026'."""
    return date.fromisoformat(iso).strftime("%B %d, %Y").replace(" 0", " ")


def f(x, n=2):
    return f"{x:.{n}f}"


def pct(x, n=1):
    return f"{100 * x:.{n}f}"


def sgn(x, n=1):
    return f"{x:+.{n}f}"


STATUS_LABEL = {"met": "met", "missed": "missed", "partial": "partial", "blocked": "blocked",
                "neg": "done-negative", "incon": "inconclusive, not adopted", "pos": "positive, opt-in",
                "app": "adopted in the app only", "noeval": "built, not evaluated"}


def status(kind: str, text: str | None = None) -> str:
    return f'<span class="st {kind}">{text or STATUS_LABEL[kind]}</span>'


# ----------------------------------------------------------------------------- markdown tables
def md_tables(md: str) -> list[tuple[list[str], list[list[str]]]]:
    lines, i, out = md.splitlines(), 0, []
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            hdr = [c.strip() for c in ln.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append((hdr, rows))
            continue
        i += 1
    return out


def dicts(t) -> list[dict]:
    hdr, rows = t
    return [dict(zip(hdr, r)) for r in rows]


def pick(rows: list[dict], **kw) -> dict:
    for r in rows:
        if all(r.get(k.replace("__", " ")) == v for k, v in kw.items()):
            return r
    raise SystemExit(f"row not found: {kw}")


def section(md: str, start: str, end: str | None = None) -> str:
    if start not in md:
        raise SystemExit(f"section {start!r} not found")
    s = md.split(start, 1)[1]
    return s.split(end, 1)[0] if end and end in s else s


def _cell(c: str) -> str:
    c = html.escape(c).replace("&gt;=", "&ge;").replace("&lt;=", "&le;").replace("+-", "&plusmn;")
    c = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", c)
    c = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", c)
    c = re.sub(r"`([^`]+)`", r"<code>\1</code>", c)
    c = c.replace("C_req", "<i>C</i><sub>req</sub>").replace("pp^2", "pp<sup>2</sup>")
    return re.sub(r"(?<![\w.])-(?=\d)", "&minus;", c)


def md_table_html(hdr, rows, num_from=None, widths=None, cls="") -> str:
    th = "".join(f'<th{" class=\"num\"" if num_from is not None and j >= num_from else ""}'
                 f'{f" style=\"width:{widths[j]}%\"" if widths else ""}>{_cell(h)}</th>' for j, h in enumerate(hdr))
    body = "".join("<tr>" + "".join(f'<td{" class=\"num\"" if num_from is not None and j >= num_from else ""}>{_cell(c)}</td>'
                                    for j, c in enumerate(r)) + "</tr>" for r in rows)
    cls = f"{cls} keep".strip() if len(rows) <= 18 else cls
    return f'<table{f" class=\"{cls}\"" if cls else ""}><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def lo_hi(s: str) -> tuple[float, float, float]:
    """'+4.1% [+2.8, +5.5]' -> (4.1, 2.8, 5.5)."""
    m = re.match(r"\s*([+-]?[\d.]+)\s*%?\s*\[\s*([+-]?[\d.]+)\s*,\s*([+-]?[\d.]+)\s*\]", s.replace(" %", "%"))
    if not m:
        raise SystemExit(f"cannot parse CI from {s!r}")
    return tuple(float(g) for g in m.groups())  # type: ignore[return-value]


def ci_pp(s: str) -> str:
    """'-0.0287 [-0.0362, -0.0206]' (fraction) -> '-2.9 pp [-3.6, -2.1]'."""
    v, lo, hi = lo_hi(s)
    return f"{100 * v:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def ci_r(s: str, n: int = 2) -> str:
    """'-2.5927 [-3.0943, -2.1093]' -> '-2.59 [-3.09, -2.11]'."""
    v, lo, hi = lo_hi(s)
    return f"{v:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]"


# ----------------------------------------------------------------------------- figures
APP_FIGS = ("field_overview", "field_dashboard", "field_replay", "feedback_tab", "section_detail", "compare",
            "nozzle_lab")


def prep_figures() -> dict[str, str]:
    from PIL import Image
    FIG_DST.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    seen: dict[str, Path] = {}
    for d in FIG_SRC:
        if d.is_dir():
            for p in sorted(d.glob("*.png")):
                seen.setdefault(p.stem, p)
    used = {"sim_trends", "model_parity", "wsp_examples", "b0_parity", "selector_tradeoff"}
    app = {f"app_{k}" for k in APP_FIGS}

    def save(im, name):
        max_w = MAX_W_APP if name in app else MAX_W
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        if im.mode not in ("RGB", "RGBA", "L", "P"):
            im = im.convert("RGB")
        dst = FIG_DST / f"{name}.png"
        (FIG_DST / f"{name}.jpg").unlink(missing_ok=True)
        im.save(dst, optimize=True)
        out[name] = f"figures/{dst.name}"
        if dst.stat().st_size > JPEG_THRESHOLD:
            jpg = FIG_DST / f"{name}.jpg"
            im.convert("RGB").save(jpg, quality=90, subsampling=0, optimize=True)
            dst.unlink()
            out[name] = f"figures/{jpg.name}"

    for stem in sorted(used | app):
        if stem in seen:
            save(Image.open(seen[stem]), stem)
    crops = {                                  # derived crops (box in source pixels)
        "closed_loop_volume_drift": ("closed_loop_volume_drift", (0, 48, 1040, 396)),   # top row: learned model
        "forecast_eval": ("forecast_eval", (786, 0, 1885, 494)),             # the two difference panels
        "slow_loop_residuals": ("slow_loop_spray", (0, 48, 1290, 392)),       # top row: learned model
        "bias_trace": ("bias_trace_spray", (0, 0, 812, 702)),                # left panel: learned model
        "b1_parity": ("b1_parity_left", (0, 0, 660, 600)),                   # parity panel only
    }
    for stem, (name, box) in crops.items():
        if stem in seen:
            save(Image.open(seen[stem]).convert("RGB").crop(box), name)
    if "app_feedback_tab" in seen:             # top charts and the text, without the drift chart between them
        im = Image.open(seen["app_feedback_tab"]).convert("RGB")
        a, b = (im.crop((0, round(y0 * im.height), im.width, round(y1 * im.height))) for y0, y1 in ((0, 0.225), (0.4925, 0.7275)))
        two = Image.new("RGB", (im.width, a.height + b.height))
        two.paste(a, (0, 0))
        two.paste(b, (0, a.height))
        save(two, "app_feedback_tab")
    if "app_compare" in seen:                  # settings line and first two charts, over the first six table columns
        im = Image.open(seen["app_compare"]).convert("RGB")
        a, b = im.crop((0, 0, 2736, 440)), im.crop((0, 470, 2540, 830))
        b = b.resize((a.width, round(b.height * a.width / b.width)), Image.LANCZOS)
        two = Image.new("RGB", (a.width, a.height + b.height), im.getpixel((2, 2)))
        two.paste(a, (0, 0))
        two.paste(b, (0, a.height))
        save(two, "app_compare")
    if "app_nozzle_lab" in seen:               # summary tiles and the spray animation
        im = Image.open(seen["app_nozzle_lab"]).convert("RGB")
        save(im.crop((0, 0, im.width, round(0.516 * im.height))), "app_nozzle_lab")
    if "closed_loop_met" in seen:              # five panels of the top row on two lines, y axis repeated
        im = Image.open(seen["closed_loop_met"]).convert("RGB")
        a, axis, b = (im.crop(x) for x in ((0, 46, 1190, 382), (0, 46, 74, 382), (1238, 46, 1950, 382)))
        two = Image.new("RGB", (a.width, a.height + b.height + 12), "white")
        two.paste(a, (0, 0))
        x0 = (a.width - axis.width - b.width) // 2
        two.paste(axis, (x0, a.height + 12))
        two.paste(b, (x0 + axis.width, a.height + 12))
        save(two, "closed_loop_met_spray")
    return out


# ----------------------------------------------------------------------------- model / dataset
def model_parts() -> dict:
    d = load_json("model_v1.json")
    if d is None:
        raise SystemExit("results/model_v1.json is required")
    sp = d["splits"]
    names = [("random", "Random 80/20"), ("U_gt_5", "Wind &gt; 5 m/s withheld"),
             ("family_3D", "3D family withheld"), ("hot_dry", "Hot-dry withheld")]
    rows, grp = [], []
    for key, label in names:
        m = sp[key]["models"]
        cov = {k: m[k]["coverage_pct"]["mae"] for k in ("ridge", "rf", "lightgbm")}
        best = min(cov, key=cov.get)
        cells = "".join(
            f'<td class="num">{"<b>" if k == best else ""}{f(cov[k])}{"</b>" if k == best else ""}</td>'
            for k in ("ridge", "rf", "lightgbm"))
        lg = m["lightgbm"]
        rows.append(f"<tr><td>{label}</td>{cells}<td class=\"num\">{f(lg['coverage_pct']['mae_vs_expected'])}</td>"
                    f"<td class=\"num\">{f(lg['drift_frac']['mae'], 4)}</td>"
                    f"<td class=\"num\">{f(lg['displacement_mm']['mae'], 1)}</td></tr>")
        if key != "random":
            grp.append(cov["lightgbm"])
    rnd = sp["random"]["models"]
    floor = d["coverage_noise_floor"]["irreducible_mae_expected_vs_sampled"]
    lg_r = rnd["lightgbm"]["coverage_pct"]["mae"]
    floor_t = load_json("model_v2_fast.json")["coverage_noise_floor_test"]   # same random-split test rows
    all_better = all(sp[k]["models"]["lightgbm"]["coverage_pct"]["mae"] < min(
        sp[k]["models"]["ridge"]["coverage_pct"]["mae"], sp[k]["models"]["rf"]["coverage_pct"]["mae"]) for k in sp)
    iv = rnd["lightgbm"]["interval"]
    tm = d["timing"]
    sens = d.get("sensitivity", {})
    n_pass = sum(1 for v in sens.values() if v.get("passed"))
    headline = (
        f"LightGBM reaches a coverage MAE of {f(lg_r)} pp on the random hold-out (target 3 pp) against "
        f"{f(rnd['ridge']['coverage_pct']['mae'])} pp for ridge and {f(rnd['rf']['coverage_pct']['mae'])} pp for "
        f"random forest{', and is the best model on every split' if all_better else ''}. Its 80% prediction interval covers "
        f"{pct(iv['coverage_of_80pct_band'])}% of held-out rows with mean width {f(iv['mean_width_pp'], 1)} pp. "
        f"Scoring all {tm['n_candidates']} candidates takes {f(tm['predict_batch_median_ms'], 1)} ms (median) and a "
        f"{d['dataset']['rows']:,}-row refit takes {f(tm['fit_50k_s'], 1)} s, so the selector can run for every segment.")
    g = lambda k, o: sp[k]["models"]["lightgbm"][o]["mae"]  # noqa: E731
    return {
        "model_rows": "\n".join(rows), "model_headline": headline,
        "noise_floor": f(floor), "noise_floor_test": f(floor_t, 3), "lgb_rand_mae": f(lg_r), "lgb_rand_mae3": f(lg_r, 3), "gap_to_floor": f(lg_r - floor_t, 3),
        "lgb_exp_mae": f(rnd["lightgbm"]["coverage_pct"]["mae_vs_expected"]),
        "ridge_exp_mae": f(rnd["ridge"]["coverage_pct"]["mae_vs_expected"]),
        "ridge_rand_mae": f(rnd["ridge"]["coverage_pct"]["mae"]),
        "grp_min": f(min(grp)), "grp_max": f(max(grp)),
        "shift_rand": f(g("random", "displacement_mm"), 1), "shift_u5": f(g("U_gt_5", "displacement_mm"), 1),
        "shift_3d": f(g("family_3D", "displacement_mm"), 1),
        "drift_rand": f(g("random", "drift_frac"), 4), "drift_u5": f(g("U_gt_5", "drift_frac"), 4),
        "sens_pass": str(n_pass), "sens_total": str(len(sens)),
        "dataset_rows": f"{d['dataset']['rows']:,}",
        "_cov_random": lg_r, "_ridge_random": rnd["ridge"]["coverage_pct"]["mae"], "_grp": grp,
        "_sens_ok": n_pass == len(sens),
    }


def simoes_parts() -> dict[str, str]:
    d = load_json("real_data_summary.json")
    s = (d or {}).get("subsets", {}).get("synthetic", {})
    if not s:
        raise SystemExit("results/real_data_summary.json (synthetic subset) is required")
    return {"simoes_n": str(s["n_images"]), "simoes_droplets": f"{s['n_droplets_total']:,}",
            "simoes_cov_min": f(s["coverage_pct_min"], 1), "simoes_cov_max": f(s["coverage_pct_max"], 1),
            "simoes_cov_mean": f(s["coverage_pct_mean"], 1)}


def anchor_rows() -> str:
    rows = []
    try:
        sys.path.insert(0, str(ROOT / "src"))
        import numpy as np
        from coverageai.physics.droplets import terminal_velocity
        vt = {d: float(terminal_velocity(np.array([float(d)]))[0]) for d in (20, 100, 200, 400)}
        ref = {20: 0.012, 100: 0.265, 200: 0.70, 400: 1.80}
        for d in (20, 100, 200, 400):
            rows.append(f'<tr><td>Terminal velocity, {d} &micro;m droplet (m/s)</td>'
                        f'<td>{ref[d]:g} &plusmn; 25%</td><td class="num">{vt[d]:.3f}</td></tr>')
    except Exception as e:
        print(f"WARNING: terminal velocity anchors unavailable ({e})", file=sys.stderr)
    try:
        sys.path.insert(0, str(ROOT / "tests"))
        import numpy as np
        from test_simulator import VMD_CENTER, cond, make_sim, run  # type: ignore
        drift = {}
        for c in ("F", "M", "C"):
            sim = make_sim(vmd=VMD_CENTER[c], flow_gpm=0.4)
            drift[c] = float(np.mean([run(sim, cond(2.0), s).drift_frac for s in range(6)]))
    except Exception as e:
        raise SystemExit(f"live drift anchors unavailable ({e})")
    for c, name, band in (("F", "fine", "10% to 35%"), ("M", "medium", "2% to 15%"), ("C", "coarse", "below 5%")):
        rows.append(f'<tr><td>Drift fraction, {name} spray ({c}), 2 m/s crosswind</td><td>{band}</td>'
                    f'<td class="num">{100 * drift[c]:.0f}%</td></tr>')
    return "\n".join(rows)


# ----------------------------------------------------------------------------- selector
def selector_repeats(main: float) -> tuple[str, str]:
    """The same selector on the same 200 scenarios in other experiments (sampled outcomes, other card draws)."""
    sp = dicts(md_tables(read_md("speed_control_eval.md"))[1])
    bo = dicts(md_tables(read_md("boom_control_eval.md"))[1])
    hy = dicts(next(t for t in md_tables(read_md("hybrid_eval.md")) if t[0][:2] == ["model", "success (sampled)"]))
    v = {"speed_control_eval.md": float(pick(sp, config="off")["success"]), "boom_control_eval.md": float(pick(bo, variant="off")["success"]),
         "hybrid_eval.md": float(pick(hy, model="SprayModel (pure ML)")["success (sampled)"])}
    if min(v.values()) < 0.9:
        raise SystemExit("a selector repeat is below 90%: rewrite Section 4.4")
    txt = ('<p style="text-align:left">The ' + pct(main) + "% is one draw of the card noise. The same selector on the same 200 scenarios reads "
           + ", ".join(f"{pct(x)}% (<code>results/{k}</code>)" for k, x in v.items()) + ". All are above the 90% target.</p>")
    vals = [*v.values(), main]
    return txt, f"{pct(main)}% in one draw, {pct(min(vals))} to {pct(max(vals))}% across experiments"


def _setting(s: dict) -> str:
    from coverageai.catalog import nozzle_code
    return f"{nozzle_code(s['family'], s['size'])} @ {s['pressure_psi']:g} psi"


def selector_block(figs) -> tuple[str, dict]:
    d = load_json("selector_eval.json")
    cfgs = (d or {}).get("configs", {})
    sp, orc = cfgs.get("spray"), cfgs.get("oracle")
    if not sp:
        raise SystemExit("results/selector_eval.json has no 'spray' configuration")
    n, creq = d["n"], d["c_req"]
    s, mf, bf = sp["selector"], sp["fixed_matched_success"], sp["best_fixed"]
    rt = sp["runtime_ms"]

    def row(label, c, ms=None, bold=False):
        cls = ' class="best"' if bold else ""
        return (f'<tr{cls}><td>{label}</td><td class="num">{pct(c["success"])}</td>'
                f'<td class="num">{f(c["mean_drift"], 4)}</td><td class="num">{f(c["mean_gpa"], 1)}</td>'
                f'<td class="num">{f(ms, 1) if ms is not None else "&ndash;"}</td></tr>')

    rows = (row("Selector, learned model (<code>spray</code>)", s, rt["total_mean"], True)
            + row(f"Lowest-drift fixed setting with matching success: {_setting(mf['setting'])}", mf)
            + row(f"Best fixed setting overall: {_setting(bf['setting'])}", bf)
            + (row("Selector, simulator as model, no interval", orc["selector"], orc["runtime_ms"]["total_mean"]) if orc else ""))
    tbl = (f'<div class="caption"><b>Table #select.</b> Selector against fixed settings on {n} random simulated scenarios without mismatch, at '
           f'<i>C</i><sub>req</sub> = {creq:g}% (success = share with true coverage &ge; <i>C</i><sub>req</sub>). The learned model selects and the simulator scores; '
           f'all {sp["n_candidates"]} candidates are scored per call. Single draw per scenario, no CI.</div>'
           '<table class="keep"><tr><th>Policy</th><th class="num">Success (%)</th><th class="num">Mean drift (fraction)</th>'
           '<th class="num">Mean volume (GPA)</th><th class="num">Time per selection (ms)</th></tr>' + rows + "</table>")
    lower = 100 * (1 - s["mean_drift"] / mf["mean_drift"])
    rep, _ = selector_repeats(s["success"])
    txt = (f"<p>The selector meets the requirement in {pct(s['success'])}% of the {n} scenarios (target &ge; 90%). The lowest-drift fixed setting "
           f"with matching success ({_setting(mf['setting'])}, {pct(mf['success'], 0)}%) has drift {f(mf['mean_drift'], 4)} against {f(s['mean_drift'], 4)} "
           f"({lower:.0f}% lower for the selector) and applies {f(mf['mean_gpa'], 1)} GPA against {f(s['mean_gpa'], 1)}. One selection takes "
           f"{f(rt['total_mean'], 0)} ms. Without a prediction interval (simulator as model, 1.5 pp margin floor only) success falls to "
           f"{pct(orc['selector']['success']) if orc else 'n/a'}%: the per-card spread factor is noise no model can predict, so the margin must come from a "
           f"calibrated interval (@tab:select). @fig:selsens shows the trade-off.</p>" + rep)
    fig = (f'<figure style="margin:0"><img src="{figs["selector_tradeoff"]}" alt="Selector trade-off">'
           '<figcaption><b>Figure #selsens.</b> Mean drift against mean volume as &lambda; varies (0, 0.3, 0.6, 1.0). Green: learned model selects; '
           'blue: simulator selects and scores; square: best fixed setting.</figcaption></figure>')
    info = {"real": sp, "oracle": orc, "n": n}
    return tbl + f'<div class="twoup" style="align-items:center"><div style="flex:1.35">{txt}</div><div style="flex:1">{fig}</div></div>', info


# ----------------------------------------------------------------------------- verification
def verification_block(figs) -> tuple[str, dict]:
    v = load_json("verification_eval.json")
    if v is None:
        raise SystemExit("results/verification_eval.json is required")
    R = v["results"]
    tm = v["timing"]
    info = {
        "b0r": R["b0"]["renderer"]["overall"], "b1r": R["b1"]["renderer"]["overall"],
        "b0s": R["b0"]["simoes"]["overall"], "b1s": R["b1"]["simoes"]["overall"],
        "b1s_bands": R["b1"]["simoes"]["by_coverage_band"], "b0s_bands": R["b0"]["simoes"]["by_coverage_band"],
        "t_b0": tm["b0"], "t_b1": tm["b1"], "b1_status": v["meta"].get("b1_status", ""),
        "real_blocked": "blocked" in R["b0"]["real"],
    }
    rows, overall = [], []
    for ver, lab in (("b0", "B0 classical"), ("b1", "B1 U-Net")):
        for src, slab in (("renderer", "own renderer"), ("simoes", "Sim&otilde;es synthetic")):
            r = R[ver][src]
            for band, b in r["by_coverage_band"].items():
                if not b.get("n"):
                    continue
                rows.append(f'<tr><td>{lab}</td><td>{slab}</td><td>{html.escape(band)}%</td><td class="num">{b["n"]}</td>'
                            f'<td class="num">{f(b["mae_pp"])}</td><td class="num">{sgn(b["bias_pp"], 2)}</td>'
                            f'<td class="num">{pct(b["class_agreement"])}</td><td class="num">{f(b["iou_mean"], 3)}</td></tr>')
            o = r["overall"]
            rows.append(f'<tr class="best"><td>{lab}</td><td>{slab}</td><td>all</td><td class="num">{o["n"]}</td>'
                        f'<td class="num">{f(o["mae_pp"])}</td><td class="num">{sgn(o["bias_pp"], 2)}</td>'
                        f'<td class="num">{pct(o["class_agreement"])}</td><td class="num">{f(o["iou_mean"], 3)}</td></tr>')
            overall.append(rows[-1].replace(' class="best"', "").replace("<td>all</td>", ""))
    th = ('<th class="num">n</th><th class="num">MAE (pp)</th><th class="num">Bias (pp)</th><th class="num">Class agreement (%)</th>'
          '<th class="num">IoU</th></tr>')
    tbl = ('<div class="caption"><b>Table #verify.</b> Card-reading accuracy on the 180 held-out cards of our renderer and on the 300 Sim&otilde;es et al. synthetic cards '
           '(out-of-generator; no card above 50%). Coverage MAE and signed bias in pp, three-class agreement, mean stain-mask overlap (IoU). Targets: MAE &le; 2 pp, '
           'agreement &ge; 90%. @tab:verifyall in Appendix B gives the coverage bands.</div>'
           '<table class="keep"><tr><th>Reader</th><th>Cards</th>' + th + "".join(overall) + "</table>"
           '<div class="caption"><b>Table #verifyall.</b> Card-reading accuracy by true-coverage band (same cards and measures as @tab:verify). '
           'Source: <code>results/verification_eval.json</code>.</div>'
           '<table class="big keep"><tr><th>Reader</th><th>Cards</th><th>True coverage</th>' + th + "".join(rows) + "</table>")
    vm = read_md("verification_summary.md")
    st = {}
    for ver in ("b0", "b1"):
        for src in ("renderer", "simoes"):
            m = re.search(r"Secondary outputs \(median relative error\): count (\d+) %.*?dens (\d+) %.*?dv05_um (\d+) %", section(vm, f"## {ver} on {src}"))
            st[ver, src] = m.groups()
    info["stain"] = ("; ".join(f"{ver.upper()} on {lab}: " + "% / ".join(st[ver, src]) + "%" for ver in ("b0", "b1")
                               for src, lab in (("renderer", "our cards"), ("simoes", "Sim\u00f5es cards"))))
    b0r, b1r, b0s, b1s = info["b0r"], info["b1r"], info["b0s"], info["b1s"]
    sb = info["b1s_bands"]
    text = (
        f"<p><b>Both readers meet the targets on our own cards.</b> The U-Net was trained on a GPU ({html.escape(info['b1_status'])}; Dice measures mask overlap, 1 is perfect). "
        f"On the held-out renderer cards (@tab:verify) B1 reaches {f(b1r['mae_pp'])} pp MAE and {pct(b1r['class_agreement'])}% agreement against {f(b0r['mae_pp'])} pp and "
        f"{pct(b0r['class_agreement'])}% for B0. B0's error concentrates above 50% coverage, where stains merge "
        f"({f(R['b0']['renderer']['by_coverage_band']['50+']['mae_pp'])} pp, bias {sgn(R['b0']['renderer']['by_coverage_band']['50+']['bias_pp'], 2)} pp); B1 stays at or below "
        f"{f(max(b['mae_pp'] for b in R['b1']['renderer']['by_coverage_band'].values()))} pp in every band.</p>"
        f"<p><b>Outside the generator both readers lose accuracy, and B1 loses more than its own-card numbers suggest.</b> On the Sim&otilde;es cards B1 has "
        f"{f(b1s['mae_pp'])} pp MAE (bias {sgn(b1s['bias_pp'], 2)} pp, every band underread) and B0 {f(b0s['mae_pp'])} pp. Class agreement is "
        f"{pct(b1s['class_agreement'])}% (B1) and {pct(b0s['class_agreement'])}% (B0), below the 90% target. The misses sit at 15 to 50% coverage: in the 30&ndash;50% band "
        f"({sb['30-50']['n']} cards) B1 underreads by {f(-sb['30-50']['bias_pp'])} pp and agrees on the class for {pct(sb['30-50']['class_agreement'], 0)}% of cards; in the 15&ndash;30% band "
        f"({sb['15-30']['n']} cards) by {f(-sb['15-30']['bias_pp'])} pp with {pct(sb['15-30']['class_agreement'], 0)}% agreement. Underreading near a class limit reports a card as worse "
        f"than it is, which is the safe direction for re-treatment but would make the fast loop spray more. The Sim&otilde;es cards use an inferred pixel scale (no dpi is published) "
        f"and contain no card above {f(load_json('real_data_summary.json')['subsets']['synthetic']['coverage_pct_max'], 0)}% coverage.</p>")
    text += ("<p><b>Stain statistics are not accurate.</b> Objective O3 also asks for stain density and size. The median relative errors of stain count / stain density / median "
             "stain size Dv0.5 are " + info["stain"].replace("\u00f5", "&otilde;") + ". The coverage targets are met on our own cards, but these stain statistics cannot be relied on.</p>")
    t0, t1 = info["t_b0"], info["t_b1"]
    t = B1_IDLE_RETIME
    b0i, b1i, b1s1 = t["b0"], t["b1"], t.get("b1_single")
    timing = (f"<p><b>Runtime: met.</b> Controlled timing on the project laptop ({t0['n']} renderer cards, minimum of {t0['repeats']} calls after warm-up) "
              f"gave B0 median {f(t0['median_s'])} s, p95 {f(t0['p95_s'])} s, and B1 median {f(t1['median_s'])} s, p95 {f(t1['p95_s'])} s, maximum {f(t1['max_s'])} s, "
              "while other experiments loaded the CPU. Contention can only slow a reader down, so these are upper bounds for that laptop and already inside the "
              f"2 s target. The same protocol on a desktop ({html.escape(t['cpu'])}, lightly loaded, B1 forced to CPU) gives B0 p95 {f(b0i['p95_s'])} s "
              f"and B1 p95 {f(b1i['p95_s'])} s, maximum {f(b1i['max_s'])} s"
              + (f" (without the minimum of 3: B1 p95 {f(b1s1['p95_s'])} s)" if b1s1 else "")
              + ".</p>")
    real = ("<p><b>Real annotated cards: blocked.</b> The two manually annotated real cards (2,754 droplets [R:simoes]) and 127 pre-annotated squares are listed in Zenodo record 14010262, "
            "whose files are restricted (D9). The tile evaluation code is ready. "
            "The team has no access to these files, and no real-card files are in the repository. The real-card criterion (&le; 5 pp) is therefore untested.</p>")
    fig = (f'<figure><div class="twoup" style="align-items:center">'
           f'<div style="flex:1.5"><img src="{figs["wsp_examples"]}" alt="Synthetic WSP cards"></div>'
           f'<div style="flex:1"><img src="{figs["b0_parity"]}" alt="B0 parity"></div>'
           f'<div style="flex:1"><img src="{figs["b1_parity_left"]}" alt="B1 parity"></div></div>'
           '<figcaption><b>Figure #wsp.</b> Left: synthetic cards from our renderer, 5% to 76% true coverage, scanner and phone profiles. Middle: B0 coverage against true '
           'coverage on the 180 held-out renderer cards (shaded: &plusmn;2 pp). Right: B1 (GPU-trained) on the same cards; this panel comes from the GPU-host evaluation '
           '(<code>results/b1_synthetic.json</code>, MAE ' + f(load_json("b1_synthetic.json")["overall"]["coverage_mae_pp"]) +
           ' pp), the table from the local re-evaluation. Lines mark the 15% and 30% class limits.</figcaption></figure>')
    return tbl + text + fig + timing + real, info


# ----------------------------------------------------------------------------- closed loop
def first_grid() -> dict[str, str]:
    """The criterion as first measured on 2026-10-18 (results/closed_loop_summary_2026-10-18.md, first table)."""
    rows = md_tables(read_md("closed_loop_summary_2026-10-18.md"))[0][1]
    out, crit = {}, ""
    for r in rows:
        crit = r[0] or crit
        k = {"fast loop": "f", "fast + slow loop": "fs"}.get(r[1])
        col = "rec" if crit.startswith("Recovers") else "vol" if crit.startswith("<=") else ""
        if k and col:
            out[f"first_{k}_{col}"] = r[2]
    if len(out) != 4:
        raise SystemExit("closed_loop_summary_2026-10-18.md: first table not understood")
    return out


def grid_stats() -> dict:
    """Seed-level means and paired differences from results/closed_loop_spray.json (learned model, presets averaged
    within a seed; 10,000 bootstrap resamples of the 20 seeds, fixed random numbers)."""
    import numpy as np
    d = load_json("closed_loop_spray.json")
    seeds = d["seeds"]
    idx = np.random.default_rng(598).integers(0, len(seeds), (10_000, len(seeds)))

    def seed_means(policy, levels, key):
        v = {s: [] for s in seeds}
        for r in d["runs"]:
            if r["policy"] == policy and r["mismatch"] in levels:
                v[r["seed"]].append(r[key])
        assert all(len(x) == len(levels) * len(d["presets"]) for x in v.values())
        return np.array([np.mean(v[s]) for s in seeds])

    def ci(x):
        lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
        return float(x.mean()), float(lo), float(hi)

    pool = ("low", "med", "high")
    keys = (("frac_met", 100, 1), ("mean_shortfall_pp", 1, 2), ("mean_volume_gpa", 1, 1), ("mean_drift_frac", 100, 2))
    out: dict = {"rows": []}
    for p, lab in (("open", "open"), ("fast", "fast"), ("fast_slow", "fast + slow"), ("oracle", "fair oracle"), ("best_fixed", "best fixed setting")):
        row = [lab]
        for k, sc, n in keys:
            v, lo, hi = ci(sc * seed_means(p, pool, k))
            row.append(f"{v:.{n}f} [{lo:.{n}f}, {hi:.{n}f}]")
        out["rows"].append(row)

    def diff(p, level, key="frac_met", unit=" pp", n=1):
        v, lo, hi = ci(100 * (seed_means(p, (level,), key) - seed_means("open", (level,), key)))
        return f"{v:+.{n}f}{unit} [{lo:+.{n}f}, {hi:+.{n}f}]"

    for lev in ("none", "low", "high"):
        for p in ("fast", "fast_slow"):
            out[f"{p}_{lev}"] = diff(p, lev)
    out["drift_fs_high"] = diff("fast_slow", "high", "mean_drift_frac", " points", 2)
    out["drift_f_high"] = diff("fast", "high", "mean_drift_frac", " points", 2)
    out["drift_fs_high_sig"] = float(re.search(r"\[([+-][\d.]+)", out["drift_fs_high"]).group(1)) > 0
    return out


def closed_loop_parts(figs) -> tuple[str, dict]:
    md = read_md("closed_loop_summary.md")
    head = md.split("## Model `spray`", 1)[0]
    spray = section(md, "## Model `spray`", "## Model `oracle_nominal`")
    nom = section(md, "## Model `oracle_nominal`", "## Slow-loop diagnostic")
    T = md_tables(spray)
    TN = md_tables(nom)
    crit = dicts(next(t for t in T if t[0][0] == "reference"))
    critn = dicts(next(t for t in TN if t[0][0] == "reference"))
    qsens = dicts(next(t for t in T if t[0][0] == "oracle q"))
    bym = [t for t in T if t[0][0] == "mismatch" and "gap (pp)" in t[0]]
    fair_m, card_m = dicts(bym[0]), dicts(bym[1])
    preset = dicts(next(t for t in T if t[0][0] == "preset"))
    polt = [t for t in T if t[0][0] == "policy" and "none" in t[0]]
    met_t = polt[0]
    abl = next(t for t in T if t[0][0] == "group")
    resid_head = dicts(next(t for t in md_tables(head) if t[0][:2] == ["mismatch", "metric"]))

    g = lambda ref, pol, col: pick(crit, reference=ref, policy=pol)[col]  # noqa: E731
    REC, VOL = "gap recovery (target >= 50%)", "volume vs oracle (target <= +10%)"
    c = {
        "f_rec": g("fair oracle", "fast", REC), "f_vol": g("fair oracle", "fast", VOL),
        "fs_rec": g("fair oracle", "fast_slow", REC), "fs_vol": g("fair oracle", "fast_slow", VOL),
        "fs_met": g("fair oracle", "fast_slow", "met: open / policy / oracle"),
        "f_met": g("fair oracle", "fast", "met: open / policy / oracle"),
        "c_f_rec": g("card-aware oracle", "fast", REC), "c_f_vol": g("card-aware oracle", "fast", VOL),
        "c_fs_rec": g("card-aware oracle", "fast_slow", REC), "c_fs_vol": g("card-aware oracle", "fast_slow", VOL),
        "fair_over_card": pick(card_m, mismatch="low+med+high", policy="oracle")["volume vs oracle"],
        "fair_over_card_none": pick(card_m, mismatch="none", policy="oracle")["volume vs oracle"],
        "n_f_rec": pick(critn, reference="fair oracle", policy="fast")[REC],
        "n_fs_rec": pick(critn, reference="fair oracle", policy="fast_slow")[REC],
        "n_f_vol": pick(critn, reference="fair oracle", policy="fast")[VOL],
        "n_fs_vol": pick(critn, reference="fair oracle", policy="fast_slow")[VOL],
        "gap_all": pick(fair_m, mismatch="low+med+high", policy="fast")["gap (pp)"],
        "gap_none": pick(fair_m, mismatch="none", policy="fast")["gap (pp)"],
        "gap_low": pick(fair_m, mismatch="low", policy="fast")["gap (pp)"],
        "gap_med": pick(fair_m, mismatch="med", policy="fast")["gap (pp)"],
        "gap_high": pick(fair_m, mismatch="high", policy="fast")["gap (pp)"],
        "fs_rec_med": pick(fair_m, mismatch="med", policy="fast_slow")["gap recovery"],
        "fs_rec_high": pick(fair_m, mismatch="high", policy="fast_slow")["gap recovery"],
        "f_rec_med": pick(fair_m, mismatch="med", policy="fast")["gap recovery"],
        "f_rec_high": pick(fair_m, mismatch="high", policy="fast")["gap recovery"],
        "fs_vol_high": pick(fair_m, mismatch="high", policy="fast_slow")["volume vs oracle"],
        "hot_f": pick(preset, preset="hot_dry", policy="fast")["gap recovery"],
        "q05_f": pick(qsens, oracle__q="0.05", policy="fast")["gap recovery"],
        "q05_fs": pick(qsens, oracle__q="0.05", policy="fast_slow")["gap recovery"],
        "q05_fs_vol": pick(qsens, oracle__q="0.05", policy="fast_slow")["volume vs oracle"],
        "q05_met": pick(qsens, oracle__q="0.05", policy="fast")["oracle met"],
    }
    preset_fs = [pick(preset, preset=p, policy="fast_slow") for p in ("calm_morning", "crosswind_shift", "gusty_afternoon", "hot_dry")]
    c["preset_fs_min"] = min(preset_fs, key=lambda r: lo_hi(r["gap recovery"])[0])["gap recovery"].split(" [")[0]
    c["preset_fs_max"] = max(preset_fs, key=lambda r: lo_hi(r["gap recovery"])[0])["gap recovery"].split(" [")[0]
    hv = pick(resid_head, mismatch="high", metric="residual variance (pp^2)")
    hm = pick(resid_head, mismatch="high", metric="mean residual (pp)")
    hmse = pick(resid_head, mismatch="high", metric="residual MSE (pp^2)")
    c.update(var_p1=hv["pass 1"], var_p5=hv["pass 5"], mean_p1=hm["pass 1"], mean_p2=hm["pass 2"], mean_p5=hm["pass 5"],
             mse_p1=hmse["pass 1"], mse_p2=hmse["pass 2"])
    allvar = [float(r[k]) for r in resid_head if r["metric"].startswith("residual variance") for k in r if k.startswith("pass")]
    c["var_min"], c["var_max"] = f"{min(allvar):.1f}", f"{max(allvar):.1f}"
    A = dicts(abl)
    sl = lambda key: next(r for r in A if r["group"] == "slow loop" and key in r["variant"])  # noqa: E731
    c["abl_res"], c["abl_w30"], c["abl_w1"] = sl("per regime"), sl("record weight 30"), sl("record weight 1")
    c["abl_b0"] = next(r for r in A if r["variant"].startswith("verifier=b0"))
    c["abl_b1"] = next(r for r in A if r["variant"].startswith("verifier=b1"))
    c["abl_alpha"] = [pick(A, variant=f"alpha={a}") for a in ("0.1", "0.3", "0.6")]
    c["abl_global"] = pick(A, variant="global bias")
    c["abl_regime"] = pick(A, variant="per-regime bias")

    c.update(first_grid())
    design = (
        "<p><b>Setup.</b> The grid (<code>experiments/closed_loop.py</code>) runs the six strategies of @tab:policies on simulated passes over four presets "
        "(<code>calm_morning</code>, <code>crosswind_shift</code>, <code>gusty_afternoon</code>, <code>hot_dry</code>), four hidden-mismatch levels (none, low, med, high) "
        "and 20 seeds, 40 segments per pass at <i>C</i><sub>req</sub> = 30%. The model is the learned <code>SprayModel</code>, and the selector may choose any nozzle for each "
        "segment. Fast + slow (<code>fast_slow</code>) runs five consecutive passes and the fifth is scored. Every strategy sees the same hidden realization, so all "
        "comparisons are paired. Gap recovery is (policy &minus; open)/(oracle &minus; open) in the share of segments meeting <i>C</i><sub>req</sub>: 0% is no better than the "
        "model alone, 100% matches the oracle. Volume is mean GPA relative to the oracle. Criterion numbers pool low, med and high mismatch; brackets are 95% "
        "paired-bootstrap CIs over seeds.</p>"
        "<p><b>What the card reading is in these results.</b> The main closed-loop results use a measurement-error proxy: true coverage plus Gaussian error whose bias and "
        "spread per coverage band are calibrated to B0 (the <i>noisy</i> reader). Direct image-based closed-loop runs, where B0 or B1 reads a rendered card in every segment, "
        "are preliminary: 5 seeds, one preset and one mismatch level (@tab:clabl).</p>"
        "<p><b>The reference: a fair oracle (D15).</b> A first oracle also saw the spread factor of each card, which is drawn when the card is sprayed and which no controller "
        "can know; it needed no safety margin. The fair oracle (<code>loop.FairOracleModel</code>) knows the hidden mismatch of each segment exactly (gust state, canopy "
        "interception, nozzle wear) but not the spread factor. It predicts at the mean spread factor, takes the exact 10% quantile as its lower bound, and selects with the same "
        "margin rule as the learned model. It measures perfect knowledge of the mismatch under the same risk rule. The first oracle is kept as the card-aware oracle, "
        f"an unreachable bound: the fair oracle itself uses {c['fair_over_card']} more volume than it ({c['fair_over_card_none']} with no mismatch).</p>"
        "<p><b>The slow loop (D16).</b> A first design refit LightGBM on the measured cards and made things worse. The slow loop used here "
        "(<code>feedback.ResidualCorrectedModel</code>) freezes the offline model. After every pass it refits an additive coverage offset on all cards so far, per fast-loop "
        "regime, shrunk by empirical Bayes toward a global offset and toward 0 (prior sd 5 pp). The interval is shifted, never narrowed. Slow-loop variants were compared "
        "only on development seeds 100&ndash;109.</p>"
        f"<p><b>A first evaluation missed the criterion.</b> The grid was first run on October 18, 2026, against the card-aware oracle and with the first slow loop: fast recovered {c['first_f_rec']} at "
        f"{c['first_f_vol']} volume, fast + slow {c['first_fs_rec']} at {c['first_fs_vol']} (<code>results/closed_loop_summary_2026-10-18.md</code>). The fair oracle, which is a new reference, and the new slow "
        "loop were designed after seeing that result. Their definition, the quantile q = 0.1 and the slow loop were then fixed before the rerun. The rerun uses the same scenario seeds 0&ndash;19 (hidden-mismatch seed "
        "s + 4036, five passes), so it is <b>not blind to the first result</b>. Both references are reported below.</p>")
    hdr = ["Criterion", "Reference", "Policy", "Recovery (95% CI)", "Volume vs oracle (95% CI)", "Verdict"]
    rows = [
        [">= 50% gap recovery, <= +10% volume", "fair oracle", "fast + slow", c["fs_rec"], c["fs_vol"], "**met** (both CIs clear)"],
        ["", "fair oracle", "fast", c["f_rec"], c["f_vol"], "met on point estimate; recovery CI crosses 50%"],
        ["", "card-aware oracle (bound)", "fast + slow", c["c_fs_rec"], c["c_fs_vol"], "missed on volume"],
        ["", "card-aware oracle (bound)", "fast", c["c_f_rec"], c["c_f_vol"], "missed"],
    ]
    head_tbl = ('<div class="caption"><b>Table #clhead.</b> Closed-loop criterion (proposal Table 1), simulated passes, learned model, 20 seeds, low + med + high mismatch pooled. '
                'Source: <code>results/closed_loop_summary.md</code>.</div>' + md_table_html(hdr, rows, widths=[22, 15, 10, 15, 17, 21]))
    verdict = (
        f"<p><b>The closed-loop criterion is met against the fair oracle.</b> The fast + slow loop recovers {c['fs_rec']} of the open-to-oracle gap at {c['fs_vol']} volume; "
        f"both CIs clear their targets (@tab:clhead). The fast loop alone recovers {c['f_rec']} at {c['f_vol']}, which meets 50% only on the point estimate; its weakest preset is "
        f"<code>hot_dry</code> ({c['hot_f']}). With the mismatch-free physics as the model (<code>oracle_nominal</code>) the picture is the same: fast {c['n_f_rec']} at {c['n_f_vol']}, "
        f"fast + slow {c['n_fs_rec']} at {c['n_fs_vol']}. Against <code>oracle_card</code> the volume half stays missed ({c['c_fs_vol']}), for the structural reason above.</p>"
        f"<p><b>Caveats that bound the result.</b> The pooled gap is only {c['gap_all']} pp of segments (none {c['gap_none']}, low {c['gap_low']}, med {c['gap_med']}, high {c['gap_high']} pp): the open "
        f"loop's interval margin already protects it at low mismatch, so the criterion is informative only at med and high, where fast + slow recovers {c['fs_rec_med']} and {c['fs_rec_high']}. "
        "Recovery above 100% means the policy met <i>C</i><sub>req</sub> slightly more often than the fair oracle, paid for with volume "
        f"({c['fs_vol_high']} at high mismatch); the oracle limits information, not reliability. The verdict depends on the oracle's risk level: with a stricter fair oracle "
        f"(q = 0.05, met {c['q05_met']}) recovery falls to {c['q05_f']} (fast) and {c['q05_fs']} (fast + slow, volume {c['q05_fs_vol']}), still meeting the criterion with less margin. "
        f"Per preset, fast + slow recovers {c['preset_fs_min']} to {c['preset_fs_max']}.</p>")
    met_table = ('<div class="caption"><b>Table #clmet.</b> Share of segments meeting <i>C</i><sub>req</sub> by policy and hidden-mismatch level (learned model; mean &plusmn; 95% CI '
                 'over 20 seeds, presets pooled).</div>' + md_table_html(met_t[0], met_t[1], num_from=1))
    G = grid_stats()
    c["G"] = G
    if not G["drift_fs_high_sig"]:
        raise SystemExit("fast + slow no longer raises drift at high mismatch: rewrite Section 6")
    met_table += (
        f"<p><b>Feedback costs a little where there is nothing to correct.</b> Against the open loop, the share of segments on target changes by {G['fast_none']} (fast) and {G['fast_slow_none']} (fast + slow) with "
        f"no mismatch, and by {G['fast_low']} and {G['fast_slow_low']} at low mismatch. The pooled criterion is driven by the med and high levels, where the model is clearly wrong. Feedback does not always help (@fig:clmet).</p>"
        f"<p><b>Volume and drift</b> (@tab:clpool, @fig:clvol). At high mismatch fast + slow raises drift by {G['drift_fs_high']} of sprayed volume against the open loop (fast: {G['drift_f_high']}). The best fixed setting drifts "
        f"far less, but it sprays {G['rows'][4][3].split(' ')[0]} GPA and meets the requirement less often.</p>"
        '<div class="caption"><b>Table #clpool.</b> Low + med + high mismatch pooled, simulated passes, learned model: share of segments meeting <i>C</i><sub>req</sub>, mean shortfall, volume and drift. Seed means over '
        'presets, 95% bootstrap CIs over 20 seeds. Source: <code>results/closed_loop_spray.json</code>.</div>'
        + md_table_html(["Policy", "Met (%)", "Shortfall (pp)", "Volume (GPA)", "Drift (%)"], G["rows"], num_from=1))
    figmet = (f'<figure class="w85"><img src="{figs["closed_loop_met_spray"]}" alt="Requirement-met share by mismatch level">'
              '<figcaption><b>Figure #clmet.</b> Share of segments meeting <i>C</i><sub>req</sub> (true outcome) against hidden-mismatch level, learned model: all presets pooled '
              '(top left) and per preset; mean and 95% CI over 20 seeds. Green: fair oracle; light blue: card-aware oracle (unreachable bound). The <code>oracle_nominal</code> row of the source figure is not shown.</figcaption></figure>')
    figvol = (f'<figure class="w85"><img src="{figs["closed_loop_volume_drift"]}" alt="Volume and drift by mismatch level">'
              '<figcaption><b>Figure #clvol.</b> Mean applied volume and drift fraction by hidden-mismatch level, learned model, all presets (mean and 95% CI over 20 seeds; the <code>oracle_nominal</code> row of the source figure is not shown). '
              'The card-aware oracle (light blue) sprays less than any policy that cannot see the card noise, including the fair oracle (green).</figcaption></figure>')
    r_res, r_w30, r_w1 = c["abl_res"], c["abl_w30"], c["abl_w1"]
    slow = (
        f"<p><b>The slow loop removes the systematic error but not the variance.</b> At high mismatch the mean residual (measured minus model in use) goes from "
        f"{c['mean_p1']} pp in pass 1 to {c['mean_p2']} pp in pass 2, and the residual MSE from {c['mse_p1']} to {c['mse_p2']} pp<sup>2</sup>. The within-pass residual "
        f"variance does not fall: it stays between {c['var_min']} and {c['var_max']} pp<sup>2</sup> in every pass at every mismatch level, including none "
        f"(high: {c['var_p1']} in pass 1, {c['var_p5']} in pass 5; @fig:slow). It is set by the per-card spread factor and the per-segment gust, which no offset can remove. "
        "The proposal expected it to shrink pass after pass; it does not, and we report that as a negative result. "
        f"In the ablation cell (<code>gusty_afternoon</code>, med, 20 seeds) the residual offset meets {r_res['met'].split(' +-')[0]} with {r_res['gap recovery']} recovery; the first design, a LightGBM refit, "
        f"meets {r_w30['met'].split(' +-')[0]} with {r_w30['gap recovery']} (record weight 30) and {r_w1['met'].split(' +-')[0]} with {r_w1['gap recovery']} (weight 1).</p>")
    figslow = (f'<figure><img src="{figs["slow_loop_spray"]}" alt="Slow loop over passes">'
               '<figcaption><b>Figure #slow.</b> Slow loop over five consecutive passes, learned model, all presets: residual variance, residual MSE and mean residual '
               'per pass, by mismatch level (mean and 95% CI over 20 seeds). Pass 1 has no offset yet. The panels of the source figure for met share, volume and the <code>oracle_nominal</code> model are not shown.</figcaption></figure>')
    a1, a3, a6 = c["abl_alpha"]
    abl_txt = (
        f"<p><b>Ablations</b> (fast loop, <code>gusty_afternoon</code>, med mismatch, fair oracle). Smoothing &alpha; = 0.1 / 0.3 / 0.6 recovers {a1['gap recovery'].split(' [')[0]} / "
        f"{a3['gap recovery'].split(' [')[0]} / {a6['gap recovery'].split(' [')[0]}; a global bias recovers {c['abl_global']['gap recovery'].split(' [')[0]} against "
        f"{c['abl_regime']['gap recovery'].split(' [')[0]} for per-regime biases, at {c['abl_global']['volume vs oracle'].split(' [')[0]} against "
        f"{c['abl_regime']['volume vs oracle'].split(' [')[0]} volume. All CIs overlap. Rendered-card verifiers (5 seeds) give {c['abl_b0']['gap recovery']} (B0) and "
        f"{c['abl_b1']['gap recovery']} (B1): preliminary, and too few seeds to separate them from the noisy reader. Re-treatment flags were never raised in this grid, so no evaluation run has exercised that path (@tab:clabl; one example pass in @fig:bias).</p>"
        '<div class="caption"><b>Table #clabl.</b> Ablations, learned model, <code>gusty_afternoon</code>, med mismatch, reference = fair oracle. '
        'The smoothing and warm-up rows are in <code>results/closed_loop_summary.md</code>.</div>'
        + md_table_html(abl[0], [r for r in abl[1] if r[1] != "verifier=noisy" and r[0] not in ("alpha", "warmup")], num_from=2, widths=[9, 45, 6, 12, 13, 15], cls="big"))
    bias = (f'<figure class="w45"><img src="{figs["bias_trace_spray"]}" alt="Example pass">'
            '<figcaption><b>Figure #bias.</b> One pass (<code>gusty_afternoon</code>, med mismatch, seed 0, learned model). Top: raw and bias-corrected prediction, '
            'card readings and true coverage under the fast loop, open loop and fast + slow loop. Bottom: bias applied to each segment. The <code>oracle_nominal</code> panel of the source figure is not shown.</figcaption></figure>')
    body = (design + head_tbl + verdict + met_table + figmet + slow + figvol + figslow + bias + abl_txt)
    return body, c


# ----------------------------------------------------------------------------- extensions
def speed_indirect() -> dict[str, str]:
    """Share on target with and without speed control in the two card-feedback evaluations (low + med + high)."""
    v1, v2 = read_md("feedback_model_closed_loop.md"), read_md("feedback_model_v2_closed_loop.md")

    def row(text, name):       # header cells of these tables contain "|", so read rows by position
        return next(r for t in md_tables(text) for r in t[1] if r[0] == name)[1].split(" ")[0]

    a_on = section(v1, "### B: fast + speed control", "**mismatch none**")
    a_off = section(v1, "### one nozzle per field (app default)", "### free nozzle choice")
    b_on = section(section(v2, "## App options", "## Perfect reader"), "### speed control", "**mismatch none**")
    b_off = section(v2, "### c_req 30, one nozzle per field, noisy reader", "**mismatch none**")
    rc, tr = "rule, calibrated reader", "v2 XGBoost, calibrated reader (new default)"
    return {"v1_rule_on": row(a_on, "rule (eq. 3)"), "v1_tr_on": row(a_on, "XGBoost feedback"), "v1_rule_off": row(a_off, "fast, rule (eq. 3)"),
            "v1_tr_off": row(a_off, "fast, XGBoost feedback"), "v2_rule_on": row(b_on, rc), "v2_tr_on": row(b_on, tr), "v2_rule_off": row(b_off, rc),
            "v2_tr_off": row(b_off, tr)}


def speed_boom_parts() -> tuple[str, str, dict]:
    bmd = read_md("boom_control_eval.md")
    BT = md_tables(bmd)
    ol_nom = dicts(BT[0])
    ol_spr = dicts(BT[1])
    cl = dicts(next(t for t in BT if t[0][0] == "policy/mismatch/variant"))
    smd = read_md("speed_control_eval.md")
    ST = md_tables(smd)
    sp_cl = dicts(next(t for t in ST if t[0][0] == "policy"))
    sp_ol_spray = dicts(ST[1])                       # "## Open loop (spray)": 2 km/h grid, single draw
    boom_speeds = re.search(r"speeds \[([^\]]+)\] km/h", bmd).group(1).split(", ")
    DD, DS = "d drift vs off [95% CI]", "d success vs off [95% CI]"
    s = {
        "spr_off": pick(ol_spr, variant="off"), "spr_speed": pick(ol_spr, variant="speed"),
        "nom_off": pick(ol_nom, variant="off"), "nom_speed": pick(ol_nom, variant="speed"),
        "pilot_off": pick(sp_cl, policy="off/fast")["frac_met"], "pilot_on": pick(sp_cl, policy="on_band_0.25/fast")["frac_met"],
        "pilot_gpa_off": pick(sp_cl, policy="off/fast")["GPA"], "pilot_gpa_on": pick(sp_cl, policy="on_band_0.25/fast")["GPA"],
        "fine_off": pick(sp_ol_spray, config="off")["success"], "fine_on": pick(sp_ol_spray, config="on_band_0.25")["success"],
        "boom_grid": f"{float(boom_speeds[0]):g}&ndash;{float(boom_speeds[-1]):g} km/h in {float(boom_speeds[1]) - float(boom_speeds[0]):g} km/h steps",
    }
    SP = s["SP"] = speed_indirect()
    speed = (
        "<p><b>Design (D11).</b> In this and the next subsections every pass is simulated. <code>Setting.travel_speed_kmh</code> is optional; when the selector option <code>speed_options_kmh</code> is set it "
        "chooses a grid speed within &plusmn;25% of the segment's current speed and inside the spec range. Application rate scales as GPA &prop; 1/speed. Default off.</p>"
        f"<p><b>Result: inconclusive, not adopted.</b> On the 200 paired no-mismatch scenarios of the boom-height evaluation (the <code>speed</code> variant, "
        f"grid {s['boom_grid']}, same seeds as <code>off</code>), the learned selector's success changes by {ci_pp(s['spr_speed'][DS])} and drift by {s['spr_speed'][DD]} "
        f"(volume {s['spr_off']['mean GPA']} to {s['spr_speed']['mean GPA']} GPA); with the mismatch-free physics as the selector model, success {ci_pp(s['nom_speed'][DS])}, drift "
        f"{s['nom_speed'][DD]}. On that grid the open-loop evidence meets the adoption rule (success holds, drift falls). Two things keep it off by default. "
        f"(1) With the 2 km/h grid that D11 ships and the app uses, the learned selector's open-loop success falls from {s['fine_off']} to {s['fine_on']} "
        "(<code>results/speed_control_eval.md</code>, band 0.25, single draw, no CI). (2) The closed-loop evidence is indirect. A pilot "
        f"(med mismatch, 4 presets, 3 seeds, no CI) met <i>C</i><sub>req</sub> in {s['pilot_on']} of segments with speed control against {s['pilot_off']} without. Two 20-seed evaluations of card feedback "
        f"(Section 8.6; one nozzle per field, 2 km/h grid, low + med + high pooled) also ran with speed control on. With the eq. 3 rule the share on target is lower with it: {SP['v1_rule_on']} against {SP['v1_rule_off']} "
        f"(seeds 0 to 19, raw reader) and {SP['v2_rule_on']} against {SP['v2_rule_off']} (seeds 100 to 119, calibrated reader). With the trained feedback it is {SP['v1_tr_on']} against {SP['v1_tr_off']} and "
        f"{SP['v2_tr_on']} against {SP['v2_tr_off']}. What is missing is a paired on/off difference with a CI, so the verdict stays inconclusive.</p>")
    Dm, Dd, Dg = "d frac_met", "d drift", "d GPA"
    b = {
        "nom_h": pick(ol_nom, variant="height"), "spr_h": pick(ol_spr, variant="height"),
        "nom_sh": pick(ol_nom, variant="speed+height"), "spr_sh": pick(ol_spr, variant="speed+height"),
    }
    for p in ("fast", "oracle"):
        for m in ("med", "high"):
            for v in ("height", "speed+height"):
                b[f"{p}_{m}_{v}"] = pick(cl, **{"policy/mismatch/variant": f"{p}/{m}/{v}"})
    boom = (
        "<p><b>Design (D12, schema 1.2).</b> <code>Setting.boom_height_m</code> is optional and combinable with speed. Candidate heights lie inside the spec range "
        "(0.30&ndash;0.75 m), within &plusmn;25% of the canopy-following set point, and above a per-family minimum from fan overlap, "
        "<i>H</i> &ge; 1.3&middot;<i>S</i>/(2 tan(&theta;/2)), because the uniform-field simulator does not model striping at low height. Default off.</p>"
        f"<p><b>Result: no benefit with the deployable models; default off.</b> In the no-mismatch open loop, height control alone "
        f"<i>raises</i> drift (nominal model {b['nom_h'][DD]}, learned {b['spr_h'][DD]}) at unchanged success. Here the nominal model is the simulator's own expected physics, "
        f"so this is not a misprediction: the selector's &lambda; trade-off spends the height freedom on volume ({b['nom_h']['mean GPA']} against "
        f"{pick(ol_nom, variant='off')['mean GPA']} GPA, nominal). Speed + height in the open loop lowers drift (nominal {b['nom_sh'][DD]}, learned {b['spr_sh'][DD]}), but success "
        f"falls with the nominal model ({ci_pp(b['nom_sh'][DS])}) and is unclear with the learned one ({ci_pp(b['spr_sh'][DS])}). In the closed loop (<code>oracle_nominal</code> model, "
        f"perfect verifier, 4 presets &times; 10 seeds) the fast loop with height control meets <i>C</i><sub>req</sub> less often ({ci_pp(b['fast_med_height'][Dm])} med, "
        f"{ci_pp(b['fast_high_height'][Dm])} high); speed + height loses more ({ci_pp(b['fast_med_speed+height'][Dm])}, {ci_pp(b['fast_high_speed+height'][Dm])}) while lowering "
        f"volume ({ci_r(b['fast_med_speed+height'][Dg])}, {ci_r(b['fast_high_speed+height'][Dg])} GPA); its drift change is {b['fast_med_speed+height'][Dd]} at med (CI includes 0) "
        f"and {b['fast_high_speed+height'][Dd]} at high. With the fair oracle, which knows the hidden mismatch, height alone cuts drift ({b['oracle_med_height'][Dd]} med, "
        f"{b['oracle_high_height'][Dd]} high) with no detectable loss in success ({ci_pp(b['oracle_med_height'][Dm])}, {ci_pp(b['oracle_high_height'][Dm])}). "
        "The drift benefit therefore appears only with the fair oracle under mismatch; with the nominal and learned models the selector spends height mainly on volume. "
        "The data do not isolate the cause beyond that (@tab:boom).</p>")
    rows = [[r["policy/mismatch/variant"], r["frac_met"], r["GPA"], r["drift"], r[Dm], r[Dd], ci_r(r[Dg]) if "[" in r[Dg] else r[Dg]] for r in cl]
    boom += ('<div class="caption"><b>Table #boom.</b> Boom height and travel speed in the closed loop (<code>oracle_nominal</code> model, perfect verifier, '
             '4 presets &times; 10 seeds; differences vs <code>off</code> with 95% paired-bootstrap CIs; <code>oracle</code> = fair oracle). '
             'Source: <code>results/boom_control_eval.md</code>.</div>'
             + md_table_html(["policy / mismatch / variant", "met", "GPA", "drift", "&Delta; met", "&Delta; drift", "&Delta; GPA"], rows, num_from=1, cls="big")
             .replace("&amp;Delta;", "&Delta;"))
    return speed, boom, {"s": s, "b": b}


def forecast_parts(figs) -> tuple[str, dict]:
    d = load_json("forecast_eval.json")
    if d is None:
        raise SystemExit("results/forecast_eval.json is required")
    T = d["table"]

    def r(loop, arm, mm="low+med+high", preset="ALL"):
        return next(x for x in T if x["loop"] == loop and x["arm"] == arm and x["mismatch"] == mm and x["preset"] == preset)

    def dmet(x):
        return f"{100 * x['d_met']:+.1f} pp [{100 * x['d_met_lo']:+.1f}, {100 * x['d_met_hi']:+.1f}]"

    def dvol(x):
        return f"{x['d_volume_pct']:+.1f}% [{x['d_volume_pct_lo']:+.1f}, {x['d_volume_pct_hi']:+.1f}]"

    def dmae(x):
        return f"{x['d_mae_ms']:+.3f} m/s [{x['d_mae_ms_lo']:+.3f}, {x['d_mae_ms_hi']:+.3f}]"

    arms = [a for a in d["arms"] if a != "off"]
    rows = []
    for loop, lab in (("fast", "fast"), ("fast_slow", "fast + slow")):
        off = r(loop, "off")
        rows.append([lab, "off (reference)", f"{off['frac_met']:.3f}", "-", "-", f"{off['fc_mae_ms']:.3f}", "-"])
        for a in arms if loop == "fast" else ("ar1", "gust_oracle"):
            x = r(loop, a)
            rows.append([lab, f"`{a}`", f"{x['frac_met']:.3f}", dmet(x), dvol(x), f"{x['fc_mae_ms']:.3f}", dmae(x)])
        rows.append([lab, "*fair oracle (ref.)*", f"{off['oracle_frac_met']:.3f}", "", "", "", ""])
    ff, fs = r("fast", "ar1"), r("fast_slow", "ar1")
    go_f, go_fs = r("fast", "gust_oracle"), r("fast_slow", "gust_oracle")
    sens = d["sensitivity"]
    smin = min(abs(x["sens_dcov_pp"]) for x in sens)
    smax = max(abs(x["sens_dcov_pp"]) for x in sens)
    off_f = r("fast", "off")
    nseeds = d["seeds"] if isinstance(d["seeds"], int) else len(d["seeds"])
    txt = (
        "<p><b>Design (D13).</b> The selector plans each segment with the wind read at its start, but the plant applies a hidden AR(1) gust. An opt-in forecaster "
        "(<code>forecast.py</code>; statistics only) predicts the gust ratio of the next segment from an anemometer that observes the realized wind of completed "
        "segments with sd 0.3 m/s noise, never the upcoming one. Arms: <code>last</code>, <code>ewma</code> (exponentially weighted moving average), <code>ar1</code> (online shrunk least squares), "
        "<code>ar1+gust</code> and <code>nominal+gust</code> (plan with forecast + 1 sd), and <code>gust_oracle</code>, which reads the plant's gust and bounds any "
        f"forecaster. Grid: {len(d['mismatch'])} mismatch levels &times; {len(d['presets'])} presets &times; {nseeds} seeds, paired against forecaster-off on the same passes. "
        "Defaults were fixed on dev seeds 100&ndash;103. Default off.</p>"
        f"<p><b>Result: negative.</b> No forecaster raises the share of segments meeting <i>C</i><sub>req</sub>. AR(1) cuts the wind error by {dmae(ff)} in the fast loop "
        f"(off: {off_f['fc_mae_ms']:.3f} m/s) and {dmae(fs)} in fast + slow, but success changes by {dmet(ff)} and {dmet(fs)}. The 3-seed pilot had suggested "
        "an error cut of about 0.18 m/s; it did not hold. The gust-aware arms cost about half a percent of volume for no gain, and <code>nominal+gust</code>, which "
        f"widens the wind margin without any forecast, does the same. The bound explains it: <code>gust_oracle</code> changes success by {dmet(go_f)} (fast) and "
        f"{dmet(go_fs)} (fast + slow). A 30% stronger wind moves the coverage of the chosen settings by only {smin:.2f} to {smax:.2f} pp, so the selector's margin "
        "already absorbs gust risk, and the remaining shortfall comes from canopy interception, nozzle wear and card noise, which a wind forecast cannot see (@fig:fc, @tab:fc).</p>")
    tbl = ('<div class="caption"><b>Table #fc.</b> Wind forecaster arms, learned model, noisy verifier, low + med + high mismatch and all presets pooled. '
           '&Delta; = arm minus forecaster-off on the same passes, 95% paired-bootstrap CI. For fast + slow only two arms are shown. Source: <code>results/forecast_eval.json</code>.</div>'
           + md_table_html(["Loop", "Arm", "Met", "Δ met", "Δ volume", "Wind MAE (m/s)", "Δ wind MAE"], rows, num_from=2, cls="big"))
    fig = (f'<figure class="w70"><img src="{figs["forecast_eval"]}" alt="Forecaster evaluation">'
           '<figcaption><b>Figure #fc.</b> Change in share meeting <i>C</i><sub>req</sub> and in volume against forecaster-off by mismatch level '
           '(filled: fast loop; open: fast + slow; 95% paired CI). The example-pass panel of the source figure is not shown.</figcaption></figure>')
    info = {"ar1_f": ff, "ar1_fs": fs, "go_f": go_f, "go_fs": go_fs, "dmet": dmet, "dmae": dmae, "dvol": dvol, "off_f": off_f}
    return txt + fig + tbl, info


def hybrid_parts() -> tuple[str, dict]:
    md = read_md("hybrid_eval.md")
    sel = dicts(next(t for t in md_tables(section(md, "## Selector on no-mismatch scenarios", "## Closed loop")) if t[0][0] == "model"))
    clt = next(t for t in md_tables(section(md, "### Mismatch med+high", "### Mismatch med")) if t[0][0] == "model")
    cl = dicts(clt)
    off = dicts(next(t for t in md_tables(section(md, "### Split `random`", "### Split `U_gt_5`")) if t[0][0] == "model"))
    shares = [int(x) for x in re.findall(r"(?:coverage|drift) (\d+)%", section(md, "## Offline accuracy", "### Learning curve"))]
    oracle_line = re.search(r"Fair oracle: met ([\d.]+ ± [\d.]+), volume ([\d.]+) GPA", section(md, "### Mismatch med+high", "### Mismatch med"))
    MS, MH, PM = "SprayModel (pure ML)", "hybrid, misspecified base (optimistic)", "physics only, misspecified (optimistic)"
    E = "cov MAE vs exp."
    h = {
        "share_min": min(shares), "share_max": max(shares),
        "off_spray": pick(off, model=MS)[E], "off_hyb_o": pick(off, model=MH)[E],
        "off_hyb_p": pick(off, model="hybrid, misspecified base (pessimistic)")[E],
        "off_phys_o": pick(off, model=PM)[E], "off_phys_p": pick(off, model="physics only, misspecified (pessimistic)")[E],
        "sel_spray": pick(sel, model=MS)["success (sampled)"], "sel_hyb": pick(sel, model=MH)["success (sampled)"],
        "sel_phys": pick(sel, model=PM)["success (sampled)"],
        "oracle_met": oracle_line.group(1) if oracle_line else "?", "oracle_gpa": oracle_line.group(2) if oracle_line else "?",
    }
    for m, k in ((MS, "spray"), (MH, "hyb"), (PM, "phys"), ("hybrid (exact base)", "hybx")):
        for p in ("open", "fast", "fast_slow"):
            h[f"{k}_{p}"] = pick(cl, model=m, policy=p)
    dms = [lo_hi(h[f"hyb_{p}"]["Δ met vs spray (pp)"])[0] for p in ("open", "fast", "fast_slow")]
    dvs = [lo_hi(h[f"hyb_{p}"]["Δ volume vs spray"])[0] for p in ("open", "fast", "fast_slow")]
    h["dmet_rng"] = f"{min(abs(x) for x in dms):.1f} to {max(abs(x) for x in dms):.1f}"
    h["dvol_rng"] = f"{min(abs(x) for x in dvs):.1f} to {max(abs(x) for x in dvs):.1f}"
    met = lambda r: r["met"].split(" ±")[0]  # noqa: E731
    txt = (
        "<p><b>Design (D14).</b> <code>PhysicsResidualModel</code> predicts with a physics base (the simulator's equations without hidden mismatch, at the mean spread factor) "
        "plus a strongly regularized LightGBM residual and a conformalized interval. Because the plant is the simulator, an exact physics base is circular; the honest test "
        "uses misspecified bases (evaporation, drift threshold, spread factor and VMD each off by 10 to 30%). Default model stays <code>spray</code>.</p>"
        f"<p><b>Offline and in the selector the hybrid repairs a wrong physics base.</b> The learned residual removes {h['share_min']} to {h['share_max']}% of the misspecification's "
        f"excess coverage and drift error (four splits, both presets). Coverage MAE against the expected coverage falls from {h['off_phys_o']} / {h['off_phys_p']} pp (physics alone, "
        f"optimistic / pessimistic) to {h['off_hyb_o']} / {h['off_hyb_p']} pp, against {h['off_spray']} pp for <code>SprayModel</code>. In the selector test misspecified physics "
        f"alone meets <i>C</i><sub>req</sub> in {pct(float(h['sel_phys']))}% of scenarios, the hybrid on the same wrong base in {pct(float(h['sel_hyb']))}%, <code>SprayModel</code> in "
        f"{pct(float(h['sel_spray']))}%.</p>"
        f"<p><b>In the closed loop the hybrid is not better than pure ML.</b> With med + high mismatch (20 seeds, noisy verifier; fair oracle met {h['oracle_met']} at {h['oracle_gpa']} GPA) "
        f"the hybrid on a wrong base is {h['dmet_rng']} pp below <code>SprayModel</code> in every policy (CIs exclude zero) at {h['dvol_rng']}% less volume. Its gap recovery with "
        f"<code>fast_slow</code>, {h['hyb_fast_slow']['gap recovery']}, is not distinguishable from <code>SprayModel</code>'s {h['spray_fast_slow']['gap recovery']} (overlapping CIs; not tested paired) and meets the proposal "
        f"criterion ({h['hyb_fast_slow']['volume vs oracle']} volume). Misspecified physics alone collapses in the open loop ({met(h['phys_open'])} met against {met(h['hyb_open'])} for the hybrid) "
        f"but reaches {met(h['phys_fast_slow'])} after five passes of the slow loop, by spraying {h['phys_fast_slow']['volume vs oracle']} more than the fair oracle: the slow-loop offset absorbs "
        f"a smooth physics bias. The exact-base hybrid, the circular upper bound, is not better than <code>SprayModel</code> either ({h['hybx_fast_slow']['Δ met vs spray (pp)']} pp with "
        "<code>fast_slow</code>). Recommendation: keep <code>SprayModel</code>; use the hybrid when a trusted physics model exists but is wrong by 10 to 30% (@tab:hyb).</p>")
    keep = [r for r in clt[1] if not (r[0] in ("physics only (exact base)",) or (r[0] == "hybrid (exact base)" and r[1] != "fast_slow"))]
    cols = [0, 1, 2, 3, 6, 7, 8]
    tbl = ('<div class="caption"><b>Table #hyb.</b> Hybrid predictor in the closed loop, med + high mismatch pooled, 20 seeds, noisy verifier. Gap recovery uses each model\'s own '
           'open loop; volume against the fair oracle; &Delta; met against <code>SprayModel</code> on the same seeds (95% paired-bootstrap CI). The exact-base row is circular. '
           'Source: <code>results/hybrid_eval.md</code>.</div>'
           + md_table_html([clt[0][j] for j in cols], [[r[j] for j in cols] for r in keep], num_from=2, cls="big", widths=[25, 10, 13, 9, 14, 15, 14]))
    return txt + tbl, h


# ----------------------------------------------------------------------------- scorecard
def scorecard(mp, sel, ver, cl, sb, fc, hy, n_sim_tests, chk) -> list[dict]:
    S = []
    add = lambda area, target, result, st, src: S.append(dict(area=area, target=target, result=result, status=st, source=src))  # noqa: E731
    e = load_json("e2e_check.json")
    n = chk["n"]
    app = (f"App checked in a headless browser on {chk['date']}: {n['pass']} of {n['pass'] + n['fail']} checks pass "
           "(every strategy and reader, the replay, the detail tabs and the three views).")
    add("End-to-end demonstration",
        "A simulated field pass runs from prediction to correction without manual steps, and every decision is logged and visualized.",
        f"`python -m coverageai.e2e --real`: {e['segments']}-segment pass with rendered cards and B0 in {e['seconds']} s, mean abs(measured - true) "
        f"{e['mean_abs_meas_minus_true_pp']:.2f} pp (one pass, {e['date']}); every segment logged as a SegmentLog row. {app}",
        "met" if not chk["failed"] else "partial", "`results/e2e_check.json`; `results/app_check.json`")
    add("Simulator and dataset",
        "Outputs follow the encoded trends (coverage rises with volume; drift rises with wind speed, release height, and fine-droplet share) across the M1 operating ranges.",
        f"{n_sim_tests} simulator tests pass, including a monotone sweep for each trend and the physical anchors; full suite: {SUITE['passed']} passed, {SUITE['skipped']} skipped ({SUITE['date']}).",
        "met", "`tests/test_simulator.py`")
    g = mp["_grp"]
    add("Predictive model",
        "Coverage MAE <= 3 pp on held-out conditions and lower than a linear baseline's; error reported on held-out condition regimes; sensitivity checks pass.",
        f"LightGBM {mp['lgb_rand_mae']} pp (random split) vs ridge {mp['ridge_rand_mae']} pp; {', '.join(f(x) for x in g)} pp on three withheld regimes; "
        f"{mp['sens_pass']}/{mp['sens_total']} sensitivity checks pass; noise floor {mp['noise_floor']} pp. No CI (single hold-out).",
        "met" if mp["_cov_random"] <= 3 and mp["_cov_random"] < mp["_ridge_random"] and all(x <= 3 for x in g) and mp["_sens_ok"] else "missed",
        "`results/model_v1.json`")
    c, mf = sel["real"], sel["real"]["fixed_matched_success"]
    ok = c["selector"]["success"] >= 0.9 and c.get("selector_lower_drift_than_matched_fixed") is True
    add("Parameter selection",
        "With no injected mismatch, selected settings meet C_req in >= 90% of scenarios at lower drift risk than the best fixed setting with the same success rate.",
        f"{pct(c['selector']['success'])}% of {sel['n']} scenarios (one draw; {selector_repeats(c['selector']['success'])[1].split(', ')[1]}); drift {f(c['selector']['mean_drift'], 4)} vs {f(mf['mean_drift'], 4)} and "
        f"{f(c['selector']['mean_gpa'], 1)} vs {f(mf['mean_gpa'], 1)} GPA for the matched fixed setting ({_setting(mf['setting'])}, {pct(mf['success'], 0)}%). No CI.",
        "met" if ok else "missed", "`results/selector_eval.json`")
    b0r, b1r, b0s, b1s = ver["b0r"], ver["b1r"], ver["b0s"], ver["b1s"]
    add("Verification: MAE, own synthetic cards", "Coverage MAE <= 2 pp on synthetic cards.",
        f"B0 {f(b0r['mae_pp'])} pp, B1 {f(b1r['mae_pp'])} pp ({b0r['n']} held-out renderer cards).",
        "met" if max(b0r["mae_pp"], b1r["mae_pp"]) <= 2 else "missed", "`results/verification_eval.json`")
    add("Verification: class agreement, own synthetic cards", "Three-class agreement >= 90% on synthetic cards.",
        f"B0 {pct(b0r['class_agreement'])}%, B1 {pct(b1r['class_agreement'])}%.",
        "met" if min(b0r["class_agreement"], b1r["class_agreement"]) >= 0.9 else "missed", "`results/verification_eval.json`")
    sb1 = ver["b1s_bands"]["30-50"]
    add("Verification: Simões synthetic cards (out-of-generator)", "Same synthetic targets: MAE <= 2 pp, agreement >= 90%.",
        f"B0 {f(b0s['mae_pp'])} pp / {pct(b0s['class_agreement'])}%; B1 {f(b1s['mae_pp'])} pp / {pct(b1s['class_agreement'])}%. "
        f"B1 underreads every band; 30-50% band ({sb1['n']} cards) bias {sgn(sb1['bias_pp'], 2)} pp.",
        "partial", "`results/verification_eval.json`")
    t0, t1 = ver["t_b0"], ver["t_b1"]
    t = B1_IDLE_RETIME
    rt = (f"Laptop, busy CPU (upper bound): B0 p95 {f(t0['p95_s'])} s; B1 p95 {f(t1['p95_s'])} s, max {f(t1['max_s'])} s ({t1['n']} cards). "
          f"Desktop re-time, light load (not a laptop): B0 p95 {f(t['b0']['p95_s'])} s; B1 p95 {f(t['b1']['p95_s'])} s, max {f(t['b1']['max_s'])} s.")
    rst = "met" if t0["p95_s"] <= 2 and t1["p95_s"] <= 2 else "missed"
    add("Verification: speed", "<= 2 s per card on a laptop CPU.", rt, rst, "`results/verification_eval.json` (timing); `results/b1_idle_retime.json`")
    add("Verification: real cards", "Coverage MAE <= 5 pp on real cards.",
        "Untested: the annotated real cards (Zenodo 14010262) are restricted; evaluation code is ready.", "blocked", "D9; `results/verification_summary.md`")
    add("Closed loop (fair oracle)",
        "Under injected mismatch, recovers >= 50% of the open-loop-to-oracle gap in requirement-met segments, using <= 10% more volume than the oracle (20 seeds, 95% CI).",
        f"fast + slow: {cl['fs_rec']} recovery, {cl['fs_vol']} volume. fast: {cl['f_rec']} (CI crosses 50%), {cl['f_vol']}. Rerun after a first evaluation that missed, same scenario seeds.",
        "met", "`results/closed_loop_summary.md`")
    add("Closed loop (card-aware oracle, unreachable bound)", "Same criterion against `oracle_card`, which also sees the per-card spread factor.",
        f"fast + slow: {cl['c_fs_rec']} recovery, {cl['c_fs_vol']} volume. The fair oracle itself uses {cl['fair_over_card']} more volume than `oracle_card`. First evaluation (2026-10-18, this reference, first slow loop): fast {cl['first_f_rec']}, {cl['first_f_vol']}; "
        f"fast + slow {cl['first_fs_rec']}, {cl['first_fs_vol']}.",
        "missed", "`results/closed_loop_summary.md`")
    s, b = sb["s"], sb["b"]
    DD, DS = "d drift vs off [95% CI]", "d success vs off [95% CI]"
    add("Extension: travel speed (D11)", "No proposal target. Adopt by default only if success holds and drift or volume falls.",
        f"Coarse grid ({s['boom_grid'].replace('&ndash;', '-')}), 200 paired scenarios, learned selector: success {ci_pp(s['spr_speed'][DS])}, drift {s['spr_speed'][DD]}; "
        f"nominal: success {ci_pp(s['nom_speed'][DS])}, drift {s['nom_speed'][DD]}. Shipped 2 km/h grid, open loop, learned: success {s['fine_off']} to {s['fine_on']} "
        f"(single draw, no CI). Closed loop: 3-seed pilot {s['pilot_off']} to {s['pilot_on']}; indirect 20-seed evidence "
        f"with the rule, off to on: {s['SP']['v1_rule_off']} to {s['SP']['v1_rule_on']} (seeds 0-19) and {s['SP']['v2_rule_off']} to {s['SP']['v2_rule_on']} (seeds 100-119), trained feedback "
        f"{s['SP']['v1_tr_off']} to {s['SP']['v1_tr_on']} and {s['SP']['v2_tr_off']} to {s['SP']['v2_tr_on']}. No paired on/off CI. Not adopted.",
        "incon", "`results/boom_control_eval.md` (`speed` variant); `results/speed_control_eval.md`")
    add("Extension: boom height (D12)", "No proposal target. Same adoption rule.",
        f"Open loop, height alone: drift {b['spr_h'][DD]} (learned). Closed loop, fast, speed+height: met {ci_pp(b['fast_med_speed+height']['d frac_met'])} (med), "
        f"{ci_pp(b['fast_high_speed+height']['d frac_met'])} (high), GPA {ci_r(b['fast_med_speed+height']['d GPA'])} (med). Fair oracle, height alone: drift "
        f"{b['oracle_high_height']['d drift']} (high), met {ci_pp(b['oracle_high_height']['d frac_met'])}.",
        "neg", "`results/boom_control_eval.md`")
    dmet, dmae = fc["dmet"], fc["dmae"]
    add("Extension: wind forecaster (D13)", "No proposal target. Adopt only if it raises the share meeting C_req.",
        f"AR(1): wind MAE {dmae(fc['ar1_f'])} (fast), success {dmet(fc['ar1_f'])}; fast + slow {dmet(fc['ar1_fs'])}. "
        f"Bound `gust_oracle`: {dmet(fc['go_f'])} (fast).",
        "neg", "`results/forecast_eval.json`, `results/forecast_eval.md`")
    add("Extension: hybrid physics + ML predictor (D14)", "No proposal target. Adopt only if better than `SprayModel` in the closed loop.",
        f"Misspecified base, fast_slow: {hy['hyb_fast_slow']['met'].split(' ±')[0]} met vs {hy['spray_fast_slow']['met'].split(' ±')[0]} "
        f"({hy['hyb_fast_slow']['Δ met vs spray (pp)']} pp), recovery {hy['hyb_fast_slow']['gap recovery']} vs {hy['spray_fast_slow']['gap recovery']}, "
        f"volume {hy['hyb_fast_slow']['Δ volume vs spray']} vs SprayModel.",
        "neg", "`results/hybrid_eval.md`")
    return S


def scorecard_html(S) -> str:
    rows = "".join(f"<tr><td>{_cell(r['area'])}</td><td>{_cell(r['target'])}</td><td>{_cell(r['result'])}</td>"
                   f"<td>{status(r['status'])}</td></tr>" for r in S)
    return ('<table class="score"><thead><tr><th style="width:15%">Criterion</th><th style="width:28%">Target (proposal Table 1, verbatim)</th>'
            '<th style="width:46%">Result (95% CI where one exists)</th><th style="width:11%">Status</th></tr></thead><tbody>' + rows + "</tbody></table>")


def negative_results(cl, ver, sb, fc, hy) -> list[str]:
    b = sb["b"]
    b1r, b1s = ver["b1r"], ver["b1s"]
    G = cl["G"]
    return [
        f"**The first closed-loop evaluation missed the criterion** (2026-10-18): fast {cl['first_f_rec']} recovery at {cl['first_f_vol']} volume, fast + slow {cl['first_fs_rec']} at {cl['first_fs_vol']}. "
        "The reference and the slow loop were redesigned after it, and the rerun uses the same scenario seeds (Section 6).",
        f"**Feedback lowers the share on target when there is no or little mismatch.** Against the open loop: none {G['fast_none']} (fast) and {G['fast_slow_none']} (fast + slow); "
        f"low {G['fast_low']} and {G['fast_slow_low']} (Section 6).",
        f"**Feedback raises drift at high mismatch**: fast + slow {G['drift_fs_high']} of sprayed volume against the open loop (Section 6).",
        f"**Prediction-error variance does not shrink pass after pass.** The within-pass residual variance stays at {cl['var_min']} to {cl['var_max']} pp^2 in every pass and at every mismatch "
        "level, including none (Section 6).",
        f"**B1 is less safe outside the generator than on our own cards.** MAE {f(b1r['mae_pp'])} pp and {pct(b1r['class_agreement'])}% class agreement on renderer cards, "
        f"but {f(b1s['mae_pp'])} pp and {pct(b1s['class_agreement'])}% on the Sim\u00f5es synthetic cards; class agreement misses 90% for both readers. Real-card accuracy is unknown.",
        f"**Stain statistics are not accurate**, although the coverage targets are met on our own cards. Median relative errors of count / density / Dv0.5: {ver['stain']} (Section 4.6).",
        f"**The wind forecaster does not help**: success {fc['dmet'](fc['ar1_f'])} with AR(1), {fc['dmet'](fc['go_f'])} with a perfect gust forecast (Section 8.3).",
        f"**Boom height trades success for drift and volume**: speed + height in the fast loop {ci_pp(b['fast_med_speed+height']['d frac_met'])} (med) and "
        f"{ci_pp(b['fast_high_speed+height']['d frac_met'])} (high) of segments on target; height alone raises open-loop drift (Section 8.2).",
        f"**The hybrid predictor is not better than pure ML in the closed loop**: {hy['hyb_fast_slow']['Δ met vs spray (pp)']} pp met with `fast_slow` (Section 8.4).",
        f"**The first slow-loop design hurt**: {cl['abl_w30']['gap recovery']} recovery in the ablation cell (Section 6, D16).",
        f"**The volume target is missed against the card-aware oracle**: fast + slow {cl['c_fs_vol']}; the fair oracle itself uses {cl['fair_over_card']} more (Section 6).",
        f"**The fast loop alone does not clear the recovery target with confidence**: {cl['f_rec']} (Section 6).",
        f"**Image-based card readers are inconclusive in the closed loop**: 5 seeds give {cl['abl_b0']['gap recovery']} (B0) and {cl['abl_b1']['gap recovery']} (B1) recovery. "
        "No evaluation run has exercised re-treatment.",
    ]


# ----------------------------------------------------------------------------- AI log and decisions
def ai_log() -> tuple[int, str]:
    p = ROOT / "Docs" / "ai_usage_log.md"
    if not p.exists():
        return 0, ""
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\| 20\d\d-", ln):
            cells = [x.strip() for x in ln.strip().strip("|").split("|")]
            rows.append(cells[:3] + [" | ".join(cells[3:])])
    rows.sort(key=lambda r: r[0][:10])          # display only; the log keeps its own order
    body = "".join(f"<tr><td>{_cell(r[0])}</td><td>{_cell(r[1])}</td><td>{_cell(r[2])}</td><td>{_cell(r[3])}</td></tr>" for r in rows)
    return len(rows), ('<table class="ailog"><thead><tr><th style="width:8.5%">Date</th><th style="width:17%">Work package</th><th style="width:23.5%">Model</th>'
                       '<th>Output</th></tr></thead><tbody>' + body + "</tbody></table>")


def n_decisions() -> int:
    p = ROOT / "Docs" / "decisions.md"
    return len(re.findall(r"^\| D\d+ ", p.read_text(encoding="utf-8"), re.M))


# ----------------------------------------------------------------------------- numbering
def number_captions(doc: str) -> str:
    counts = {"Table": 0, "Figure": 0}
    keys: dict[str, str] = {}

    def cap(m):
        kind, key = m.group(1), m.group(2)
        counts[kind] += 1
        keys[f"{kind[:3].lower()}:{key}"] = f"{kind} {counts[kind]}"
        return f"<b>{kind} {counts[kind]}.</b>"

    doc = re.sub(r"<b>(Table|Figure) #(\w+)\.</b>", cap, doc)
    doc = re.sub(r"@(tab|fig):(\w+)", lambda m: keys.get(f"{m.group(1)}:{m.group(2)}", f"??{m.group(0)}??"), doc)
    doc = re.sub(r"Table #(\w+)", lambda m: keys.get(f"tab:{m.group(1)}", f"??{m.group(0)}??"), doc)
    return doc


MOVED = ("verifyall", "clabl", "boom", "fc", "hyb", "late_v2off", "late_v2cl", "late_fbpair", "late_cal")
MOVED_FIGS = ("parity", "clvol", "slow", "bias", "fc")


def move_to_appendix(doc: str) -> str:
    """Move the detail tables in MOVED (caption and table) to Appendix B, in document order."""
    out = []
    for key in MOVED:
        m = re.search(rf'<div class="caption"><b>Table #{key}\..*?</table>', doc, re.S)
        if not m:
            raise SystemExit(f"table {key} not found")
        out.append(m.group(0))
        doc = doc[:m.start()] + doc[m.end():]
    for key in MOVED_FIGS:
        m = re.search(rf'<figure(?:(?!</figure>).)*<b>Figure #{key}\..*?</figure>', doc, re.S)
        if not m:
            raise SystemExit(f"figure {key} not found")
        out.append(m.group(0))
        doc = doc[:m.start()] + doc[m.end():]
    return doc.replace("{{appendix_tables}}", "".join(out))


def number_citations(doc: str) -> str:
    """[R:a,b] -> [1,2], numbered by first citation; the reference list is sorted to match."""
    doc = doc.replace("[XGB]", "[R:xgb]")
    m = re.search(r'(<ol class="refs">)(.*?)(</ol>)', doc, re.S)
    refs = {k: v.strip() for k, v in re.findall(r'<li data-key="(\w+)">(.*?)</li>', m.group(2), re.S)}
    order: list[str] = []
    cited = re.compile(r"\[R:([\w,]+)\]")
    for c in cited.finditer(doc):
        order += [k for k in c.group(1).split(",") if k not in order]
    unknown, uncited = sorted(set(order) - set(refs)), sorted(set(refs) - set(order))
    if unknown or uncited:
        raise SystemExit(f"references: unknown keys {unknown}, never cited {uncited}")
    doc = doc[:m.start(2)] + "\n" + "\n".join(f"<li>{refs[k]}</li>" for k in order) + "\n" + doc[m.end(2):]
    return cited.sub(lambda c: "[" + ",".join(str(n) for n in sorted(order.index(k) + 1 for k in c.group(1).split(","))) + "]", doc)


def add_toc(doc: str, pages: dict[str, int] | None = None) -> str:
    """Give every h2 an id and fill {{toc}}; page numbers once a first PDF has been read."""
    items: list[tuple[str, str]] = []

    def h2(m):
        items.append((f"sec{len(items) + 1}", m.group(2)))
        return f'<h2 id="{items[-1][0]}"{m.group(1)}>{m.group(2)}</h2>'

    doc = re.sub(r"<h2([^>]*)>(.*?)</h2>", h2, doc)
    toc = "".join(f'<a href="#{i}"><span>{t}</span><span>{(pages or {}).get(i, "&nbsp;&nbsp;")}</span></a>' for i, t in items)
    return doc.replace("{{toc}}", f'<div class="toc">{toc}</div>')


def toc_pages(pdf: Path) -> dict[str, int]:
    """Section id -> page number, from the named destinations of the PDF that Edge printed."""
    raw = pdf.read_bytes()
    kids: list[str] = []
    objs = {m.group(1): m.group(2) for m in re.finditer(rb"(?:^|\n)(\d+) 0 obj\r?\n(.*?)endobj", raw, re.S)}

    def walk(n: bytes) -> None:
        body = objs[n]
        k = re.search(rb"/Kids\s*\[(.*?)\]", body, re.S)
        if k:
            for c in re.findall(rb"(\d+) 0 R", k.group(1)):
                walk(c)
        else:
            kids.append(n.decode())

    root = next(n for n, b in objs.items() if re.search(rb"/Type\s*/Pages\b", b) and not re.search(rb"/Parent", b))
    walk(root)
    return {m.group(1).decode(): kids.index(m.group(2).decode()) + 1
            for m in re.finditer(rb"/(sec\d+)\s*\[\s*(\d+) 0 R", raw) if m.group(2).decode() in kids}


def count_tests_and_lines() -> tuple[int, int, int]:
    n_tests = sum(len(re.findall(r"^\s*(?:async )?def test_", p.read_text(encoding="utf-8"), re.M)) for p in (ROOT / "tests").glob("test_*.py"))
    sim_tests = len(re.findall(r"^def test_", (ROOT / "tests" / "test_simulator.py").read_text(encoding="utf-8"), re.M))
    lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in (ROOT / "src" / "coverageai").rglob("*.py"))
    return n_tests, sim_tests, lines


def pdf_pages(p: Path) -> int:
    data = p.read_bytes()
    n = len(re.findall(rb"/Type\s*/Page[^s]", data))
    m = re.findall(rb"/Type\s*/Pages[^>]*?/Count\s+(\d+)", data)
    return max([n] + [int(x) for x in m])


# ----------------------------------------------------------------------------- the application
def app_check() -> dict:
    """results/app_check.json (experiments/report_screenshots.py) in the form the report needs."""
    d = load_json("app_check.json")
    checks = d["checks"]
    by = {c["id"]: c for c in checks}
    n = {"pass": sum(c["result"] == "pass" for c in checks), "fail": sum(c["result"] == "fail" for c in checks)}
    return {"d": d, "by": by, "n": n, "date": d["date"], "failed": [c for c in checks if c["result"] == "fail"],
            "other": [c for c in checks if c["result"] not in ("pass", "fail")],
            "kpi": d["screenshot_setup_run"]["kpis"], "warn": d["screenshot_setup_run"].get("warnings", []),
            "kpi0": d["default_setup_run"]["kpis"], "warn0": d["default_setup_run"].get("warnings", [])}


def kpi_text(s) -> str:
    """A KPI tile as the browser printed it, on one line."""
    if isinstance(s, dict):
        s = " ".join(str(v) for v in s.values())
    s = re.sub(r"(?<=\d)(?=gal)", " ", str(s))
    return html.escape(re.sub(r"\s+", " ", str(s))).strip()


def app_section(figs, chk, late) -> str:
    s = chk["d"]["screenshot_setup"]
    u = s["url_parameters"]
    k, k0 = chk["kpi"], chk["kpi0"]
    sec = s["section_shown"]
    noz = html.escape(u["nozzle"])
    cap = (f"Simulated run: gusty afternoon, seed {u['seed']}, medium hidden surprises, Model + card feedback, {noz} held, target rate 20 gal/acre, "
           "B0 card reader")

    def fig(stem, key, text, width=None):
        w = f' style="max-width:{width}%"' if width else ""
        return (f'<figure><img src="{figs["app_" + stem]}" alt="App screenshot: {stem.replace("_", " ")}"{w}>'
                f'<figcaption><b>Figure #{key}.</b> {text}</figcaption></figure>')

    fb = SHOT_FEEDBACK
    if not k["Sections on target"].startswith(f'{fb["met_with"]} / {fb["n"]}'):
        raise SystemExit("SHOT_FEEDBACK does not match app_check.json: read the new app_feedback_tab.png")
    eye = ("boom height is in inches on the dashboard and in meters elsewhere; in windows narrower than about 1500 px some legends, cards and the wind compass overlap or are cut off; "
           "the comparison table scrolls sideways and its bar chart cuts the longest strategy name; the Feedback loop tab cuts the title of one chart; the dashboard uses a Streamlit call that is marked as deprecated")
    if not any("inches" in x for x in chk["d"]["seen_by_eye"]):
        raise SystemExit("app_check.json seen_by_eye changed: update the display limits in app_section()")
    over = fig("field_overview", "appover", "The Field run view. Left: sidebar with the Run button, weather, machine setup, model selection, and model and card reader. Top: view tabs and live dashboard "
               "(conditions and setup, animated field, correction panel, five readouts). Middle: tiled replay with field map (A), coverage (B), weather and controller response (C), drift (C2), feedback (D), and "
               f"the paper card with the loop rows under it. Bottom: run totals. {cap}. Section {sec} of 40.")
    n_rec, n_below = int(k["Recommendations"].split(" ")[0]), fb["n"] - fb["met_with"]
    avg = {x: [float(v) for v in re.findall(r"([\d.]+)%", kk["Average coverage"])] for x, kk in (("shot", k), ("default", k0))}
    read_txt = (f"The calibrated B0 reading averaged {avg['shot'][1] - avg['shot'][0]:+.1f} pp against the actual coverage ({avg['shot'][1]:g}% read, {avg['shot'][0]:g}% true). {n_below} sections were below the target, "
                f"but only {n_rec} card read below it. In the default run of Section 7.4 the cards read {avg['default'][1]:g}% against {avg['default'][0]:g}%.")
    miss = [w for w in chk["warn0"] if "could not reach the target rate" in w]
    if not miss:
        raise SystemExit("app_check.json: the default Field run no longer warns about its rate; rewrite Section 7.4")
    warn_txt = re.sub(r"section 1 \(closest.*?\d+ more\. ", "[...] ", miss[0])
    t = chk["d"]["timings"]
    sec_txt = {r: re.search(r"([\d.]+)\s*s", v["run again"]) for r, v in t.items()}
    times = ", ".join(f"{float(m.group(1)):g} s ({lab})" for r, lab in (("perfect", "perfect reading"), ("b0", "classic image analysis"), ("b1", "U-Net"))
                      if (m := sec_txt.get(r)))
    n = chk["n"]
    files = ", ".join(f"<code>{x}</code>" for x in chk["d"]["uncommitted_code_files"])
    bad = ("" if not chk["failed"] else " Failed: " + "; ".join(html.escape(c["what"]) for c in chk["failed"]) + ".")
    other = ("" if not chk["other"] else " Partly checked: " + "; ".join(html.escape(c["what"]) for c in chk["other"]) + ".")
    kp = "; ".join(f"{html.escape(a)}: {kpi_text(v)}" for a, v in k.items())
    kp0 = "; ".join(f"{html.escape(a)}: {kpi_text(v)}" for a, v in k0.items())
    return f"""
<p>The Streamlit app (<code>app/main.py</code>) is the project's product: it runs a simulated pass and shows every decision. It calls a field segment a <i>section</i>, and it uses the strategy names of @tab:policies. Every value on screen is simulated. A single app run is an illustration and not a result; the results are in Sections 6 and 8. Some captions use the app's words <i>hidden surprises</i> for mismatch.</p>
<h3>7.1 Three views</h3>
<p>The app has three views: <b>Field run</b>, <b>Compare strategies</b> and <b>Nozzle lab</b>. One rule holds for all (D23): the sidebar holds the inputs of the view on screen, with one Run button on top where a run is needed, and the main area holds results. A quantity has one name, one number and one definition in every view. Travel speed is in mph, wind in m/s.</p>
<p><b>Field run inputs</b> (@fig:appover, left). <i>Weather Conditions</i> picks one of the six presets. <i>Machine setup</i> holds the nozzle by product code, the target spray rate, the target speed and pressure, and the starting boom height. <i>Model selection</i> holds the seed, the hidden surprises, the strategy, the target coverage, the priority between less water and less drift, and the rate tolerance. Below are the coverage predictor and the card reader, and an expander with the wind forecast, reader calibration and card feedback options.</p>
<p><b>One nozzle and a target rate.</b> A boom carries one nozzle for a field, so the app holds the chosen nozzle (D19, D35). A target rate always lets the controller move pressure, speed and boom height (D42). It first searches within 25% of the pressure and speed setpoints, then widens pressure (to the nozzle's chart), then speed (to the legal range), then both. Boom height can change for coverage and drift, but it does not change the rate. If no setting reaches the rate within the tolerance, the pass runs at the closest rate and the app warns. The single best nozzle strategy cannot hold a rate, so a Field run with it is blocked with a message.</p>
<p><b>What the app turns on that the library does not.</b> (1) One held nozzle. (2) A target rate in the Field run. (3) Trained card feedback for Model + card feedback (D31). (4) Correction of the card reader's known mean error (D30). (5) For the learning strategy, the replayed pass runs on the same field as the other strategies, after three learning passes (D24). The library defaults, used for Section 6, have none of these. The evidence for (3) and (4) is in Section 8.6; it used a model-picked nozzle and a free rate, not this Field run. (1) and (2) have no multi-seed evaluation.</p>
<h3>7.2 One pass in the Field run</h3>
<p>The figures follow one simulated pass and one section of it. {cap}. The other inputs are the app's defaults. The nozzle is the only change from the defaults: the first of three named candidates for which a model-only plan without hidden surprises reached the rate and expected to meet the 30% target in all 40 sections. The candidates were tried in order, and the pass with hidden surprises had not been run when the choice was made. The listing used for this choice also printed simulated outcomes without hidden surprises; they were seen but not used.</p>
<p><b>Dashboard: predict, select and apply (O1, O2).</b> The dashboard (@fig:appdash) puts conditions and setup on the left, an animated sprayer that reveals the simulated coverage in the center, and a correction panel on the right with the applied speed, height and pressure, the card reading and its distance from the goal, the predicted drift and the advice. Five round readouts below show pressure, speed, rate, boom height and card coverage, each with its difference from the target. One play bar drives all of it. Colors between sections are a visual blend and not model output.</p>
{over}
{fig("field_dashboard", "appdash", f"Live dashboard at section {sec}: setup, simulated field, correction panel and the five readouts with their differences from the targets. {cap}. The pass is paused; the sprayer is the red block.")}
<p><b>Replay: verify and close the loop (O3, O4).</b> The tiled replay (@fig:appreplay) has its own timeline. It shows the field map, the rendered card of the section with the outline the reader found, and panels for coverage, weather, drift and feedback. Under the card, rows follow the section round the loop: the model's prediction with its 80% range and drift; the correction applied; what that correction is based on; the card reading and the actual coverage; the error the next correction learns from (reading minus raw prediction); the setting and what changed in it; and, in the <i>Without feedback</i> row, the setting Model only would have chosen on the same field and the coverage it would have had (D33).</p>
<p><b>Result of this pass.</b> {kp}. {read_txt} In this pass feedback changed {fb["changed"]} of {fb["n"]} settings, and the number of sections on target was the same with feedback ({fb["met_with"]}) as Model only would have had on the same field ({fb["met_without"]}). The figures show how the loop works, not a benefit of feedback.</p>
<h3>7.3 Comparison, detail tabs and Nozzle lab</h3>
<p><b>Compare strategies</b> (@fig:appcmp) runs several strategies on the same simulated field or on 1 to 20 seeds, with bootstrap intervals and paired differences against the fair oracle (D25). It has its own nozzle input; by default the model picks one nozzle per field (D46). It has no target rate. Unless "Read card images" is on, an image reader is replaced by the true coverage. In the picture, Model + card feedback equals Model only, and both equal the fair oracle near the ceiling, so these five fields leave nothing for feedback within the pass to recover. The learning strategy is slightly higher, with an interval that starts at zero.</p>
<p>Picking a section in the replay opens it in <b>Section detail</b> (@fig:appdetail): the loop step by step, the conditions, the setting and the full-size card. <b>Recommendations</b> lists each section whose card read below the target, with the smallest change of pressure, speed or boom height that the model expects to close the gap (D20). <b>Setting changes</b> lists where the setting moved, and <b>Previous run</b> compares inputs and results with the run before. <b>All numbers</b> has one row per section and two CSV downloads. The learning strategy adds a tab on learning between passes.</p>
{fig("field_replay", "appreplay", f"Tiled replay paused at section {sec}, with the paper card and the loop rows under it. Grey rings in panel B mark sections where Model only would have chosen another setting. {cap}.")}
{fig("compare", "appcmp", f"Compare strategies: {html.escape(s['compare'])}. Simulated, for exploring only; these seeds overlap the evaluation seeds and are not a result of this report. The drift chart and the last three table columns are not shown. The screenshot script lifted the app's page width limit for this picture. The app cuts one strategy name in the chart.")}
{fig("section_detail", "appdetail", f"Section detail for section {sec}. {cap}.", 78)}
<p>The <b>Feedback loop</b> tab (@fig:appfb) charts prediction, correction, reading and drift, writes out what a correction is based on, and totals what feedback changed.</p>
{fig("feedback_tab", "appfb", f"Feedback loop tab (drift chart and tables cropped out): coverage and correction over the pass, the basis of the correction, and what feedback changed against Model only on the same field. In this run it changed few settings. {cap}.", 85)}
<p>The <b>Nozzle lab</b> (@fig:applab) shows one nozzle setting in ideal conditions (no gusts, canopy or wear): droplet animation, coverage against pressure, drift against crosswind, and droplet sizes. It recomputes when an input changes.</p>
{fig("nozzle_lab", "applab", "Nozzle lab with its default inputs: one nozzle in ideal simulated conditions, summary tiles and droplet animation (first tab). The screenshot's second capture, the tab with the coverage and drift curves, is not shown.", 62)}
<h3>7.4 What the app does and does not show</h3>
<ul>
<li><b>The default Field run does not reach its target, and the app says so.</b> With no input changed (TP6501 at 20 gal/acre, 30% coverage), no setting reaches the rate. The page warns: &ldquo;{html.escape(warn_txt)}&rdquo; The run totals were: {kp0}. With no setting near the target, card feedback has little to act on.</li>
<li><b>App runs are single runs.</b> They show how the loop works. They are not evidence of how well it works.</li>
<li><b>The target-rate Field run has no multi-seed evaluation</b> (Section 8.7), and neither do the held nozzle (D19) or the recommendations (D20).</li>
<li><b>No operator usability test was done.</b></li>
<li><b>Known display limits</b> (seen by eye on the check day): {eye}.</li>
</ul>
<p><b>Browser check.</b> On {day(chk["date"])} a script drove the app (commit {chk["d"]["commit"][:7]} plus uncommitted changes in {files}) in a headless browser and recorded {n["pass"]} of {n["pass"] + n["fail"]} checks as passed.{bad}{other} They cover every strategy (the single best nozzle strategy is correctly blocked), all four card readers, the six weather presets, an unreachable rate and its warning, dashboard play and scrub, section selection, the loop rows, all detail tabs and CSV downloads, the comparison with one and several seeds, the nozzle lab, URL inputs, and console and server errors. Pass times shown by the app for 40 sections with paper cards, on the second run: {times}. Source: <code>results/app_check.json</code>.</p>
"""


def closed_loop_high() -> dict[str, str]:
    """Share of segments meeting C_req at high mismatch, all presets (results/closed_loop_table.csv)."""
    import csv
    with open(RESULTS / "closed_loop_table.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["model"] == "spray" and r["mismatch"] == "high" and r["preset"] == "ALL"]
    return {f"{k}_met_high": f"{100 * float(next(r for r in rows if r['policy'] == p)['frac_met']):.0f}%" for k, p in (("open", "open"), ("fs", "fast_slow"))}


def score_counts(S) -> str:
    c = {k: sum(r["status"] == k for r in S) for k in STATUS_LABEL}
    words = [("met", "target satisfied (inside the simulator)"), ("partial", "some sub-targets met"), ("missed", "target not reached"),
             ("blocked", "waits for data access"), ("neg", "evaluated, negative result, not adopted"), ("incon", "evidence too weak either way"),
             ("pos", "evaluated, small gain, not a default"), ("app", "on in the app, off in the library"), ("noeval", "no multi-seed evaluation quoted")]
    return (f"Of {len(S)} rows: " + "; ".join(f'{c[k]} {status(k)} ({w})' for k, w in words if c[k]) + ".")


# ----------------------------------------------------------------------------- summary
def summary_text(mp, sel, ver, cl, info, high) -> str:
    c = sel["real"]
    b0r, b1r, b1s = ver["b0r"], ver["b1r"], ver["b1s"]
    return (
        "<p>We built the closed loop of the proposal end to end and evaluated it inside a physics-informed simulator. A learned model predicts coverage and drift, a selector "
        "picks the nozzle setting, a reader measures coverage on a simulated water-sensitive-paper (WSP) card, and the error corrects the next segment (fast loop) and the "
        "model between passes (slow loop). The app lets a user run a pass and follow every decision.</p>"
        f"<p><b>The closed-loop criterion is met against a fair oracle</b>, a reference that knows the hidden mismatch but not the per-card noise. The fast + slow loop recovers "
        f"{cl['fs_rec']} of the gap between the model alone and that oracle, at {cl['fs_vol']} volume (target &ge; 50%, &le; +10%; brackets: 95% CI, 20 seeds). At high mismatch "
        f"it meets the coverage requirement in {high['fs_met_high']} of segments, against {high['open_met_high']} for the model alone. Against an oracle that also sees the card "
        f"noise, which no controller can know, the volume half is missed ({cl['c_fs_vol']}). A first evaluation against that oracle had missed the criterion; the reference and the slow loop were "
        "redesigned after it and the rerun used the same scenario seeds, so it is not blind to that result. With no mismatch, and for the fast loop also at low mismatch, feedback slightly lowers the share on target. The main closed-loop results use a measurement-error proxy calibrated to the classical "
        "reader B0; direct image-based closed-loop runs with B0 and the U-Net reader B1 are preliminary.</p>"
        f"<p><b>Components.</b> The model ({mp['lgb_rand_mae']} pp error, linear baseline {mp['ridge_rand_mae']} pp), the selector (scenarios on target: {selector_repeats(c['selector']['success'])[1]}; "
        f"lower drift than the matched fixed setting) and card reading on our own cards (B0 {f(b0r['mae_pp'])} pp, B1 {f(b1r['mae_pp'])} pp) meet their targets. On cards "
        f"from another generator B1 reads with {f(b1s['mae_pp'])} pp error but {pct(b1s['class_agreement'])}% class agreement (target 90%). The real-card criterion is untested, "
        "because the annotated cards are restricted.</p>"
        "<p><b>Extensions.</b> Boom height, a wind forecaster and a hybrid predictor gave negative results; travel speed is inconclusive. A larger GPU-trained model raises the "
        f"share of segments on target by {info['v2_fast_met']} (fast loop) and stays opt-in. A trained feedback model with a calibrated reader raises it by {info['fb_ontarget']} on "
        f"held-out seeds, with a drift change of {info['fb_drift']} of sprayed volume, and is used in the app only. Holding a fixed application rate is built and in the app, but has no multi-seed result we can "
        "quote. <b>All results come from simulation and none is field validation.</b></p>")


# ----------------------------------------------------------------------------- main
def build(do_pdf: bool = True) -> None:
    B1_IDLE_RETIME.update(idle_retime())
    SUITE.update(load_json("test_suite.json"))
    sys.path.insert(0, str(HERE))
    import late_extensions
    figs = prep_figures()
    need = ["sim_trends", "model_parity", "wsp_examples", "b0_parity", "b1_parity_left", "selector_tradeoff", "closed_loop_met_spray",
            "closed_loop_volume_drift", "bias_trace_spray", "slow_loop_spray", "forecast_eval"] + [f"app_{k}" for k in APP_FIGS]
    missing = [k for k in need if k not in figs]
    if missing:
        raise SystemExit(f"missing figures in experiments/figures: {missing}")
    mp = model_parts()
    sp = simoes_parts()
    sel_html, sel = selector_block(figs)
    ver_html, ver = verification_block(figs)
    cl_html, cl = closed_loop_parts(figs)
    speed_html, boom_html, sb = speed_boom_parts()
    fc_html, fc = forecast_parts(figs)
    hy_html, hy = hybrid_parts()
    late = late_extensions.late_parts(sys.modules[__name__], figs)
    late = {k: v.replace("LightGBM [15]", "LightGBM [R:lightgbm]") if isinstance(v, str) else v for k, v in late.items()}
    sel_html, ver_html, cl_html, speed_html, boom_html, fc_html, hy_html = (
        re.sub(r"(?<![\w.=-])-(?=\d)", "&minus;", x) for x in (sel_html, ver_html, cl_html, speed_html, boom_html, fc_html, hy_html))
    chk = app_check()
    n_tests, sim_tests, src_lines = count_tests_and_lines()
    n_ai, ai_table = ai_log()
    S = scorecard(mp, sel, ver, cl, sb, fc, hy, sim_tests, chk) + late["scorecard"]
    neg = negative_results(cl, ver, sb, fc, hy) + late["negatives"]
    high = closed_loop_high()
    from coverageai import catalog, contracts
    n_catalog = len((ROOT / "data" / "catalog" / "nozzles.csv").read_text(encoding="utf-8").strip().splitlines()) - 1
    from coverageai.config import spec
    from coverageai.feedback import FALLBACK_DAMPING, SLOW_PRIOR_SD_PP
    fbk = spec()["feedback"]
    ed = fbk["regime_bins"]["u_cross_ms"]
    bins = ", ".join(f"{a:g}&ndash;{b:g}" for a, b in zip(ed[:-2], ed[1:-1])) + f" and above {ed[-2]:g} m/s"
    groups = "; ".join(f"{g}: {', '.join(c)}" for g, c in fbk["regime_bins"]["droplet_group"].items())
    vals = {
        "fb_alpha": f"{fbk['alpha']:g}", "fb_clip": f"{fbk['bias_clip_pp']:g}", "fb_warm": str(fbk["warmup_cards"]), "fb_bins": bins, "fb_groups": groups,
        "fb_damp": f"{100 * FALLBACK_DAMPING:.0f}", "fb_prior": f"{SLOW_PRIOR_SD_PP:g}", "sel_lambda": f"{spec()['selector']['lambda']:g}",
        "sel_range": selector_repeats(sel["real"]["selector"]["success"])[1], "first_f_rec": _cell(cl["first_f_rec"]), "first_f_vol": _cell(cl["first_f_vol"]),
        "first_fs_rec": _cell(cl["first_fs_rec"]), "first_fs_vol": _cell(cl["first_fs_vol"]), "fast_none": _cell(cl["G"]["fast_none"]),
        "n_ext_rows": str(sum(r["area"].startswith("Extension") for r in S)),
        "build_date": date.today().strftime("%B %d, %Y").replace(" 0", " "),
        "summary_text": summary_text(mp, sel, ver, cl, late["info"], high),
        "src_lines": f"{src_lines:,}", "n_tests": str(n_tests), "sim_tests": str(sim_tests), "suite_text": suite_text(),
        "schema_version": contracts.SCHEMA_VERSION, "n_catalog": str(n_catalog),
        "n_nozzles": str(sum(len(catalog.sizes(x)) for x in catalog.families())),
        "gpa_example": f"{5940 * 0.40 / (5 * 20):.2f}",
        "anchor_rows": anchor_rows(),
        "selector_block": sel_html, "verification_block": ver_html, "closed_loop_block": cl_html,
        "speed_block": speed_html, "boom_block": boom_html, "forecast_block": fc_html, "hybrid_block": hy_html,
        "v2_block": late["v2_block"], "feedback_block": late["feedback_block"], "rate_block": late["rate_block"],
        "app_section": app_section(figs, chk, late),
        "scorecard_table": scorecard_html(S), "score_counts": score_counts(S),
        "neg_list": "".join(f"<li>{_cell(x)}</li>" for x in neg),
        "ai_log_rows": str(n_ai), "ai_log_table": ai_table, "n_decisions": str(n_decisions()),
        "fs_rec": cl["fs_rec"], "fs_vol": cl["fs_vol"], "fair_over_card": cl["fair_over_card"],
        "b1s_mae": f(ver["b1s"]["mae_pp"]), "b1s_agree": pct(ver["b1s"]["class_agreement"]),
        "b0s_mae": f(ver["b0s"]["mae_pp"]), "b0s_agree": pct(ver["b0s"]["class_agreement"]),
        **high, **sp, **{k: v for k, v in mp.items() if not k.startswith("_")},
        **{f"fig_{k}": v for k, v in figs.items()},
    }
    doc = (HERE / "template.html").read_text(encoding="utf-8")
    for _ in range(2):
        doc = re.sub(r"\{\{(\w+)\}\}", lambda m: str(vals[m.group(1)]) if m.group(1) in vals else m.group(0), doc)
    left = sorted(set(re.findall(r"\{\{(\w+)\}\}", doc)) - {"toc", "appendix_tables"})
    if left:
        raise SystemExit(f"unfilled placeholders: {left}")
    head, logpart = doc.split('<h2>Appendix A', 1)
    for a, b in (("noisy verifier", "noisy reader"), ("perfect verifier", "perfect reader"), ("Rendered-card verifiers", "Image-based card readers"), ("verifier=", "reader="), (">verifier<", ">reader<")):
        head = head.replace(a, b)
    head = re.sub(r"(?<!, )(?<!\[)(?:&minus;|\u2212)(0\.0+)(?!\d)", r"\1", head)      # a rounded zero has no sign; CI bounds keep theirs
    doc = number_citations(number_captions(move_to_appendix(head + "<h2>Appendix A" + logpart)))
    if "??" in doc or "TEAM TO CONFIRM" in doc or "PENDING" in doc:
        raise SystemExit("unresolved marker in the report (??, TEAM TO CONFIRM or PENDING)")
    out_html = HERE / "final_report.html"
    out_html.write_text(add_toc(doc), encoding="utf-8")
    print(f"wrote {out_html} ({out_html.stat().st_size // 1024} KB)")
    write_scorecard_md(S, neg)
    if not do_pdf:
        return
    pdf = HERE / "final_report.pdf"
    print_pdf(out_html, pdf)
    pages = toc_pages(pdf)
    if len(pages) != doc.count("<h2"):
        raise SystemExit(f"contents list: found the pages of {len(pages)} of {doc.count('<h2')} sections")
    out_html.write_text(add_toc(doc, pages), encoding="utf-8")
    print_pdf(out_html, pdf)
    if toc_pages(pdf) != pages:
        raise SystemExit("contents list: page numbers moved between the two prints")
    mb = pdf.stat().st_size / 1e6
    if mb > PDF_LIMIT_MB:
        raise SystemExit(f"PDF is {mb:.1f} MB, limit {PDF_LIMIT_MB} MB")
    print(f"wrote {pdf} ({mb:.1f} MB), {pdf_pages(pdf)} pages")


def print_pdf(out_html: Path, pdf: Path) -> None:
    pdf.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
        cmd = [EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--generate-pdf-document-outline", f"--user-data-dir={prof}",
               "--allow-file-access-from-files", f"--print-to-pdf={pdf}", out_html.as_uri()]
        r = subprocess.run(cmd, check=False, timeout=180, capture_output=True, text=True)
        deadline, last = time.time() + 60, -1          # Edge may exit before the PDF is flushed
        while time.time() < deadline:
            size = pdf.stat().st_size if pdf.exists() else 0
            if size > 0 and size == last:
                break
            last = size
            time.sleep(1.0)
    if not pdf.exists() or pdf.stat().st_size == 0:
        raise SystemExit(f"PDF was not produced (Edge exit {r.returncode}): {r.stderr[-400:]}")


def write_scorecard_md(S, neg) -> None:
    esc = lambda s: s.replace("|", "/")  # noqa: E731
    lines = [
        "# Final scorecard",
        "",
        "Generated by `reports/final/build.py` from the results files named in the Source column; do not edit by hand, edit the build script or the results and rebuild "
        "(`uv run --no-sync python reports/final/build.py --no-pdf`). Targets are quoted from Table 1 of the proposal "
        "(`Docs/CoverageVisionAI_Project_Proposal (1).pdf`). All results are simulator-internal. The fair oracle (`oracle`: knows the hidden mismatch, not the per-card "
        "spread factor) is the reference; the card-aware oracle (`oracle_card`) is reported only as an unreachable bound. Brackets are 95% paired-bootstrap CIs.",
        "",
        "Status: met / missed / partial / blocked (outside dependency) / done-negative (extension evaluated, negative result, not adopted) / "
        "inconclusive, not adopted (evidence too weak either way) / positive, opt-in (small gain, not a default) / "
        "adopted in the app only (off in the library) / built, not evaluated (no multi-seed evaluation quoted).",
        "",
        "| Criterion | Target | Result | Status | Source |",
        "|---|---|---|---|---|",
    ]
    for r in S:
        lines.append(f"| {esc(r['area'])} | {esc(r['target'])} | {esc(r['result'])} | {STATUS_LABEL[r['status']]} | {esc(r['source'])} |")
    lines += ["", "## Negative results", ""] + [f"{i}. {x}" for i, x in enumerate(neg, 1)] + [""]
    SCORECARD_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {SCORECARD_MD}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    build(not ap.parse_args().no_pdf)
