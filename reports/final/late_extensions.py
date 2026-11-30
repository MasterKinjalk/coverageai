"""Report content for the work done after the 2026-10-20 build: decisions D18, D29-D32 and D34-D42.

`late_parts(h, figs)` is called by `build.py`, which passes itself as `h` (for its helpers). Every number is read
from a file in `results/` at build time. The closed-loop numbers of `results/rate_lock_eval.md` are deliberately
not read: its six setups were picked after a pilot on evaluation seeds 0 and 1 (NEXT_STEPS item 0).

`experiments/figures/feedback_model_v2_closed_loop_diff.png` is not used: at 17 cm its labels are about 4 to 5 pt.
The paired-difference table gives the same numbers.

Self-test: `uv run --no-sync python reports/final/late_extensions.py`.
"""
from __future__ import annotations

import re

# scorecard status keys added by this module: "pos" (positive, opt-in, not adopted), "app" (adopted in the app
# only), "noeval" (built, not evaluated across seeds). build.py's STATUS_LABEL needs a label for each.


def _minus(s: str) -> str:
    """Typographic minus in running text, same rule as build._cell."""
    return re.sub(r"(?<![\w.])-(?=\d)", "&minus;", s)


def _cap(key: str, text: str) -> str:
    return f'<div class="caption"><b>Table #{key}.</b> {text}</div>'


def _rng(seeds) -> str:
    return f"{min(seeds)} to {max(seeds)}"


def _rel(d: dict) -> str:
    return f"{100 * d['mean'] / d['a']:+.1f}%"


# ----------------------------------------------------------------------------- D18: SprayModel v2
def _v2(h) -> tuple[str, dict]:
    md, js = h.read_md("model_v2_fast.md"), h.load_json("model_v2_fast.json")
    arms = h.dicts(next(t for t in h.md_tables(md) if t[0][0] == "arm"))
    dd = h.dicts(next(t for t in h.md_tables(md) if t[0][0] == "error"))
    A, C, D = (next(r for r in arms if r["arm"].startswith(k)) for k in ("A:", "C:", "D:"))
    B = next(r for r in h.dicts(next(t for t in h.md_tables(h.read_md("model_v2.md")) if t[0][0] == "arm"))
             if r["arm"].startswith("B:"))
    exp = h.pick(dd, error="coverage_vs_expected")
    reg = h.pick(h.dicts(next(t for t in h.md_tables(md) if t[0][0] == "regime")), regime="family_3D")
    dep = {k: js["regimes"]["family_3D"][k]["deposition_ul_cm2"]["mae"] for k in "AD"}
    tm = h.load_json("predictor_timing.json")
    t1, tu, tf = (tm[f"spray_model_{v}.joblib"] for v in ("v1", "v2", "v2_fast"))
    pr = {p: h.load_json(f"model_v2_closed_loop/compare_{p}.json")["cells"] for p in ("v2", "v2_fast")}
    mm = {p: h.load_json(f"model_v2_closed_loop/compare_{p}.json")["by_mismatch"] for p in ("v2", "v2_fast")}
    cost_cap, extra = js["args"]["cost_cap"], js["args"]["extra_n"]

    def ci(d, scale=1.0, n=2):
        return f"{scale * d['mean']:+.{n}f} [{scale * d['lo']:+.{n}f}, {scale * d['hi']:+.{n}f}]"

    names = {"open": "open loop", "fast": "fast", "fast_slow": "fast + slow"}
    rows = []
    for v, lab in (("v2_fast", "v2_fast"), ("v2", "v2, uncapped")):
        for p, n in names.items():
            c = pr[v][p]
            rows.append([lab, n, f"{100 * c['frac_met']['a']:.1f}", f"{100 * c['frac_met']['b']:.1f}", ci(c["frac_met"], 100),
                         ci(c["mean_volume_gpa"]), ci(c["mean_drift_frac"], 100, 3)])
    none_slow = mm["v2_fast"]["fast_slow"]
    info = dict(v2_cov_err=f"{float(A['vs expected (pp)']):.2f} to {float(D['vs expected (pp)']):.2f} pp",
                v2_fast_met=ci(pr["v2_fast"]["fast"]["frac_met"], 100) + " pp",
                v2_fast_met_open=ci(pr["v2_fast"]["open"]["frac_met"], 100) + " pp",
                v2_fast_met_slow=ci(pr["v2_fast"]["fast_slow"]["frac_met"], 100) + " pp",
                v2_3d_drift=f"{reg['v1 drift MAE']} to {reg['v2 drift MAE']}",
                v2_time=f"{tf['median_ms']:.1f} ms median, {tf['p95_ms']:.1f} ms p95")
    cf = pr["v2_fast"]
    html = (
        "<p><b>Design (D18).</b> SprayModel v2 keeps the inputs, the targets and the calibrated 80% interval of v1 but uses XGBoost [XGB] trained on the GPU and "
        f"{extra:,} extra rows from the same simulator. Tree depth and number of rounds come from a validation split. Two sizes were built: an uncapped one, and "
        f"<code>v2_fast</code>, which limits rounds &times; depth to {cost_cap:,} per booster so that the selector can score all {tf['n_candidates']} candidates quickly. "
        "The shipped file is refit on all rows, so the offline numbers belong to the same recipe fitted without the test rows.</p>"
        f"<p><b>Offline it is more accurate.</b> Against the noise-free coverage the error falls from {float(A['vs expected (pp)']):.2f} to {float(D['vs expected (pp)']):.2f} pp "
        f"(paired difference {h.ci_r(exp['D - A [95% CI]'])} pp; @tab:late_v2off). More rows alone give {float(C['vs expected (pp)']):.2f} pp and tuning alone "
        f"{float(B['vs expected (pp)']):.2f} pp. Against sampled outcomes the gain is small ({A['coverage MAE (pp)']} to {D['coverage MAE (pp)']} pp), because v1 "
        f"is already close to the noise floor of {js['coverage_noise_floor_test']:.3f} pp. "
        "<b>Negative result:</b> when the 3D nozzle family is withheld from training, the drift and deposition errors get worse. The deeper trees extrapolate worse to a family they have not seen "
        f"(drift MAE {reg['v1 drift MAE']} to {reg['v2 drift MAE']}).</p>"
        + _cap("late_v2off", f"v1 and the <code>v2_fast</code> recipe on the {js['random_split']['n_test']:,} test rows of the v1 random split. &ldquo;Versus expected&rdquo; is the error against "
               "the noise-free coverage. Source: <code>results/model_v2_fast.md</code>.")
        + h.md_table_html(["Arm", "Training rows", "Coverage MAE (pp)", "vs expected (pp)", "Drift MAE", "Displacement MAE (mm)", "80% band coverage", "Band width (pp)"],
                          [[n, f"{int(r['train rows']):,}", r["coverage MAE (pp)"], r["vs expected (pp)"], r["drift MAE"], r["displacement MAE (mm)"],
                            r["80% band coverage"], r["band width (pp)"]]
                           for n, r in (("v1 (LightGBM)", A), ("LightGBM, v1 settings, more rows", C), ("XGBoost, v2_fast recipe", D))], num_from=1, cls="big")
        + f"<p><b>In the closed loop the gain is under one percentage point.</b> On the same cells as v1, <code>v2_fast</code> meets <i>C</i><sub>req</sub> in "
        f"{ci(cf['open']['frac_met'], 100)} pp (open loop), {ci(cf['fast']['frac_met'], 100)} pp (fast) and {ci(cf['fast_slow']['frac_met'], 100)} pp (fast + slow) more segments (@tab:late_v2cl). "
        f"Drift rises by {_rel(cf['open']['mean_drift_frac'])}, {_rel(cf['fast']['mean_drift_frac'])} and {_rel(cf['fast_slow']['mean_drift_frac'])} in relative terms, and volume changes by less than half a percent. "
        f"The gain is not uniform: with fast + slow at med mismatch it is {ci(none_slow['med']['frac_met'], 100)} pp (CI includes zero). Part of it may be caution, because the interval that sets the "
        "selector's margin is wider. These CIs resample preset, mismatch and seed cells that share random draws, so they may be too narrow.</p>"
        + _cap("late_v2cl", "SprayModel v2 minus v1 in the closed loop (4 presets, 4 mismatch levels, seeds 0 to 19, noisy reader, eq. 3 feedback; paired-bootstrap 95% CIs over cells). "
               "&ldquo;Met&rdquo; is the percentage of segments that meet <i>C</i><sub>req</sub>; the drift difference is in points of the sprayed volume. Source: "
               "<code>results/model_v2_closed_loop/compare_v2_fast.json</code>, <code>compare_v2.json</code>.")
        + h.md_table_html(["Model", "Policy", "Met, v1 (%)", "Met, v2 (%)", "Met, difference (pp)", "Volume, difference (GPA)", "Drift, difference (points)"], rows, num_from=2, cls="big")
        + f"<p><b>Time and verdict.</b> Scoring {tf['n_candidates']} candidates takes {t1['median_ms']:.1f} ms with v1 (measured again on an idle CPU, so lower than the {h.load_json('model_v1.json')['timing']['predict_batch_median_ms']:.1f} ms of Section 4.3), {tf['median_ms']:.1f} ms with <code>v2_fast</code> (p95 {tf['p95_ms']:.1f} ms, against a "
        f"target of 20 ms) and {tu['median_ms']:.0f} ms with the uncapped model. <b>Verdict: positive, opt-in, not adopted.</b> The gain is small, drift rises and the extrapolation to a new nozzle family is "
        "worse. Every other <code>SprayModel</code> result in this report uses v1. Not tested: v2 with the trained card feedback, with the image readers, or with speed and boom-height control.</p>")
    S = [dict(area="Extension: SprayModel v2 (D18)", target="No proposal target. Adopt only if the closed loop improves without a cost elsewhere.",
              result=f"Coverage error against the noise-free value {info['v2_cov_err']}. Closed loop, v2_fast minus v1, C_req met: fast {info['v2_fast_met']}, "
                     f"fast + slow {info['v2_fast_met_slow']}; drift {_rel(cf['fast']['mean_drift_frac'])} relative (fast). Drift MAE on the withheld 3D family worsens "
                     f"({info['v2_3d_drift']}). Predict time {info['v2_time']}. Opt-in; every other SprayModel result uses v1.",
              status="pos", source="`results/model_v2_fast.md`; `results/model_v2_closed_loop/compare_v2_fast.md`; `results/predictor_timing.json`")]
    N = [f"**The larger model extrapolates worse to an unseen nozzle family** (3D family withheld: drift MAE {info['v2_3d_drift']}, deposition MAE {dep['A']:.4f} to {dep['D']:.4f} µL/cm²; Section 8.5)."]
    return _minus(html), dict(info=info, score=S, neg=N)


# ----------------------------------------------------------------------------- D29-D31: feedback and calibration
def _fb_tables(h, md: str, start: str, end: str) -> dict:
    """The low+med+high and none tables of one target section of feedback_model_v2_closed_loop.md."""
    out = {}
    s = h.section(md, start, end)
    for lvl, a, b in (("mis", "**mismatch low+med+high**", "**mismatch none**"), ("none", "**mismatch none**", None)):
        ts = h.md_tables(h.section(s, a, b))
        g = {}
        for t in ts:
            g[t[0][0]] = {r[t[0][0]]: r for r in h.dicts(t)}
        out[lvl] = dict(strat=g["strategy"], comp=g.get("comparison", {}), oracle=g.get("strategy - fair oracle", {}))
    return out


V2 = "v2 XGBoost, calibrated reader (new default)"
OLD, RC, V1C, FO = "rule, raw reader (old default)", "rule, calibrated reader", "v1 XGBoost, calibrated reader", "fair oracle"
CN, CR, CV, CA = "new default - old default", "v2 - rule (both calibrated)", "v2 - v1 (both calibrated)", "calibration alone (rule)"


def _feedback(h) -> tuple[str, dict]:
    md = h.read_md("feedback_model_v2_closed_loop.md")
    js = h.load_json("feedback_model_v2.json")
    cj = h.load_json("feedback_model_v2_closed_loop.json")
    v1md, v1js = h.read_md("feedback_model_closed_loop.md"), h.load_json("feedback_model.json")
    T = {30: _fb_tables(h, md, "## Headline", "## Per target"),
         20: _fb_tables(h, md, "### c_req 20, one nozzle per field, noisy reader", "### c_req 40, one nozzle per field, noisy reader"),
         40: _fb_tables(h, md, "### c_req 40, one nozzle per field, noisy reader", "## Free nozzle choice")}

    def comp(c, name, lvl="mis"):
        return T[c][lvl]["comp"][name]

    def share(s):  # '0.932 [0.906, 0.955]' -> '93.2 [90.6, 95.5]'
        v, lo, hi = h.lo_hi(s)
        return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"

    def pts(s):
        return h.ci_r(s)

    feats = js["features"]
    k_sec = feats.index("n_cards")
    dat = js["data"]
    tr, va, vb = _rng(dat["train_seeds"]), _rng(dat["val_a_seeds"]), _rng(dat["val_b_seeds"])
    fl1 = [c for c in v1js["configs_tried"] if c["round"] == 2]
    trees_v1 = [c["trees"] for c in v1js["configs_tried"]]
    spread1 = max(c["val_a_mae_card"] for c in fl1) - min(c["val_a_mae_card"] for c in fl1)

    # v1, seeds 0-19. Its header cells contain "|", so read rows by position: name, on target, shortfall, volume, drift, abs err
    s1 = h.section(v1md, "### one nozzle per field (app default)", "### free nozzle choice")
    v1x = next(r for r in h.md_tables(s1)[1][1] if r[0].startswith("fast, XGBoost"))
    ctl_s = h.section(h.section(v1md, "## Controls", "## Adoption check"), "### one nozzle per field, mismatch low+med+high", "### one nozzle per field, mismatch none")
    ctl = {r[0]: r for r in h.md_tables(ctl_s)[1][1]}   # name, on target, volume, drift, abs err
    c_const, c_mean = ctl["control: rule + constant"], ctl["control: pass mean + learned prior"]
    nh = {r[0]: r for r in h.md_tables(h.section(h.section(v1md, "## No hidden mismatch", "## Per mismatch level"), "### nozzle auto", "### nozzle free"))[0][1]}

    # fast_slow
    slow_s = h.section(h.section(md, "### fast_slow (slow loop", "## Perfect reader"), "**mismatch low+med+high**", "**mismatch none**")
    slow = {r["comparison"]: r for r in h.dicts(next(t for t in h.md_tables(slow_s) if t[0][0] == "comparison"))}
    sl_r = slow[CR]
    sl_f = slow["fast_slow - fast (v2 XGBoost, calibrated reader (new default))"]

    # calibration
    cal = h.load_json("b0_loop_calibration.json")
    hc = cal["holdout_check"]
    b0 = h.section(md, "## Classic image reader b0 with the synthetic-card table", "## Classic image reader b0 with the loop-measured table")
    b0t = {}
    for c, end in ((30, "### b0, c_req 40"), (40, None)):
        ts = h.md_tables(h.section(b0, f"### b0, c_req {c}, synthetic-card table", end))
        b0t[c] = ({r["strategy"]: r for r in h.dicts(ts[0])}, {r["comparison"]: r for r in h.dicts(ts[1])})
    ct = lambda c, s: b0t[c][0][s]["card - true pp"].split(" ")[0]  # noqa: E731
    syn = "synthetic-card table alone (rule)"
    hb_loop = h.section(md, "## Classic image reader b0 with the loop-measured table", "## Verdict").split("\n", 1)[1].strip()
    if not hb_loop.startswith("Not run"):
        raise SystemExit("the loop-measured b0 table now has a closed-loop run: update late_extensions.py")
    card_raw, card_cal = (T[30]["mis"]["strat"][k]["card - true pp"] for k in (OLD, RC))

    order = [("open loop", "Open loop"), (OLD, "Rule, raw reader (old app default)"), (RC, "Rule, calibrated reader"),
             ("v1 XGBoost, raw reader", "Trained v1, raw reader"), (V1C, "Trained v1, calibrated reader"), (V2, "Trained v2, calibrated reader (app default)"), (FO, "Fair oracle")]
    st = T[30]["mis"]["strat"]
    rows = [[lab, share(st[k]["on target"]), st[k]["volume GPA"], st[k]["drift %"], st[k]["abs err pp"],
             st[k]["gap recovery"]] for k, lab in order]
    pnames = [(CN, "Trained v2, calibrated - rule, raw"), (CR, "Trained v2 - rule, both calibrated"), (CV, "Trained v2 - v1, both calibrated"), (CA, "Calibration alone (rule)")]
    prow = []
    for name, lab in pnames:
        for c in (20, 30, 40):
            r = comp(c, name)
            prow.append([lab, f"{c}%", h.ci_pp(r["on target"]).replace(" pp", ""), pts(r["volume GPA"]), pts(r["drift %"]), pts(r["abs err pp"])])
    pr30, pr20, pr40 = (comp(c, CN) for c in (30, 20, 40))
    orn = T[40]["none"]["oracle"][V2]
    n40 = T[40]["none"]
    over = float(n40["strat"][V2]["drift %"].split(" ")[0]) / float(n40["strat"][FO]["drift %"].split(" ")[0]) - 1
    sign_n = [h.lo_hi(T[c]["none"]["strat"][V2]["signed err pp"])[0] for c in (20, 30, 40)]
    nhv = lambda k: nh[k][5].split(" ")[0]  # noqa: E731

    cal_rows = []
    keys = ["all", "c_req 20", "c_req 30", "c_req 40"]
    for k, lab in (("raw", "Raw reading"), ("synthetic_table", "Table from the reader's validation cards"), ("loop_table", "Table measured on closed-loop cards")):
        cal_rows.append([lab] + [f"{hc[k][c]['bias_pp']:+.2f} ({hc[k][c]['mae_pp']:.2f})" for c in keys])

    info = dict(fb_ontarget=h.ci_pp(pr30["on target"]), fb_ontarget_20=h.ci_pp(pr20["on target"]), fb_ontarget_40=h.ci_pp(pr40["on target"]),
                fb_ontarget_vs_rule_cal=h.ci_pp(comp(30, CR)["on target"]),
                fb_drift=pts(pr30["drift %"]) + " points", fb_drift_40=pts(pr40["drift %"]) + " points",
                fb_volume=pts(pr30["volume GPA"]) + " GPA", fb_volume_40=pts(pr40["volume GPA"]) + " GPA", fb_err=pts(pr30["abs err pp"]) + " pp",
                fb_shares=f"{share(st[OLD]['on target']).split(' ')[0]}% to {share(st[V2]['on target']).split(' ')[0]}%",
                cal_rule_30=h.ci_pp(comp(30, CA)["on target"]),
                cal_b0_reversed=f"{ct(40, OLD)} to {ct(40, 'rule, synthetic-card table')} pp at 40%")
    n_fresh = _rng(cj["fresh_seeds"])
    n_train = sum(int(x.replace(",", "")) for x in re.findall(r"Round \d+: ([\d,]+) training rows", h.read_md("feedback_model_v2.md")))
    fs = h.section(md, "### free nozzle, noisy reader", "**mismatch none**")
    free = next(r for r in h.dicts(next(t for t in h.md_tables(fs) if t[0][0] == "comparison")) if r["comparison"] == CN)
    gap30 = re.search(r"open-to-oracle gap ([\d.]+) pp", h.section(md, "### c_req 30, one nozzle per field, noisy reader", "**mismatch none**")).group(1)
    m_f = re.search(r"\| F \| (\d+) \| ([+-][\d.]+) \|", h.read_md("reader_loop_calibration.md"))
    n_f, bias_f = m_f.groups()
    hm = hc["raw"]["all"], hc["synthetic_table"]["all"], hc["loop_table"]["all"]
    blk = (
        "<p><b>What changes (D29).</b> Eq. 3 of the proposal corrects the next prediction with a running average of the card errors (card reading minus raw model prediction), kept separately for "
        "groups of crosswind and droplet size. The trained feedback replaces this rule by a small tree model (XGBoost [XGB], or LightGBM [15]) that predicts the error of the next card. It sees "
        f"{len(feats)} inputs: {k_sec} describe the section and the chosen setting, and {len(feats) - k_sec} summarize the cards read so far in the pass. Version 1 (v1) was trained on raw readings. "
        "Version 2 (v2) was trained on readings with the reader's known error removed. A bigger model did not help.</p>"
        f"<p><b>Seed separation.</b> Training uses scenario seeds {tr} ({n_train:,} rows in v2), validation {va} and {vb}. The v1 closed loop was scored on seeds 0 to 19. Those results informed "
        f"v2, so v2 was scored once, after it was frozen, on seeds {n_fresh}. These were not used to train, tune or score the feedback model before (100 to 109 had served as development seeds for the "
        "slow loop, 100 to 103 for the forecaster). They are called the held-out seeds below.</p>"
        "<p><b>Headline result.</b> "
        f"On the held-out seeds, v2 with the calibrated reader puts {h.ci_pp(pr30['on target'])} more sections on target than the old app default, the rule with raw readings ({info['fb_shares']}; "
        f"<i>C</i><sub>req</sub> 30%, @tab:late_fbv2). The error after correction changes by {h.ci_r(pr30['abs err pp'])} pp. Against the rule with the same calibrated reader the gain is "
        f"{h.ci_pp(comp(30, CR)['on target'])}. The runs held one model-picked nozzle per field and left the rate free. The open-to-oracle gap there is only {gap30} pp. With free nozzle choice the gain over the old "
        f"default is {h.ci_pp(free['on target'])} (the CI includes zero) at {h.ci_r(free['volume GPA'])} GPA. In @tab:late_fbv2 the first model with the raw reader (v1) has the highest share on target, so v2 with "
        "calibration does not beat it there.</p>"
        f"<p><b>About half of the gain is caution.</b> On seeds 0 to 19, v1 put {h.ci_pp(v1x[1])} more sections on target than the rule. A post-hoc control, the rule made equally cautious by a constant, leaves "
        f"{h.ci_pp(c_const[1])} of that gain. This control was not run for v2.</p>"
        f"<p><b>Cost.</b> At the 30% target v2 sprays {h.ci_r(pr30['volume GPA'])} GPA and drifts {h.ci_r(pr30['drift %'])} points of sprayed volume more than the old default. The cost is highest at the 40% "
        f"target ({h.ci_r(pr40['volume GPA'])} GPA, {h.ci_r(pr40['drift %'])} points), where the gain is {h.ci_pp(pr40['on target'])} (@tab:late_fbpair). With no hidden mismatch v2 over-applies (Section 10).</p>"
        + _cap("late_fbv2", f"Card feedback in the closed loop on held-out seeds {n_fresh} (<i>C</i><sub>req</sub> 30%, one nozzle per field, noisy reader, low + med + high mismatch pooled, six presets; 95% bootstrap CIs "
               "over the 20 seeds). |true &minus; corrected| is the mean absolute error of the corrected prediction (not defined for the open loop and the oracle). Gap recovery is the share of the open-loop-to-oracle gap closed. "
               "Source: <code>results/feedback_model_v2_closed_loop.md</code>.")
        + h.md_table_html(["Strategy", "On target (%)", "Volume (GPA)", "Drift (%)", "|true - corrected| (pp)", "Gap recovery"], rows, num_from=1, cls="big")
        + _cap("late_fbpair", f"Paired differences for the same runs at three targets (seeds {n_fresh}, 95% bootstrap CIs over seeds). Source: <code>results/feedback_model_v2_closed_loop.md</code>.")
        + h.md_table_html(["Comparison", "Target", "On target (pp)", "Volume (GPA)", "Drift (points)", "|true - corrected| (pp)"], prow, num_from=2, cls="big")
        + "<p><b>Why only the fast loop.</b> With the slow loop the trained correction adds to the slow loop's own offset and overshoots: against the rule, v2 shifts the signed error by "
        f"{h.ci_r(sl_r['signed err pp'])} pp and drift by {h.ci_r(sl_r['drift %'])} points. The app therefore keeps the rule for the learning strategy.</p>"
        "<p><b>Reader calibration (D30).</b> It removes the reader's known mean error per coverage band. For the noisy reader this is exact by construction. Alone it <b>lowers</b> the rule's share on target at the "
        f"30% and 40% targets ({h.ci_pp(comp(30, CA)['on target'])} and {h.ci_pp(comp(40, CA)['on target'])}), because the raw bias had pushed the rule to over-apply; it helps only at 20%. For the classic image "
        "reader B0, a table taken from the reader's own validation cards <b>reversed</b> the bias in the loop (Section 10). The table in use is therefore measured on cards the loop itself produces. On held-out cards "
        f"it brings the mean error from {hm[0]['bias_pp']:+.2f} (raw) to {hm[2]['bias_pp']:+.2f} pp, against {hm[1]['bias_pp']:+.2f} pp with the validation-card table (@tab:late_cal). The loop table still leaves {bias_f} pp for settings with fine droplets ({n_f} held-out cards).</p>"
        + _cap("late_cal", f"Classic reader B0, mean (reading &minus; true coverage) in pp with the mean absolute error in brackets, on {cal['n_cards_holdout']:,} held-out closed-loop cards (seeds {_rng(cal['holdout_seeds'])}; the table was fitted on seeds "
               f"{_rng(cal['fit_seeds'])}, {cal['n_cards']:,} cards). Each table is applied to stored raw readings, which only approximates the loop. Source: <code>results/b0_loop_calibration.json</code>.")
        + h.md_table_html(["Reading", "All", "C_req 20%", "C_req 30%", "C_req 40%"], cal_rows, num_from=1, cls="big")
        + "<p><b>Verdict (D31).</b> The trained feedback (v2) with the calibrated reader is the app's default for the &ldquo;Model + card feedback&rdquo; strategy. The library default is still the eq. 3 rule with the raw reader, so the main "
        "closed-loop grid of this report is unaffected. Not tested: real cards; the loop-measured B0 table inside the closed loop; B1 with either method; a mismatch above the simulator's <i>high</i> level; "
        "the caution control for v2; and the app's present Field run, which holds a user-chosen nozzle and a target rate.</p>")
    S = [dict(area="Extension: trained card feedback (D29, D31)", target="No proposal target. Adopt in the app if it raises sections on target on held-out seeds.",
              result=f"v2 with calibrated reader vs rule with raw reader, seeds {n_fresh}, C_req 30%: on target {info['fb_ontarget']}, error after correction {info['fb_err']}, volume {info['fb_volume']}, "
                     f"drift {info['fb_drift']}. Vs the rule with the same reader: {info['fb_ontarget_vs_rule_cal']}. 20% / 40% target: {info['fb_ontarget_20']} / {info['fb_ontarget_40']}, with drift {info['fb_drift_40']} at 40%. "
                     "About half of the v1 gain is caution (post-hoc control). Library default stays the rule.",
              status="app", source="`results/feedback_model_v2_closed_loop.md`; `results/feedback_model_closed_loop.md`; `results/feedback_model_v2.md`"),
         dict(area="Extension: card-reader calibration (D30)", target="No proposal target. Remove the reader's known error without hurting the loop.",
              result=f"Mixed evidence. Noisy reader at C_req 30%: card minus true {card_raw.split(' ')[0]} to {card_cal.split(' ')[0]} pp, but alone it changes the rule's sections on target by {info['cal_rule_30']} "
                     f"({h.ci_pp(comp(20, CA)['on target'])} at 20%, {h.ci_pp(comp(40, CA)['on target'])} at 40%). B0: the validation-card table reversed the bias; the loop-measured table has held-out "
                     f"bias {hm[2]['bias_pp']:+.2f} pp (raw {hm[0]['bias_pp']:+.2f}) but no closed-loop run. On in the app; off in the library.",
              status="app", source="`results/reader_loop_calibration.md`; `results/feedback_model_v2_closed_loop.md`")]
    N = [f"**A calibration table from the reader's own validation cards reversed the bias in the loop.** B0, seeds 100 to 104, med mismatch: card minus true goes from {ct(30, OLD)} to {ct(30, 'rule, synthetic-card table')} pp at 30% "
         f"and from {ct(40, OLD)} to {ct(40, 'rule, synthetic-card table')} pp at 40%; the rule's sections on target change by {h.ci_pp(b0t[30][1][syn]['on target'])} and {h.ci_pp(b0t[40][1][syn]['on target'])}. "
         f"v2 still beat the old default with that table (5 seeds: {h.ci_pp(b0t[30][1]['v2 (synthetic-card table) - rule raw']['on target'])} at 30%). The loop-measured table that replaced it was checked on held-out "
         f"cards only, and leaves {bias_f} pp for settings with fine droplets ({n_f} cards).",
         f"**Removing the noisy reader's error alone lowers the rule's result** at 30% and 40% ({h.ci_pp(comp(30, CA)['on target'])} and {h.ci_pp(comp(40, CA)['on target'])} sections on target), because the raw bias had made the rule over-apply.",
         f"**The trained feedback costs spray and drift, most at the highest target**: {h.ci_r(pr20['volume GPA'])} GPA and {h.ci_r(pr20['drift %'])} points at 20%, {info['fb_volume']} and {info['fb_drift']} at 30%, {info['fb_volume_40']} and {info['fb_drift_40']} at 40%. With no hidden mismatch it "
         f"over-applies (mean signed error {min(sign_n):+.2f} to {max(sign_n):+.2f} pp). There, at a 40% target, v2 costs {h.ci_r(orn['volume GPA'])} GPA and {h.ci_r(orn['drift %'])} drift points ({100 * over:+.0f}%) more than the fair "
         f"oracle, and v1 was less accurate than no correction ({nhv('fast, XGBoost feedback')} against {nhv('open loop')} pp; the rule: {nhv('fast, rule (eq. 3)')}).",
         f"**The trained feedback and the slow loop do not work together.** Their corrections stack: with fast + slow, v2 shifts the mean signed error by {h.ci_r(sl_r['signed err pp'])} pp against the rule, and against fast alone "
         f"the absolute error grows by {h.ci_r(sl_f['abs err pp'])} pp and drift by {h.ci_r(sl_f['drift %'])} points. The app uses the rule there.",
         f"**A bigger feedback model gave nothing over the small one.** The v1 configurations differ by at most {spread1:.3f} pp offline in the last training round, early stopping kept {min(trees_v1)} to {max(trees_v1)} trees, and "
         "XGBoost and LightGBM give nearly the same closed-loop result.",
         f"**A plain average of the pass's card errors, with a learned starting value, did as well under hidden mismatch** ({h.ci_pp(c_mean[1])} on target, trained minus average; post-hoc control, seeds 0 to 19). It was worse with no mismatch "
         "and has not been scored on held-out seeds."]
    return _minus(blk), dict(info=info, score=S, neg=N)


# ----------------------------------------------------------------------------- D32, D34-D42: fixed rate
def _rate(h) -> tuple[str, dict]:
    md = h.read_md("rate_lock_model_check.md")
    tabs = h.md_tables(md)
    allr = h.dicts(next(t for t in tabs if t[0][0] == "group"))[0]
    gpa = [float(r["cov MAE (pp)"]) for r in h.dicts(next(t for t in tabs if t[0][0] == "GPA"))]
    glab = [r["GPA"] for r in h.dicts(next(t for t in tabs if t[0][0] == "GPA"))]

    def rx(p):
        m = re.search(p, md)
        if not m:
            raise SystemExit(f"rate_lock_model_check.md: {p!r} not found")
        return m.groups()

    cond, lines, npred = rx(r"- (\d+) conditions")[0], rx(r"- (\d+) lines")[0], int(rx(r"(\d+) predictions")[0])
    ref = rx(r"expected \(mismatch-free\) value: ([\d.]+) pp")[0]
    sm, smed, sp10, nl = rx(r"mean ([\d.]+), median ([\d.]+), 10th percentile ([\d.]+) \((\d+) lines")
    nf, feas = rx(r"Among (\d+) lines .*? truly feasible in ([\d.]+)%")
    html = (
        "<p><b>Why (D32).</b> A teammate's review pointed out that the original controller chooses the nozzle and minimizes spray volume, so the application rate floats. A label sets the rate (gallons per acre, GPA) and "
        "an operator keeps one set of tips on the boom across many fields, so a controller that changes either is not usable. With nozzle and rate fixed, flow grows with the square root of pressure, so travel speed must grow with it to hold the rate; "
        "the free controls are pressure (with speed following) and boom height. The plant, the model and the feedback are unchanged.</p>"
        "<p><b>Two mechanisms exist, and they are not yet compared.</b> (1) <code>rate_lock</code> (D32, library only) offers the locked nozzle's pressure steps, each at the speed that holds the rate or at the two ends of the tolerance band, picks the "
        "lowest predicted drift that meets <i>C</i><sub>req</sub> at the rate, else inside the band, else the highest predicted coverage, and flags the section as unreachable. (2) <code>target_gpa_gal_acre</code> (D34 to D42, the app's Field run) "
        "searches pressure and speed near the operator's setpoints, then widens pressure (to the nozzle chart), then speed (to the legal range), then both, with boom height free; if no setting is inside the tolerance it runs at the closest rate and warns. The two "
        "cannot be combined, and both are off by default in the library. The operator-console view that used the first one was removed when the branches were merged (D45).</p>"
        f"<p><b>The coverage model is good enough along constant-rate lines.</b> On {npred:,} predictions ({lines} nozzle and rate lines, {cond} random conditions, {', '.join(glab[:-1])} and {glab[-1]} GPA) the v1 coverage MAE against the mismatch-free value is "
        f"{allr['cov MAE (pp)']} pp, against {ref} pp on the general test set. It grows with the rate, from {min(gpa):.3f} to {max(gpa):.3f} pp. The predicted order of coverage along a line is weaker (Spearman mean {sm}, "
        f"10th percentile {sp10}): of {nf} lines with a predicted-feasible point, the predicted lowest-drift point is truly feasible in {feas}%. No retrain was needed (<code>results/rate_lock_model_check.md</code>). "
        "This check has no hidden mismatch and no closed loop.</p>"
        "<p><b>Closed loop: not reported as a result.</b> A 20-seed paired evaluation of <code>rate_lock</code> exists (<code>results/rate_lock_eval.md</code>), but its six nozzle, rate and speed setups were picked after a pilot on evaluation seeds 0 and 1, so the "
        "choice is not independent of the seeds it is scored on. They must be picked again on development seeds before any number is quoted. "
        "<b>The Field run with a target rate has no multi-seed evaluation either.</b> When no candidate reaches the coverage target, card feedback cannot change the selector's choice (D46). What would settle both: setups chosen "
        "on development seeds, then 20 paired evaluation seeds comparing the held setting, the target-rate search, <code>rate_lock</code> and the free controller on sections on target, drift and the true rate error. Hidden "
        "nozzle wear changes the true rate, and the simulation has no flow meter to correct it. Not tested: image readers, or any of this outside the simulator.</p>")
    info = dict(rate_cov_mae=f"{allr['cov MAE (pp)']} pp", rate_ref_mae=f"{ref} pp", rate_feasible=f"{feas}%")
    S = [dict(area="Extension: fixed-rate mode, rate_lock (D32)", target="No proposal target. Hold nozzle and rate; move pressure and boom height to reach C_req.",
              result=f"Model check: v1 coverage MAE along constant-rate lines {allr['cov MAE (pp)']} pp against {ref} pp on the general test set. The closed-loop run is not quoted: its setups were picked on evaluation seeds. "
                     "Off by default, no app view uses it.", status="noeval", source="`results/rate_lock_model_check.md`; `results/rate_lock_eval.md` (not quoted)"),
         dict(area="Extension: Field run target rate (D34 to D42)", target="No proposal target. Reach the set rate with the chosen tip; warn when it is out of reach.",
              result="Built and tested for correctness; searches pressure, speed and boom grids in widening bands. No multi-seed evaluation of coverage, drift or true rate. Cannot be combined with rate_lock.",
              status="noeval", source="`Docs/decisions.md` (D34 to D42, D45)"),
         dict(area="Extension: one nozzle per field (D19) and operator recommendations (D20)", target="No proposal target. Compare with free nozzle choice; check that a recommendation brings the section to C_req.",
              result="App behavior, checked on single runs only. No paired multi-seed comparison of one nozzle with free choice, and no experiment that applies the recommendations.",
              status="noeval", source="`Docs/decisions.md` (D19, D20); NEXT_STEPS item 7")]
    N = ["**A fixed rate is not yet shown to work.** The evaluation flagged many sections as unreachable, and hidden nozzle wear moved the true rate out of the tolerance band. No numbers are quoted: the setups were picked on evaluation seeds."]
    return _minus(html), dict(info=info, score=S, neg=N)


def late_parts(h, figs) -> dict:
    v2, pv = _v2(h)
    fb, pf = _feedback(h)
    rb, pr = _rate(h)
    # info keys (strings):
    #   v2_cov_err              v2 recipe: coverage error against the noise-free value, v1 to v2_fast recipe
    #   v2_fast_met, _open, _slow   v2_fast minus v1, C_req met, paired: fast / open / fast + slow (pp, CI over cells)
    #   v2_3d_drift             drift MAE on the withheld 3D family, v1 to v2_fast recipe
    #   v2_time                 v2_fast predict time, 547 candidates, idle CPU
    #   fb_ontarget, _20, _40   trained v2 + calibrated reader minus rule + raw reader: sections on target at C_req 30 / 20 / 40
    #   fb_ontarget_vs_rule_cal same, against the rule with the same calibrated reader (30%)
    #   fb_shares               sections on target, old default to new default (30%)
    #   fb_drift, fb_drift_40   drift difference, same pairing (30%, 40%)
    #   fb_volume, fb_volume_40 volume difference, same pairing (30%, 40%)
    #   fb_err                  change of |true - corrected| (30%)
    #   cal_rule_30             calibration alone, rule, sections on target at 30% (negative)
    #   cal_b0_reversed         B0 card minus true, raw to validation-card table, at 40%
    #   rate_cov_mae, rate_ref_mae, rate_feasible   rate-lock model check (no closed loop)
    info = {**pv["info"], **pf["info"], **pr["info"]}
    note = ("In the app, the &ldquo;Model + card feedback&rdquo; strategy uses the trained feedback (v2) and the card-reader calibration by default, one nozzle per field is held and the Field run holds a target rate; "
            "SprayModel v2 and <code>rate_lock</code> are not used by default, and none of these are library defaults.")
    return dict(v2_block=v2, feedback_block=fb, rate_block=rb, scorecard=pv["score"] + pf["score"] + pr["score"],
                negatives=pv["neg"] + pf["neg"] + pr["neg"], info=info, app_note=note)


if __name__ == "__main__":
    import html as _html
    import importlib.util
    import sys
    from pathlib import Path

    p = Path(__file__).with_name("build.py")
    spec = importlib.util.spec_from_file_location("report_build", p)
    b = importlib.util.module_from_spec(spec)
    sys.modules["report_build"] = b
    spec.loader.exec_module(b)
    sys.stdout.reconfigure(encoding="utf-8")
    out = late_parts(b, {})
    plain = lambda s: _html.unescape(re.sub(r"[ \t]+", " ", re.sub(r"<[^>]+>", " ", s.replace("</tr>", "\n").replace("</td>", " | ").replace("</th>", " | ").replace("</p>", "\n\n"))))  # noqa: E731
    blocks = [out[k] for k in ("v2_block", "feedback_block", "rate_block", "app_note")]
    for k in blocks:
        print(plain(k), "\n" + "=" * 80)
    for r in out["scorecard"]:
        print(r)
        assert set(r) == {"area", "target", "result", "status", "source"} and r["status"] in ("pos", "app", "noeval")
    print(*out["negatives"], sep="\n")
    print(out["info"])
    numbered = b.number_captions("".join(blocks))
    caps = re.findall(r"Table #(\w+)\.", "".join(blocks))
    assert len(caps) == len(set(caps)) and all(c.startswith("late_") for c in caps), caps
    for s in (numbered, str(out)):
        assert "??" not in s and not re.search(r"\bNone\b", s) and not re.search(r"\bnan\b", s)
    print("OK:", len(caps), "tables, 0 figures;", len(out["scorecard"]), "scorecard rows;", len(out["negatives"]), "negatives")
