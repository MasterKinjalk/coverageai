"""Payload builder for the animated "Field run" view (pure Python, no Streamlit).

Turns a ``PassResult`` into a JSON-serializable dict with plain-English labels that the
canvas animation in ``app/field_run_view.py`` consumes. Everything the animation shows for a
section travels in this one payload, so the picture, the card, the numbers and the advice
always belong to the same section: the loop numbers (``app_logic.loop_numbers``, the same
function the charts under the animation use), the card thumbnail and reader overlay
(``PassResult.cards``), what the model put out (prediction with its interval, predicted drift),
what the feedback correction of that section rests on (``app_logic.feedback_basis``), what the
controller changed since the previous section (``app_logic.setting_changes``), what card feedback
changed against the no-feedback choice and what that did to the actual coverage
(``app_logic.feedback_effect``, D33) and the operator recommendation (``app_logic.recommendations``).
"""
from __future__ import annotations

import math
from typing import Any

from coverageai import app_logic as al, catalog, units
from coverageai.config import spec
from coverageai.contracts import effective_boom_height_m, effective_speed_kmh

STRATEGY_NAMES = {
    "open": "Model only (no feedback)",
    "fast": "Model + card feedback",
    "fast_slow": "Model + card feedback + learning between passes",
    "oracle": "Knows hidden conditions (fair upper bound)",
    "oracle_card": "Perfect knowledge incl. card noise (unreachable bound)",
    "best_fixed": "Single best nozzle for whole field",
}
MISMATCH_NAMES = {"none": "None", "low": "Low", "med": "Medium", "high": "High"}
DROPLET_NAMES = {"VF": "Very fine", "F": "Fine", "M": "Medium", "C": "Coarse",
                 "VC": "Very coarse", "XC": "Extremely coarse", "UC": "Ultra coarse"}
CLASS_LABELS = {"acceptable": "Good", "marginal": "Borderline", "critical": "Poor"}
OVERLAY_NAMES = {"reader": "Stained area found by the card reader", "truth": "True stained area"}


def _f(v: Any, nd: int = 2) -> float:
    """Finite float (non-finite -> 0.0)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return round(v, nd) if math.isfinite(v) else 0.0


def class_label(cls: str) -> str:
    return CLASS_LABELS.get(cls, "Poor")


def nozzle_note(res) -> str:
    """One line on how the nozzle was chosen for this run (``PassResult.meta["nozzle"]``)."""
    nz = res.meta.get("nozzle", {})
    mode = nz.get("mode", "free")
    if mode == "best_fixed":
        if res.logs:
            u = res.logs[0].u
            return f"{catalog.nozzle_code(u.family, u.size)} for the whole field (chosen by strategy)"
        return "one fixed setting"
    if mode == "free":
        return "may change every section"
    family, size = nz.get("family"), nz.get("size")
    name = catalog.nozzle_code(family, size) if family and size else "the selected nozzle"
    return f"{name} for the whole field" + (" (picked by the model)" if mode == "auto" else "")


def field_animation_payload(res, c_req: float, cards: bool = True, advice: bool = True) -> dict:
    """``cards=False`` leaves the card images out (smaller payload); ``advice=False`` skips the
    recommendations (they need one extra batched model call per run, cached on ``res``)."""
    layout = al.lap_layout(res.conds)
    thumbs = res.cards if cards and res.cards and len(res.cards) == len(res.logs) else None
    recs = al.recommendations(res) if advice else None
    basis = al.feedback_basis(res)
    effect = al.feedback_effect(res)            # None: no record of the no-feedback choice
    overlay = None
    if thumbs:
        overlay = "reader" if all("reader" in c for c in thumbs) else (
            "truth" if all("truth" in c for c in thumbs) else None)
    sections = []
    for k, lg in enumerate(res.logs):
        row, col = layout[k]
        x, u, d = lg.x, lg.u, lg.derived
        cls = lg.meas.coverage_class
        direction = 1 if row % 2 == 0 else -1
        rel = al.wind_arrow_deg(x)
        n = al.loop_numbers(lg)
        rec = recs[k] if recs else None
        e = effect[k] if effect else None
        sections.append({
            "k": k, "number": k + 1, "row": int(row), "col": int(col), "dir": direction,
            "wind_speed_ms": _f(x.wind_speed_ms), "wind_rel_deg": _f(rel, 1),
            "wind_screen_deg": _f(rel + (180.0 if direction < 0 else 0.0), 1),
            "temp_c": _f(x.temp_c, 1), "rh_pct": _f(x.rh_pct, 0),
            "nozzle": al.setting_text(u),
            "pressure_psi": _f(u.pressure_psi, 1),
            "speed_mph": _f(units.kmh_to_mph(effective_speed_kmh(x, u)), 1),
            "boom_height_in": _f(effective_boom_height_m(x, u) / 0.0254, 1),
            "droplet": DROPLET_NAMES.get(d.droplet_class, str(d.droplet_class)),
            "rate_gpa": _f(d.app_rate_gpa),
            "vmd_um": _f(d.vmd_um, 0), "crosswind_ms": _f(abs(d.u_cross_ms)),
            "feedback_pp": _f(n["feedback_pp"]), "error_pp": _f(n["error_pp"]),
            "predicted": _f(n["predicted"], 1),
            "after_feedback": _f(n["after_feedback"], 1),
            "card": _f(n["card"], 1),
            "actual": _f(n["actual"], 1),
            # the model's own output for the chosen setting, and what the correction rests on
            "pred_lo": _f(lg.pred.coverage_lo, 1), "pred_hi": _f(lg.pred.coverage_hi, 1),
            "pred_drift_pct": _f(lg.pred.drift_frac * 100.0, 1),
            "card_minus_model_pp": _f(n["raw_error_pp"]),
            "next_feedback_pp": _f(n["next_feedback_pp"]),
            "basis": basis[k]["text"],
            # what feedback changed: the no-feedback setting and the actual coverage it would give
            "nofb_changed": bool(e and e["changed"]),
            "nofb_setting": e["setting_without"] if e else "",
            "nofb_changes": e["changes"] if e else [],
            "nofb_actual": _f(e["actual_without"] if e else n["actual"], 1),
            "nofb_gain_pp": _f(e["gain_pp"] if e else 0.0),
            "label": class_label(cls),
            "color": al.CLASS_COLORS.get(cls, al.CLASS_COLORS["critical"]),
            "drift_pct": _f(lg.outcome.drift_frac * 100.0, 2),
            "respray": bool(lg.flagged_retreat),
            "no_nozzle": bool(lg.selector_infeasible),
            "on_target": bool(lg.outcome.coverage_pct >= c_req),
            # what the controller changed since the previous section, and what to do if poor
            "changed": al.setting_changes(res.logs[k - 1], lg) if k else [],
            "advice": rec.lines() if rec is not None and rec.status != "ok" else [],
            "advice_status": rec.status if rec is not None else "",
            "img": thumbs[k]["img"] if thumbs else "",
            "overlay": thumbs[k].get(overlay, "") if thumbs and overlay else "",
        })
    cc = spec()["coverage_classes"]
    return {
        "bands": {"good_min": _f(cc["acceptable_min"], 1), "border_min": _f(cc["marginal_min"], 1)},
        "strategy": STRATEGY_NAMES.get(res.policy, str(res.policy)),
        "surprises": MISMATCH_NAMES.get(res.mismatch, str(res.mismatch)),
        "target": _f(c_req, 1),
        "nozzle_note": nozzle_note(res),
        "feedback": bool(basis and basis[0]["uses_feedback"]),   # False: no card feedback in this strategy
        "no_feedback": effect is not None,      # True: the sections carry the no-feedback choice
        # what the correction after a card applies to: the rule keeps one per group of conditions
        "next_label": ("correction for a section like this now"
                       if basis and basis[0]["source"] == "learned" else "correction for this group now"),
        "has_cards": bool(thumbs),
        "overlay_name": OVERLAY_NAMES.get(overlay, ""),
        "card_read": bool(res.used_vision),      # False: the card is shown but nothing read it
        "n": len(sections),
        "rows": (max((s["row"] for s in sections), default=-1) + 1),
        "cols": (max((s["col"] for s in sections), default=-1) + 1),
        "legend": [{"label": CLASS_LABELS[c], "color": al.CLASS_COLORS[c]}
                   for c in ("acceptable", "marginal", "critical")],
        "sections": sections,
    }
