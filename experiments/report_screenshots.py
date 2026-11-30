"""Check the Streamlit app in a headless browser and take the report's screenshots of it.

    uv run --no-sync python experiments/report_screenshots.py                  # screenshots + check
    uv run --no-sync python experiments/report_screenshots.py --shots          # screenshots only
    uv run --no-sync python experiments/report_screenshots.py --shots app_compare app_nozzle_lab
    uv run --no-sync python experiments/report_screenshots.py --check          # browser check only
    uv run --no-sync python experiments/report_screenshots.py --out some/dir   # figures go there

Screenshots go to experiments/figures/app_*.png, at two device pixels per CSS pixel so that text
stays sharp in print. The check goes to results/app_check.json. The script starts its own Streamlit
server on a free port, and stops it and frees the port at the end. It needs Chrome or Edge and the
`websockets` package. It only uses the page: no app or library code is changed.

Setup of the Field run pictures: the app defaults (gusty afternoon, seed 1, medium hidden surprises,
20 gal/acre within 5%, 40 psi, 30% target coverage, model + card feedback, classic image analysis)
with one change, the fitted nozzle. The default nozzle (TP6501) cannot hold 20 gal/acre or reach the
target (D46). The nozzle was chosen by a plan-side rule, see SETUP_RULE. Section 22 is shown because
it is in the middle of the pass. It was fixed before the run was looked at.

Every number in the pictures and in the check is from a single simulated run, so it is an anecdote
and not evidence. Simulation only, no field data.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "experiments" / "figures"
CHECK = ROOT / "results" / "app_check.json"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

from demo_screenshots import free_port  # noqa: E402
from readme_media import Browser  # noqa: E402

SECTION = 22
NOZZLE = "PS3DQ0004"
SETUP = dict(preset="gusty_afternoon", seed=1, mismatch="med", policy="fast", nozzle=NOZZLE, verifier="b0")
SETUP_RULE = (
    "App defaults with one change, the nozzle. The nozzles named in the task were tried in their order "
    "(PS3DQ0004, TP6506, ULDQ2006). The first one was kept for which a model-only pass without hidden "
    "surprises had no section with an unreachable 20 gal/acre rate and no section where the model "
    "expected to miss the 30% target. PS3DQ0004: 0 and 0 of 40 sections. TP6506: 0 and 39. ULDQ2006: "
    "0 and 40. The rule uses the model's plan. The listing it came from also printed simulated "
    "outcomes without hidden surprises, so they were seen, but they were not used. The pass with "
    "hidden surprises had not been run when the choice was made.")
PRESETS = ["calm_morning", "gusty_afternoon", "hot_dry", "crosswind_shift", "marginal_limits",
           "inversion_evening"]
POLICIES = ["open", "fast", "fast_slow", "oracle", "oracle_card", "best_fixed"]
READERS = ["perfect", "noisy", "b0", "b1"]
# defects seen by eye in the pictures (2026-11-30); the app was not changed
SEEN = [
    "Feedback loop tab: the title of the chart of coverage gained by feedback is cut off at its top edge.",
    "Feedback loop tab: at a 1320 px window the last legend entries of the first two charts are cut off. At 1500 px they fit.",
    "Dashboard: at a 1240 px window (782 px dashboard) the Spray System Setup card runs under the heading "
    "LIVE FEEDBACK ADJUSTMENTS. At 1400 px it does not.",
    "Section detail: at a 1320 px window the wind compass overlaps the conditions table. At 1500 px it does not.",
    "Boom height is in inches on the dashboard, and in metres in the sidebar, the replay and Section detail.",
    "Compare: the bar chart cuts the longest strategy name at 230 px (labelLimit in charts.policy_bars), at any window "
    "width. The table shows it in full. The table scrolls sideways at normal page widths (the page is at most 1500 px wide).",
    "The dashboard uses st.components.v1.html. Streamlit logs that it is deprecated with removal after 2026-06-01.",
]
DETAIL_TABS = ["Section detail", "Recommendations", "Setting changes", "Previous run", "Feedback loop",
               "All numbers"]

# helpers defined in the page: the iframe that holds an element, visible elements, a box
HELPERS = """
window.cvF=id=>[...document.querySelectorAll('iframe')].find(f=>{try{return !!f.contentDocument.getElementById(id)}catch(e){return false}});
window.cvVis=s=>[...document.querySelectorAll(s)].filter(e=>e.getClientRects().length&&e.getBoundingClientRect().width>1);
window.cvShown=a=>a.filter(e=>e.checkVisibility({contentVisibilityAuto:true,opacityProperty:true,visibilityProperty:true})).map(e=>e.getBoundingClientRect()).filter(r=>r.height>1&&r.width>1);
window.cvPanel=t=>document.getElementById(t.getAttribute('aria-controls'));
window.cvBox=e=>{const r=e.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height}};
"""
DASH = ["rpressure", "rspeed", "rgpa", "rboom", "rcoverage", "speed", "boom", "pressure", "coverage",
        "improvement", "drift", "feedback", "reading-section", "status"]


class App(Browser):
    """The page under test: sharp screenshots, real mouse and keys, and a log of page errors."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.events: list[str] = []
        self.where = "start"

    async def call(self, method: str, **params):
        self.n += 1
        mid = self.n
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(await asyncio.wait_for(self.ws.recv(), 120))
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            self._event(msg)

    def _event(self, msg: dict) -> None:
        m, p = msg.get("method"), msg.get("params", {})
        if m == "Runtime.exceptionThrown":
            d = p["exceptionDetails"]
            txt = "exception: " + str(d.get("exception", {}).get("description") or d.get("text"))
        elif m == "Runtime.consoleAPICalled" and p.get("type") in ("error", "assert"):
            txt = "console." + p["type"] + ": " + " ".join(
                str(a.get("value") or a.get("description") or "") for a in p.get("args", []))
        elif m == "Log.entryAdded" and p["entry"].get("level") == "error":
            txt = f"log: {p['entry'].get('text')} {p['entry'].get('url', '')}"
        else:
            return
        self.events.append(f"[{self.where}] {txt[:400]}")

    async def start(self):
        for d in ("Page", "Runtime", "Log"):
            await self.call(d + ".enable")
        await self.call("Page.addScriptToEvaluateOnNewDocument", source=HELPERS)

    async def viewport(self, w: int, h: int) -> None:
        await self.call("Emulation.setDeviceMetricsOverride", width=int(w), height=int(h),
                        deviceScaleFactor=2, mobile=False)
        await asyncio.sleep(0.8)

    async def settle(self, timeout: float = 400.0, quiet: float = 1.2) -> None:
        """Wait until the script has stopped running, and has stayed stopped for a moment."""
        t0, calm = time.time(), None
        while time.time() - t0 < timeout:
            busy = await self.js("(()=>{const a=document.querySelector('[data-testid=stApp]');return !a||"
                                 "a.getAttribute('data-test-script-state')!=='notRunning'||"
                                 "!!document.querySelector('[data-testid=stSpinner]')||"
                                 "!!document.querySelector('[data-testid=stSkeleton]')})()")
            if busy:
                calm = None
            elif calm is None:
                calm = time.time()
            elif time.time() - calm > quiet:
                return
            await asyncio.sleep(0.2)
        raise TimeoutError("the app did not finish running")

    async def open(self, base: str, where: str, width: int = 1240, height: int = 3400, **q) -> None:
        self.where = where
        await self.viewport(width, height)
        await self.goto("about:blank")
        await self.goto(base + "/?" + urllib.parse.urlencode(q), "document.querySelector('[data-testid=stApp]')", 120)
        await self.settle(quiet=2.0)

    async def text(self, sel: str = "body") -> str:
        return await self.js(f"(document.querySelector({json.dumps(sel)})||{{}}).innerText||''")

    async def mouse(self, x: float, y: float) -> None:
        for t in ("mouseMoved", "mousePressed", "mouseReleased"):
            move = t == "mouseMoved"
            await self.call("Input.dispatchMouseEvent", type=t, x=x, y=y, button="none" if move else "left",
                            clickCount=0 if move else 1)
        await asyncio.sleep(0.25)

    async def key(self, name: str, code: int, n: int = 1) -> None:
        for _ in range(n):
            for t in ("keyDown", "keyUp"):
                extra = {"text": "\r"} if name == "Enter" and t == "keyDown" else {}
                await self.call("Input.dispatchKeyEvent", type=t, key=name, code=name,
                                windowsVirtualKeyCode=code, **extra)
            await asyncio.sleep(0.03)

    async def click(self, sel: str, text: str) -> bool:
        """Real mouse click on the visible element that starts with this text."""
        b = await self.js(f"(()=>{{const e=cvVis({json.dumps(sel)}).find(x=>x.innerText.trim().startsWith("
                          f"{json.dumps(text)}));if(!e)return null;e.scrollIntoView({{block:'nearest'}});return cvBox(e)}})()")
        if not b:
            return False
        await self.mouse(b["x"] + b["w"] / 2, b["y"] + b["h"] / 2)
        await asyncio.sleep(0.4)
        await self.settle()
        return True

    async def need(self, sel: str, text: str) -> None:
        if not await self.click(sel, text):
            raise RuntimeError(f"nothing to click: {text!r}")

    async def pick(self, label: str, value: str) -> None:
        """Choose a value in a Streamlit select box."""
        b = await self.js("(()=>{const e=cvVis('[data-testid=stSelectbox]').find(x=>x.innerText.trim().split('\\n')[0]==="
                          f"{json.dumps(label)});return e?cvBox(e.querySelector('input')):null}})()")
        if not b:
            raise RuntimeError(f"no select box {label!r}")
        await self.mouse(b["x"] + 5, b["y"] + b["h"] / 2)
        await self.call("Input.insertText", text=value)
        await asyncio.sleep(0.6)
        await self.key("Enter", 13)
        await asyncio.sleep(0.6)
        await self.settle()

    async def slider(self, label: str, key: str, code: int, n: int = 1) -> None:
        ok = await self.js("(()=>{const e=cvVis('[data-testid=stSlider]').find(x=>x.innerText.trim().startsWith("
                           f"{json.dumps(label)}));const t=e&&e.querySelector('[role=slider],input[type=range]');if(t)t.focus();return !!t}})()")
        if not ok:
            raise RuntimeError(f"no slider {label!r}")
        await self.key(key, code, n)
        await asyncio.sleep(0.8)
        await self.settle()

    async def frame(self, marker: str, expr: str):
        """Evaluate in the canvas page whose document has this element id."""
        return await self.js(f"cvF({json.dumps(marker)}).contentWindow.eval({json.dumps(expr)})")

    async def frame_click(self, marker: str, el: str, fx: float = 0.5) -> None:
        """Real mouse click on an element inside a canvas page, at this share of its width."""
        r = await self.js(f"cvBox(cvF({json.dumps(marker)}))")
        p = await self.frame(marker, f"(()=>{{const r=document.getElementById('{el}').getBoundingClientRect();"
                                     "return {x:r.x,y:r.y,w:r.width,h:r.height}})()")
        await self.mouse(r["x"] + p["x"] + fx * p["w"], r["y"] + p["y"] + p["h"] / 2)

    async def blur(self) -> None:
        """Take keyboard focus and the pointer off the page, so no outline or tooltip is in a picture."""
        await self.js("document.activeElement&&document.activeElement.blur()")
        await self.call("Input.dispatchMouseEvent", type="mouseMoved", x=2, y=2)
        await asyncio.sleep(0.4)

    async def seek(self, marker: str, t: float) -> None:
        """Stop the canvas clock at t (in sections). Used for pictures only, not for the check."""
        await self.frame(marker, f"t={t};playing=false;if(typeof sync==='function')sync();0")
        await asyncio.sleep(1.5)

    async def box(self, expr: str) -> dict:
        return await self.js(f"cvBox({expr})")

    async def save(self, path: Path, b: dict, pad: float = 6) -> None:
        x, y = max(0, b["x"] - pad), max(0, b["y"] - pad)
        await self.shot(path, {"x": round(x), "y": round(y), "width": round(b["w"] + b["x"] - x + pad),
                               "height": round(b["h"] + b["y"] - y + pad)})
        print("wrote", path, flush=True)

    async def tracebacks(self) -> list[str]:
        return await self.js("[...document.querySelectorAll('[data-testid=stException]')].map(e=>e.innerText.slice(0,400))")

    async def kpis(self) -> dict:
        return await self.js("Object.fromEntries([...document.querySelectorAll('.cv-kpi')].map(e=>"
                             "[e.querySelector('.l').textContent.trim(),(e.querySelector('.v').innerText.trim()+' ('+"
                             "e.querySelector('.s').innerText.trim()+')')]))")

    async def alerts(self) -> list[str]:
        return await self.js("cvVis('[data-testid=stAlert]').map(e=>e.innerText.trim())")

    async def dash(self) -> dict:
        return await self.frame("rpressure", "Object.fromEntries(" + json.dumps(DASH)
                                + ".map(i=>[i,document.getElementById(i).textContent]))")

    async def panel(self) -> dict:
        """Box around the visible content of the open tab (the inner one, where tabs are nested)."""
        return await self.js(
            "(()=>{const t=cvVis('[role=tab][aria-selected=true]'),q=cvPanel(t[t.length-1]),r=q.getBoundingClientRect(),"
            "c=cvShown([...q.querySelectorAll('[data-testid=stElementContainer],[data-testid=stExpander]')]);"
            "const y=Math.min(...c.map(e=>e.top)),b=Math.max(...c.map(e=>e.bottom));return {x:r.x,y:y,w:r.width,h:b-y}})()")

    async def click_tile(self, section: int) -> None:
        """Real mouse click on a section in the replay's field map."""
        r = await self.box("cvF('cv')")
        p = await self.frame("cv", f"(()=>{{const c=tileXY({section - 1}),r=cv.getBoundingClientRect();"
                             "return {x:r.x+c.x+LA.cw/2,y:r.y+c.y+LA.ch/2}})()")
        await self.mouse(r["x"] + p["x"], r["y"] + p["y"])
        await asyncio.sleep(1.0)
        await self.settle()

    async def detail_section(self) -> int:
        return int(await self.js("cvVis('[data-testid=stSlider]').find(x=>x.innerText.trim().startsWith('Section'))"
                                 ".querySelector('[role=slider],input[type=range]').getAttribute('aria-valuenow')||cvVis('[data-testid=stSlider]').find(x=>x.innerText.trim().startsWith('Section')).querySelector('input').value"))


# ------------------------------------------------------------------ server

class Server:
    """A fresh Streamlit server on a free port. It is stopped, and the port checked, on exit."""

    def __enter__(self):
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.log = Path(tempfile.gettempdir()) / f"cv_streamlit_{self.port}.log"
        env = {**os.environ, "UV_NO_SYNC": "1", "PYTHONUNBUFFERED": "1"}
        self.fh = open(self.log, "w", encoding="utf8")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "main.py"), "--server.headless", "true",
             "--server.port", str(self.port), "--server.address", "127.0.0.1", "--server.fileWatcherType", "none",
             "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=self.fh, stderr=subprocess.STDOUT, env=env)
        for _ in range(120):
            try:
                urllib.request.urlopen(self.base + "/_stcore/health", timeout=1)
                return self
            except OSError:
                time.sleep(0.5)
        self.__exit__()
        raise SystemExit(f"Streamlit did not start, see {self.log}")

    def __exit__(self, *exc):
        if os.name == "nt":     # the venv launcher starts a child python: stop the whole tree
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
        else:
            self.proc.terminate()
        self.proc.wait(timeout=20)
        self.fh.close()
        self.released = False
        for _ in range(40):
            with socket.socket() as s:
                self.released = s.connect_ex(("127.0.0.1", self.port)) != 0
            if self.released:
                break
            time.sleep(0.25)
        print(f"server stopped, port {self.port} released: {self.released}", flush=True)

    def log_errors(self) -> tuple[list[str], int]:
        """Error lines of the server log, and how often Windows reported a closed browser connection.
        Every page change closes the old websocket. asyncio then logs a ConnectionResetError
        (WinError 10054) with a traceback of its own. It holds no app code and is counted apart."""
        self.fh.flush()
        blocks, cur = [], None
        for s in self.log.read_text(encoding="utf8", errors="replace").splitlines():
            if s.startswith(("Exception in callback", "Traceback")) and cur is None:
                cur = []
            if cur is not None:
                cur.append(s)
                if not s.startswith((" ", "Traceback", "Exception in callback", "handle:")):
                    blocks.append(cur)
                    cur = None
            elif "Uncaught app" in s or "Traceback" in s or "Error:" in s:
                blocks.append([s])
        if cur:
            blocks.append(cur)
        reset = [b for b in blocks if "ConnectionResetError" in b[-1] and not any("coverageai" in x for x in b)]
        return [" | ".join(b)[:600] for b in blocks if b not in reset], len(reset)


# ------------------------------------------------------------------ screenshots

FIELD_SHOTS = ["app_field_overview", "app_sidebar", "app_field_dashboard", "app_field_replay",
               "app_section_detail", "app_feedback_tab"]
SHOTS = FIELD_SHOTS + ["app_compare", "app_nozzle_lab"]


async def take_shots(b: App, base: str, out: Path, names: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if set(names) & set(FIELD_SHOTS):
        await b.open(base, "shots: field run", **SETUP)
    if "app_field_overview" in names:
        await b.viewport(1560, 2100)
        await b.seek("rpressure", SECTION - 0.45)
        await b.seek("cv", SECTION - 0.45)
        await b.blur()
        bottom = await b.js("document.querySelector('.cv-kpis').getBoundingClientRect().bottom")
        await b.save(out / "app_field_overview.png", {"x": 0, "y": 0, "w": 1560, "h": bottom + 8}, 0)
    if "app_sidebar" in names:
        await b.viewport(1240, 2400)
        await b.blur()
        box = await b.js("(()=>{const s=document.querySelector('[data-testid=stSidebar]'),b=s.getBoundingClientRect(),"
                         "c=cvShown([...s.querySelectorAll('[data-testid=stElementContainer],[data-testid=stExpander]')]);"
                         "const y=Math.min(...c.map(r=>r.top)),e=Math.max(...c.map(r=>r.bottom));"
                         "return {x:b.x,y:y-12,w:b.width,h:e-y+24}})()")
        await b.save(out / "app_sidebar.png", box, 0)
    if "app_field_dashboard" in names:
        await b.viewport(1400, 3400)
        await b.seek("rpressure", SECTION - 0.45)
        await b.blur()
        await b.save(out / "app_field_dashboard.png", await b.box("cvF('rpressure')"))
    if "app_field_replay" in names:
        await b.viewport(1480, 3400)
        await b.seek("cv", SECTION - 0.45)
        await b.blur()
        await b.save(out / "app_field_replay.png", await b.box("cvF('cv')"))
    if {"app_section_detail", "app_feedback_tab"} & set(names):
        await b.viewport(1500, 4200)
        await b.click_tile(SECTION)
    for shot, tab in (("app_section_detail", "Section detail"), ("app_feedback_tab", "Feedback loop")):
        if shot in names:
            await b.need("[role=tab]", tab)
            await asyncio.sleep(2.0)
            await b.blur()
            await b.save(out / f"{shot}.png", await b.panel(), 8)
    if "app_compare" in names:
        await b.open(base, "shots: compare", width=2320, height=2400, seeds=5,
                     **{k: v for k, v in SETUP.items() if k != "nozzle"})
        await b.need("[role=tab]", "Compare strategies")
        # picture only: lift the page's 1500 px limit so that the table shows all its columns
        await b.js("(()=>{const e=document.createElement('style');e.textContent="
                   "'.block-container{max-width:none !important}';document.head.append(e)})()")
        await b.need("button", "Run comparison")
        await asyncio.sleep(2.0)
        await b.blur()
        await b.save(out / "app_compare.png", await b.panel(), 8)
    if "app_nozzle_lab" in names:
        await b.open(base, "shots: lab", width=1320, height=3400, **SETUP)
        await b.need("[role=tab]", "Nozzle lab")
        await asyncio.sleep(1.5)
        # the animation and the curves are two tabs of the view: the picture joins both, each with its tab row
        rows = "(()=>{const t=cvVis('[role=tab]');return cvBox(t[t.length-1].closest('[role=tablist]'))})()"
        parts = [out / "_lab_1.png", out / "_lab_2.png"]
        top = await b.js("cvPanel(cvVis('[role=tab][aria-selected=true]')[0]).getBoundingClientRect().top") + 18
        p = await b.panel()
        await b.save(parts[0], {"x": p["x"], "y": top, "w": p["w"], "h": p["y"] + p["h"] - top}, 8)
        await b.need("[role=tab]", "Pressure and wind")
        await asyncio.sleep(2.0)
        await b.blur()
        p, r = await b.panel(), await b.js(rows)
        await b.save(parts[1], {"x": p["x"], "y": r["y"], "w": p["w"], "h": p["y"] + p["h"] - r["y"]}, 8)
        ims = [Image.open(q).convert("RGB") for q in parts]
        im = Image.new("RGB", (max(i.width for i in ims), sum(i.height for i in ims)), (14, 17, 23))
        im.paste(ims[0], (0, 0))
        im.paste(ims[1], (0, ims[0].height))
        im.save(out / "app_nozzle_lab.png")
        for i, q in zip(ims, parts):
            i.close()
            q.unlink()
        print("wrote", out / "app_nozzle_lab.png", "(two tabs joined)", flush=True)


# ------------------------------------------------------------------ check

async def check(b: App, srv: Server) -> dict:
    """Use the app as a person would and record what it shows. A failed step does not stop the rest."""
    base, checks, extra = srv.base, [], {}
    cards_off = dict(cards=0)

    def add(cid: str, what: str, ok, detail) -> None:
        checks.append({"id": cid, "what": what, "result": ok if isinstance(ok, str) else "pass" if ok else "fail",
                       "detail": detail})
        print(f"{checks[-1]['result']:5s} {cid}: {str(detail)[:220]}", flush=True)

    async def step(cid: str, what: str, coro) -> None:
        b.where = cid
        n = len(b.events)
        try:
            ok, detail = await coro()
            tb = await b.tracebacks()
            if tb:
                ok, detail = False, {"detail": detail, "tracebacks": tb}
        except Exception as e:
            ok, detail = False, f"the check itself stopped: {type(e).__name__}: {e} {traceback.format_exc()[-300:]}"
        if len(b.events) > n and isinstance(detail, dict):
            detail["console_errors"] = len(b.events) - n
        add(cid, what, ok, detail)

    async def side() -> str:
        return await b.text("[data-testid=stSidebar]")

    async def ran() -> str:
        return next((s for s in (await side()).splitlines() if s.startswith("Showing the last run")), "")

    async def has_run() -> bool:
        return bool(await ran()) and bool(await b.js("!!cvF('rpressure')&&!!cvF('cv')"))

    # ---- strategies, readers, presets (Field run, one 40-section pass each)
    for p in POLICIES:
        async def f(p=p):
            await b.open(base, "policy_" + p, **{**SETUP, **cards_off, "verifier": "perfect", "policy": p})
            if p == "best_fixed":
                a = await b.alerts()
                ok = any("cannot enforce the requested GPA target" in s for s in a) and not await has_run()
                return ok, {"messages": a, "kpis": await b.kpis()}
            return await has_run(), {"status": await ran(), "kpis": await b.kpis()}
        await step(f"policy_{p}", "Field run with strategy " + p
                   + (": blocked with a message, no pass runs" if p == "best_fixed" else ": the pass runs"), f)
    for r in READERS:
        async def f(r=r):
            t0 = time.time()
            await b.open(base, "reader_" + r, **{**SETUP, "verifier": r})
            wall = time.time() - t0
            first = await ran()
            await b.need("button", "Run pass")
            second = await ran()
            extra.setdefault("pass_seconds_shown_by_app", {})[r] = {"first run": first, "run again": second}
            return await has_run(), {"first_run": first, "run_again": second, "kpis": await b.kpis(),
                                     "page_open_to_settled_s": round(wall, 1)}
        await step(f"reader_{r}", f"Field run with card reader {r}, paper cards shown, 40 sections, run twice", f)
    for p in PRESETS:
        async def f(p=p):
            await b.open(base, "preset_" + p, **{**SETUP, **cards_off, "verifier": "perfect", "preset": p})
            weather = await b.frame("rpressure", "document.getElementById('weather').textContent")
            return await has_run(), {"weather_shown": weather, "kpis": await b.kpis(), "warnings": await b.alerts()}
        await step(f"preset_{p}", f"Field run with weather preset {p}", f)

    # ---- default setup (no URL parameters)
    async def f():
        await b.open(base, "default_setup")
        await b.frame_click("rpressure", "play")
        s = await side()
        extra["default_setup"] = {"note": "What the app shows with no change to any input. One run, an anecdote.",
                                  "sidebar": [x for x in s.splitlines() if x.strip()][:40],
                                  "kpis": await b.kpis(), "warnings": await b.alerts(), "status": await ran()}
        d = extra["default_setup"]
        return any("could not reach the target rate" in x for x in d["warnings"]), {
            "kpis": d["kpis"], "warnings": d["warnings"]}
    await step("default_setup_warns", "Default Field run (TP6501, 20 gal/acre): the app warns that the rate is not reached", f)

    async def f():
        await b.open(base, "unreachable_rate", **{**SETUP, **cards_off, "verifier": "perfect"})
        before = await b.alerts()
        await b.slider("Target spray rate", "End", 35)
        stale = "Inputs changed since this run" in await side()
        await b.need("button", "Run pass")
        a = await b.alerts()
        k = await b.kpis()
        return (stale and not any("could not reach" in x for x in before)
                and any("could not reach the target rate" in x for x in a)), {
            "input": f"{NOZZLE}, target rate slider moved to 80 gal/acre", "stale_note_before_run": stale,
            "warnings_at_20_gal_acre": before, "warnings_at_80_gal_acre": a, "kpis": k}
    await step("unreachable_rate_warns", "A target rate the nozzle cannot reach warns after the run", f)

    async def f():
        await b.open(base, "tolerance_tile", **{**SETUP, **cards_off, "verifier": "perfect"})
        await b.slider("GPA target tolerance", "Home", 36)
        await b.slider("GPA target tolerance", "ArrowRight", 39, 10)
        await b.need("button", "Run pass")
        k = await b.kpis()
        return "± 10%" in k["Spray volume"], {"tolerance_input": "10%", "spray_volume_tile": k["Spray volume"]}
    await step("tolerance_shown_on_tile", "The Spray volume tile shows the GPA tolerance that was set", f)

    # ---- screenshot setup: dashboard, replay, detail tabs
    async def f():
        await b.open(base, "setup", **SETUP)
        extra["setup_run"] = {"kpis": await b.kpis(), "warnings": await b.alerts(), "status": await ran()}
        return await has_run(), extra["setup_run"]
    await step("screenshot_setup_runs", f"The setup of the screenshots runs ({NOZZLE}, image reader b0)", f)

    async def f():
        await b.frame_click("rpressure", "reset")
        await asyncio.sleep(0.5)
        a = await b.dash()
        await b.frame_click("rpressure", "play")
        await asyncio.sleep(4.0)
        c = await b.dash()
        await b.frame_click("rpressure", "play")
        await asyncio.sleep(0.4)
        p1 = await b.dash()
        await asyncio.sleep(1.5)
        p2 = await b.dash()
        moved = a["status"] != c["status"] and any(a[k] != c[k] for k in DASH[:5])
        return moved and p1 == p2, {"at_reset": a, "after_4_s_of_play": c, "pause_holds": p1 == p2}
    await step("dashboard_play", "Dashboard: Reset, Play and Pause work and the readouts follow", f)

    async def f():
        got = {}
        for fx in (0.25, 0.55, 0.9):
            await b.frame_click("rpressure", "scrub", fx)
            await asyncio.sleep(0.7)
            got[str(fx)] = await b.dash()
        return len({d["status"] for d in got.values()}) == 3 and \
            len({json.dumps([d[k] for k in DASH[:5]]) for d in got.values()}) > 1, got
    await step("dashboard_scrub", "Dashboard: clicking the scrub bar moves the readouts to that section", f)

    async def f():
        got = {}
        for k in (22, 7, 35):
            await b.click_tile(k)
            await b.need("[role=tab]", "Section detail")
            steps = await b.js("cvVis('.cv-loop .t, .cv-loop .d').length&&cvVis('.cv-loop')[0].innerText.slice(0,40)")
            got[str(k)] = {"section_slider": await b.detail_section(), "first_step": steps}
        return all(v["section_slider"] == int(k) for k, v in got.items()), got
    await step("replay_click_selects_section", "Clicking a section in the replay opens it in Section detail", f)

    async def f():
        await b.click_tile(SECTION)
        await b.need("[role=tab]", "Section detail")
        words = await b.js("cvVis('.cv-loop')[0].innerText+' '+cvVis('.cv-panel').map(e=>e.innerText).join(' ')")
        shown = re.findall(r"[\d.]+ mph", words)
        return bool(shown) and set(shown) == {"8.7 mph"}, {"section": SECTION, "speeds_shown": shown}
    await step("section_detail_speed", "Section detail shows the travel speed as 8.7 mph, with one decimal", f)

    async def f():
        rows = await b.frame("cv", "document.getElementById('kinfo').innerText")
        return "Without feedback" in rows, {"rows": rows}
    await step("replay_loop_rows", "The replay shows the loop rows, with the Without feedback row", f)

    async def f():
        got = {}
        for t in DETAIL_TABS:
            await b.need("[role=tab]", t)
            await asyncio.sleep(0.8)
            p = await b.panel()
            got[t] = {"height_px": round(p["h"]), "tracebacks": await b.tracebacks()}
        # the second run gives "Previous run" something to show
        await b.need("button", "Run pass")
        await b.need("[role=tab]", "Previous run")
        got["Previous run, after a second run"] = {"shows_table": "Result of the run" in await b.text(),
                                                   "tracebacks": await b.tracebacks()}
        ok = all(v.get("height_px", 100) > 20 and not v["tracebacks"] for v in got.values())
        return ok and got["Previous run, after a second run"]["shows_table"], got
    await step("detail_tabs", "All detail tabs render without an exception", f)

    async def f():
        tmp = Path(tempfile.mkdtemp(prefix="cv_dl_"))
        try:
            await b.call("Page.setDownloadBehavior", behavior="allow", downloadPath=str(tmp))
            await b.need("[role=tab]", "All numbers")
            names = await b.js("cvVis('[data-testid=stDownloadButton]').map(e=>e.innerText.trim())")
            for n in names:
                await b.need("[data-testid=stDownloadButton] button", n)
                await asyncio.sleep(2.0)
            files = {}
            for p in sorted(tmp.glob("*.csv")):
                with open(p, newline="", encoding="utf8") as fh:
                    rows = list(csv.reader(fh))
                files[p.name] = {"data_rows": len(rows) - 1, "columns": len(rows[0])}
            return len(files) == 2 and all(v["data_rows"] == 40 for v in files.values()), {"buttons": names, "files": files}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    await step("csv_downloads", "Both CSV download buttons are present and give a 40-row file", f)

    async def f():
        await b.open(base, "learning_tab", **{**SETUP, **cards_off, "verifier": "perfect", "policy": "fast_slow"})
        ok = await b.click("[role=tab]", "Learning between passes")
        return ok, {"tab_found": ok}
    await step("learning_tab", "The Learning between passes tab renders for the learning strategy", f)

    # ---- compare
    for n in (1, 3):
        async def f(n=n):
            await b.open(base, f"compare_{n}", seeds=n, **{**cards_off, "verifier": "b0"})
            await b.need("[role=tab]", "Compare strategies")
            t0 = time.time()
            await b.need("button", "Run comparison")
            wall = time.time() - t0
            body = await b.text()
            chips = await b.text(".cv-chips")
            want = "One seed is one field" if n == 1 else f"Mean over {n} fields"
            charts = await b.js("cvVis('[data-testid=stVegaLiteChart]').length")
            frames = await b.js("cvVis('[data-testid=stDataFrame]').length")
            return want in body and charts >= 3 and frames >= 1, {
                "chips": chips, "charts": charts, "tables": frames, "wall_s": round(wall, 1), "warnings": await b.alerts()}
        await step(f"compare_{n}_seed", f"Compare strategies with {n} seed(s), four strategies, model-picked nozzle", f)

    async def f():
        await b.open(base, "compare_warning", seeds=1, **cards_off)
        await b.need("[role=tab]", "Compare strategies")
        await b.pick("Nozzle", "TP6501")
        await b.need("button", "Run comparison")
        a = await b.alerts()
        return any("reaches the target in no section" in x for x in a), {"chips": await b.text(".cv-chips"), "warnings": a}
    await step("compare_nozzle_warning", "Compare with TP6501: the page says the rows are alike and why", f)

    # ---- nozzle lab
    async def f():
        await b.open(base, "lab", **cards_off)
        await b.need("[role=tab]", "Nozzle lab")
        sig = "cvPanel(cvVis('[role=tab][aria-selected=true]')[0]).innerText"
        first = await b.js(sig)
        out = {}
        for label, keys in (("Pressure", ("ArrowRight", 39, 10)), ("Wind speed", ("ArrowRight", 39, 20)),
                            ("Boom height", ("ArrowRight", 39, 10))):
            before = await b.js(sig)
            await b.slider(label, *keys)
            after = await b.js(sig)
            out[label] = before != after
        before = await b.js(sig)
        await b.pick("Nozzle type", "ULD")
        out["Nozzle type"] = before != await b.js(sig)
        out["iframes_on_screen"] = await b.js("cvVis('iframe').length")
        out["charts_on_screen"] = await b.js("cvVis('[data-testid=stVegaLiteChart]').length")
        out["text_at_start"], out["text_at_end"] = first[:300], (await b.js(sig))[:300]
        return all(v for k, v in out.items() if isinstance(v, bool)), out
    await step("lab_updates", "Nozzle lab: the page updates when a control changes, with no Run button", f)

    # ---- URL parameters
    async def f():
        q = dict(preset="hot_dry", policy="oracle", mismatch="high", seed=7, nozzle="XR-04", verifier="noisy",
                 cards=0, feedback="rule", calibrate=0)
        await b.open(base, "url", **q)
        sel = await b.js("Object.fromEntries(cvVis('[data-testid=stSelectbox]').map(e=>{const l=e.innerText.trim().split('\\n');"
                         "const i=e.querySelector('input');return [l[0],(i&&i.value)||l[1]||'']}))")
        seed = await b.js("cvVis('[data-testid=stNumberInput] input')[0].value")
        s = await side()
        chk = await b.js("Object.fromEntries([...document.querySelectorAll('[data-testid=stCheckbox]')].map(e=>"
                         "[e.innerText.trim(),e.querySelector('input').checked]))")
        ok = ("Hot and dry" in str(sel) and "Knows hidden" in str(sel) and "XR11004" in str(sel)
              and "Noisy" in str(sel) and seed == "7" and "High" in s)
        await b.open(base, "url_bad", preset="nonsense", seed="abc", nozzle="??", cards=0, verifier="perfect")
        bad = await has_run()
        return ok and bad, {"params": q, "select_boxes": sel, "seed": seed, "checkboxes": chk,
                            "invalid_values_fall_back_and_run": bad}
    await step("url_parameters", "URL parameters set the inputs (catalog key XR-04 too), bad values fall back", f)

    # ---- errors collected over the whole session
    log_bad, resets = srv.log_errors()
    page_bad = [c["id"] for c in checks if "Traceback (most recent" in str(c["detail"])
                or (isinstance(c["detail"], dict) and c["detail"].get("tracebacks"))]
    add("no_python_traceback", "No Python traceback on any page, and none from the app in the server log",
        not log_bad and not page_bad,
        {"server_log_errors": log_bad, "pages_with_a_traceback": page_bad, "closed_connection_notices": resets,
         "note": "A closed connection notice is asyncio on Windows (WinError 10054) when the browser leaves a page. "
                 "It comes from the test moving between pages and holds no app code."})
    kinds: dict[str, dict] = {}
    for e in b.events:
        where, txt = e.split("] ", 1)
        k = kinds.setdefault(txt[:300], {"count": 0, "pages": []})
        k["count"] += 1
        if where[1:] not in k["pages"]:
            k["pages"].append(where[1:])
    add("no_js_console_errors", "No JavaScript exception or console error on any page", not kinds,
        {"distinct_messages": kinds})

    import streamlit
    import torch
    ver = (await b.call("Browser.getVersion"))["product"]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    n = {r: sum(c["result"] == r for c in checks) for r in ("pass", "fail")}
    return {
        "what": "Check of the Streamlit app in a headless browser. Simulation only. Every number is from a "
                "single app run: an anecdote, not evidence.",
        "made_by": "experiments/report_screenshots.py --check",
        "date": dt.date.today().isoformat(), "streamlit": streamlit.__version__, "browser": ver,
        "python": platform.python_version(), "os": platform.platform(),
        "commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "working_tree": "The checked code is this commit plus uncommitted changes, which hold the D46 fix "
                        "(Compare strategies has its own nozzle input) and the two display fixes of 2026-11-30: the Spray "
                        "volume tile shows the tolerance that was set, and travel speed in mph has one decimal.",
        "uncommitted_code_files": git("diff", "--name-only", "HEAD", "--", "app", "src", "config").splitlines(),
        "summary": n,
        "timing_note": "Pass times are the ones the app shows after a run of 40 sections with paper cards. They "
                       "include drawing and reading the cards. The b0 and b1 readers ran on the CPU: the app loads the "
                       "U-Net with UNetVerifier(), whose default device is the CPU. torch " + torch.__version__ + ", CUDA available: "
                       f"{torch.cuda.is_available()}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "")
                       + ". The machine may have been loaded by a test run at the same time.",
        "timings": extra.get("pass_seconds_shown_by_app"),
        "screenshot_setup": {"url_parameters": SETUP, "other_inputs": "app defaults: target rate 20 gal/acre "
                             "within 5%, 40 psi, target coverage 30%, priority 0.6, calibrated reader, trained card feedback",
                             "section_shown": SECTION, "how_chosen": SETUP_RULE,
                             "compare": "5 seeds (1 to 5), four default strategies, nozzle picked by the model for each "
                                        "field, card images not read (true coverage), same weather and surprises",
                             "nozzle_lab": "the lab's own default inputs"},
        "screenshot_setup_run": {"note": "One run, an anecdote.", **extra.get("setup_run", {})},
        "default_setup_run": extra.get("default_setup"),
        "seen_by_eye": SEEN,
        "checks": checks,
    }


async def run(args) -> dict | None:
    with Server() as srv:
        async with App(1500, 1100) as b:
            await b.start()
            if not args.check:
                await take_shots(b, srv.base, Path(args.out).resolve(), args.shots or SHOTS)
            if args.check or args.shots is None:
                rec = await check(b, srv)
            else:
                return None
    rec["server_port_released"] = srv.released
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", nargs="*", choices=SHOTS, default=None, help="screenshots only (all, or these)")
    ap.add_argument("--check", action="store_true", help="browser check only")
    ap.add_argument("--out", default=str(FIG), help="folder for the screenshots")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    rec = asyncio.run(run(args))
    if rec is not None:
        CHECK.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
        print("wrote", CHECK, rec["summary"])


if __name__ == "__main__":
    main()
