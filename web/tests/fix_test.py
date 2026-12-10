"""Fix (QC editor, 0.1.31): accuracy of the rule-based landmark guesses on synthetic events, then the
buttons in the QC editor.

    python tests/fix_test.py [--n 300] [--seed 1] [--chromium PATH] [--no-browser] [--show]

Part 1 makes events that look like the lab's (from screenshots of real traps): the optical signal rises
in one to three steps over 10-250 ms, the plateau drifts and dips, the fall drops steeply then settles over
up to 150 ms; some traps have a hump in front of them. The electrical signal wanders, may step to another
level during the trap, and has an entry spike within 80 ms of the optical rise and an exit spike within
80 ms of the start of the fall, of either sign; one in five has no entry spike, one in five no exit spike.
Everything goes through the display's 8-pole 100 Hz Bessel filter. The event's window is drawn the way
event CSVs draw them (often tight: the trap can end after the window). The test feeds fixer.guess the
window only (no landmarks) and checks every landmark against the truth (shifted by the filter's delay).

Part 2 (with a browser) opens the QC editor on a synthetic set whose landmarks were put in the wrong
places and checks Fix optical, Fix electrical and Fix all: the points move, nothing is saved until Save,
Revert puts them back, keys O, E and F do the same.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from nanotag import fixer  # noqa: E402

FS = 10000.0


def lowpass(x):
    sos = signal.bessel(8, 100.0 / (FS / 2), output="sos")
    return signal.sosfilt(sos, x)


def filter_delay():
    x = np.r_[np.zeros(2000), np.ones(2000)]
    y = lowpass(x)
    return (np.argmax(y >= 0.5) - 2000) / FS


def colored(rng, n, sd, corr_s):
    k = max(1, int(corr_s * FS))
    w = rng.normal(0, 1, n + k)
    y = np.convolve(w, np.ones(k) / np.sqrt(k), mode="valid")[:n]
    return sd * y


def make_event(rng):
    """(t, optical, electrical, window (a, b), truth {field: time}, spikes {'entry': bool, 'exit': bool})."""
    dur = rng.uniform(0.25, 2.5)
    pre_len, post_len = rng.uniform(1.0, 1.6), rng.uniform(1.0, 1.6)
    n = int((pre_len + dur + post_len + 0.6) * FS)
    t = np.arange(n) / FS + rng.uniform(10, 300)
    t0 = t[0]
    o1 = t0 + pre_len
    rise = rng.uniform(0.01, 0.25)
    o2 = o1 + rise
    fall_start = o1 + dur
    steep = rng.uniform(0.01, 0.06)
    settle = rng.uniform(0.01, 0.15)
    amp = rng.uniform(0.08, 0.2)
    base = rng.uniform(1.0, 3.0)
    post = base + rng.normal(0, 0.1 * amp)
    opt = np.full(n, base)
    # stepped rise
    steps = rng.integers(1, 4)
    cuts = np.sort(rng.uniform(0, 1, steps - 1))
    edges = np.r_[0, cuts, 1] * rise + o1
    fr = np.sort(rng.uniform(0.15, 0.9, steps - 1))
    levels = np.r_[fr, 1.0]
    for k in range(steps):
        m = (t >= edges[k]) & (t < edges[k + 1])
        lo_ = 0 if k == 0 else levels[k - 1]
        opt[m] = base + amp * (lo_ + (levels[k] - lo_) * np.clip((t[m] - edges[k]) / max(0.004, (edges[k + 1] - edges[k]) * 0.3), 0, 1))
    o2 = edges[-2] + max(0.004, (edges[-1] - edges[-2]) * 0.3)      # the last sub-step is complete here
    plat = (t >= edges[-1]) & (t < fall_start)
    drift = np.cumsum(rng.normal(0, 1, n)) / np.sqrt(FS) * 0.03 * amp
    drift -= drift[np.argmax(plat)] if plat.any() else 0
    opt[plat] = base + amp + drift[plat] - 0.15 * amp * (rng.uniform() < 0.4) * np.exp(-((t[plat] - (o2 + fall_start) / 2) / 0.03) ** 2)
    # fall: steep to 70-90 %, then settle
    drop = rng.uniform(0.7, 0.95)
    top = base + amp + drift[np.searchsorted(t, fall_start) - 1] if plat.any() else base + amp
    m = (t >= fall_start) & (t < fall_start + steep)
    opt[m] = top - (top - post) * drop * (t[m] - fall_start) / steep
    m = t >= fall_start + steep
    mid = top - (top - post) * drop
    opt[m] = post + (mid - post) * np.exp(-(t[m] - fall_start - steep) / settle)
    # truth for O3: where the settle is within 5 % of the step
    o3 = fall_start + steep + settle * np.log(max(1.0, (mid - post) / (0.05 * (top - post)))) if mid > post else fall_start + steep
    # a hump in front of some traps
    if rng.uniform() < 0.35:
        h0 = o1 - rng.uniform(0.6, 0.9)
        m = (t >= h0) & (t < h0 + 0.3)
        opt[m] += rng.uniform(0.3, 0.5) * amp * (t[m] - h0) / 0.3
    opt += colored(rng, n, amp * rng.uniform(0.02, 0.06), 0.004) + rng.normal(0, amp * 0.01, n)

    # electrical
    sd = rng.uniform(60, 200)
    elec = 12000 + colored(rng, n, sd * 3, 0.3) + colored(rng, n, sd, 0.004)
    if rng.uniform() < 0.7:                     # a level step during the trap
        ts = rng.uniform(o2 + 0.05, max(o2 + 0.06, fall_start - 0.15))
        hi_ = rng.choice([-1, 1]) * rng.uniform(4, 12) * sd
        back = rng.uniform() < 0.5
        m = (t >= ts) & ((t < fall_start - 0.12) if back else (t >= ts))
        elec[m] += hi_
    spikes = {}
    e2 = e3 = None
    for name, at in (("entry", o1), ("exit", fall_start)):
        has = rng.uniform() > 0.2
        spikes[name] = has
        if not has:
            continue
        c = at + rng.uniform(-0.08, 0.08)
        w = rng.uniform(0.003, 0.01)
        a_ = rng.choice([-1, 1]) * rng.uniform(8, 25) * sd
        elec += a_ * np.exp(-0.5 * ((t - c) / w) ** 2)
        if name == "entry":
            e2 = c
        else:
            e3 = c
    opt_f, elec_f = lowpass(opt), lowpass(elec)
    a = o1 - rng.uniform(0.0, 0.25)
    b = o3 - rng.uniform(-0.25, 0.35)
    b = max(b, a + 0.1)
    truth = {"event_start": o1, "event_plateau": o2, "event_end": o3, "fall_start": fall_start,
             "entry_peak_t": e2, "exit_peak_t": e3}
    return t, opt_f, elec_f, (a, b), truth, spikes, sd


def accuracy(n, seed, show=False):
    rng = np.random.default_rng(seed)
    d = filter_delay()
    err = {k: [] for k in ("event_start", "event_plateau", "event_end", "entry_peak_t", "exit_peak_t")}
    order_bad, snr_present, snr_absent, fails = 0, [], [], 0
    for i in range(n):
        t, opt, elec, (a, b), truth, spikes, sd = make_event(rng)
        try:
            r = fixer.guess(t, opt, elec, FS, a, b, "all", {})
        except fixer.FixError as ex:
            fails += 1
            print("  failed:", ex)
            continue
        g = r["times"]
        for k in ("event_start", "event_plateau", "event_end"):
            err[k].append(g[k] - truth[k] - d)
        for k, s in (("entry_peak_t", "entry"), ("exit_peak_t", "exit")):
            if spikes[s]:
                err[k].append(g[k] - truth[k] - d)
            (snr_present if spikes[s] else snr_absent).append(abs(r["notes"][s + "_snr"]))
        ts = [g[f] for f in fixer.OPT_F]
        te = [g[f] for f in fixer.ELEC_F]
        if not (ts[0] < ts[1] <= ts[2] and te[0] < te[1] < te[2] < te[3]):
            order_bad += 1
        if show and i < 8:
            print(f"  ev{i}: " + ", ".join(f"{k}={1000 * (g[k] - truth[k] - d):+.0f}ms" for k in err if truth.get(k) is not None))
    print(f"  {n} synthetic events, filter delay {1000 * d:.1f} ms, failures {fails}, out of order {order_bad}")
    lab = {"event_start": "O1", "event_plateau": "O2", "event_end": "O3", "entry_peak_t": "E2 (spike there)",
           "exit_peak_t": "E3 (spike there)"}
    res = {}
    for k, v in err.items():
        v = np.abs(np.array(v)) * 1000
        res[k] = (np.median(v), np.percentile(v, 90), np.mean(v <= 20), np.mean(v <= 50))
        print(f"  {lab[k]:18s} median {res[k][0]:6.1f} ms   90th pct {res[k][1]:6.1f} ms   within 20 ms {100 * res[k][2]:5.1f} %   within 50 ms {100 * res[k][3]:5.1f} %")
    sp, sa = np.array(snr_present), np.array(snr_absent)
    print(f"  spike/noise where there is a spike: median {np.median(sp):.1f} (10th pct {np.percentile(sp, 10):.1f});"
          f" where there is none: median {np.median(sa):.1f} (90th pct {np.percentile(sa, 90):.1f})")
    return res, fails, order_bad, sp, sa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chromium")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--shot", help="save a screenshot of the editor after Save here")
    a = ap.parse_args()
    global SHOT
    SHOT = a.shot
    res, fails, order_bad, sp, sa = accuracy(a.n, a.seed, a.show)
    assert fails == 0 and order_bad == 0
    # median and 90th percentile of the absolute error (ms). O3's tail settles inside the noise on slow
    # falls (up to 290 ms here), so it is looser.
    limits = {"event_start": (10, 30), "event_plateau": (20, 80), "event_end": (30, 80),
              "entry_peak_t": (5, 30), "exit_peak_t": (5, 40)}
    for k, (med, p90) in limits.items():
        assert res[k][0] <= med and res[k][1] <= p90, (k, res[k])
    assert np.median(sp) > 2 * np.median(sa)
    if not a.no_browser:
        browser(a.chromium)
    print("FIX TEST PASSED")


PORT = 8177


def browser(chromium):
    import shutil
    import time
    sys.path.insert(0, str(HERE))
    import browser_test as B        # noqa: E402
    import release_test as R        # noqa: E402
    tmp = Path(tempfile.mkdtemp(prefix="nanotag_fix_"))
    srv = R.Server("fix", PORT).start()
    try:
        exp, recs, sid, n = B.build(srv, tmp)
        s = srv.session()
        # the synthetic events start 0.3 s after their window and end 0.3 s before its end (synthetic.py):
        # put every landmark in the wrong place, like the NN's bad guess (O1/O2 on the fall, E1/E2 mid-trap)
        srv.py(f"""
from nanotag.db import db
with db() as con:
    con.execute("UPDATE events SET event_start=window_end-0.32, event_plateau=window_end-0.31, event_end=window_end-0.05, "
                "entry_base_t=(window_start+window_end)/2, entry_peak_t=(window_start+window_end)/2+0.01, "
                "exit_peak_t=window_end-0.31, exit_base_t=window_end-0.05 WHERE set_id={sid}")
""")
        def events():
            return json.loads(srv.py(f"""
import json
from nanotag.db import db, rows
with db() as con:
    print(json.dumps(rows(con, "SELECT id, version, window_start, window_end FROM events WHERE set_id={sid} AND deleted=0 ORDER BY id")))
""").strip().splitlines()[-1])
        evs = events()
        d = filter_delay()
        good = 0
        for e in evs:
            st, en = e["window_start"] + 0.3, e["window_end"] - 0.3
            v0 = e["version"]
            r = s.post(f"{srv.base}/api/qc/events/{e['id']}/fix", json={"part": "all", "times": {}})
            assert r.status_code == 200, r.text
            g = r.json()["times"]
            assert set(g) == set(fixer.OPT_F + fixer.ELEC_F), g
            ok_ = (abs(g["event_start"] - st - d) < 0.015 and abs(g["event_end"] - en - d) < 0.03 and
                   abs(g["entry_peak_t"] - st - d) < 0.015 and abs(g["exit_peak_t"] - en - d) < 0.015 and
                   g["event_start"] < g["event_plateau"] < g["event_end"] and
                   g["entry_base_t"] < g["entry_peak_t"] < g["exit_peak_t"] < g["exit_base_t"])
            good += ok_
            # optical only / electrical only, and nothing is saved
            ro = s.post(f"{srv.base}/api/qc/events/{e['id']}/fix", json={"part": "optical"}).json()["times"]
            assert set(ro) == set(fixer.OPT_F)
            re_ = s.post(f"{srv.base}/api/qc/events/{e['id']}/fix",
                         json={"part": "electrical", "times": {f: g[f] for f in fixer.OPT_F}}).json()
            assert set(re_["times"]) == set(fixer.ELEC_F) and "entry spike" in re_["text"], re_
            assert abs(re_["times"]["entry_peak_t"] - g["entry_peak_t"]) < 0.002
        assert good >= 0.95 * len(evs), (good, len(evs))
        after = {x["id"]: x["version"] for x in events()}
        assert all(after[e["id"]] == e["version"] for e in evs), "Fix saved nothing"
        bad = s.post(f"{srv.base}/api/qc/events/{evs[0]['id']}/fix", json={"part": "nonsense"})
        assert bad.status_code == 422 and "Fix could not" in bad.json()["error"], bad.text
        print(f"  server: Fix all put the points of {good} of {len(evs)} broken synthetic events back "
              f"(O1, E2, E3 within 15 ms, O3 within 30 ms); Fix optical / electrical move only their points; nothing saved")

        from playwright.sync_api import sync_playwright
        errors = []
        with sync_playwright() as p:
            b = p.chromium.launch(**({"executable_path": chromium} if chromium else {}))
            pg = b.new_page(viewport={"width": 1500, "height": 950})
            pg.on("pageerror", lambda ex: errors.append(f"pageerror: {ex}"))
            pg.goto(srv.base + "/login")
            pg.fill("input[name=username]", "admin"); pg.fill("input[name=password]", "admin2025!!")
            pg.click("button[type=submit]")
            pg.goto(f"{srv.base}/experiments/{exp}/qc?set={sid}", referer=f"{srv.base}/experiments/{exp}")
            try:
                pg.wait_for_function("document.querySelectorAll('.qc-card').length > 10", timeout=30000)
            except Exception:
                raise AssertionError(f"QC page did not list the events: {pg.url} {errors} "
                                     f"{pg.locator('body').inner_text()[:600]}")
            pg.locator(".qc-card").first.click()
            pg.wait_for_function("window.__nanotagQC.state() && window.__nanotagQC.state().times", timeout=20000)
            pg.wait_for_function("!document.getElementById('qe-fix-all').disabled", timeout=10000)
            st0 = pg.evaluate("window.__nanotagQC.state()")
            t0 = st0["times"]
            ev = next(e for e in evs if e["id"] == st0["id"])
            start, end = ev["window_start"] + 0.3, ev["window_end"] - 0.3
            # F: Fix all moves every point, as if dragged; Save lights up
            pg.keyboard.press("f")
            pg.wait_for_function("/Fix all: moved/.test(document.getElementById('qe-msg').textContent)", timeout=15000)
            st = pg.evaluate("window.__nanotagQC.state()")
            assert st["dirty"] and abs(st["times"]["event_start"] - start - d) < 0.015, (st, start)
            assert abs(st["times"]["entry_peak_t"] - start - d) < 0.015 and abs(st["times"]["exit_peak_t"] - end - d) < 0.015
            assert pg.locator("#qe-save").is_enabled() and "dirty" in pg.locator("#qe-save").get_attribute("class")
            m = pg.locator("#qe-msg").text_content()
            assert "entry spike" in m and "Save keeps them" in m, m
            pg.wait_for_function("!/second half/.test(document.getElementById('qe-flags').textContent)", timeout=5000)
            # Z: Revert puts them back
            pg.keyboard.press("z")
            pg.wait_for_function("/opened it/.test(document.getElementById('qe-msg').textContent)", timeout=10000)
            assert pg.evaluate("window.__nanotagQC.state().times") == t0
            # buttons: Fix optical moves O1-O3 only, then Fix electrical E1-E4 (from the fixed O1 and fall)
            pg.click("#qe-fix-opt")
            pg.wait_for_function("/Fix optical: moved/.test(document.getElementById('qe-msg').textContent)", timeout=15000)
            st = pg.evaluate("window.__nanotagQC.state()")
            assert all(st["times"][f] == t0[f] for f in fixer.ELEC_F), "Fix optical leaves E1-E4"
            assert abs(st["times"]["event_end"] - end - d) < 0.03
            pg.keyboard.press("e")
            pg.wait_for_function("/Fix electrical: moved/.test(document.getElementById('qe-msg').textContent)", timeout=15000)
            st = pg.evaluate("window.__nanotagQC.state()")
            assert abs(st["times"]["exit_peak_t"] - end - d) < 0.015, st
            # O again: the points are already there
            pg.keyboard.press("o")
            pg.wait_for_function("/already there/.test(document.getElementById('qe-msg').textContent)", timeout=15000)
            # Save: the first QC action makes QC_corrected_Tags and reopens there
            pg.click("#qe-save")
            pg.wait_for_url("**set=*", timeout=20000)
            pg.wait_for_function("window.__nanotagQC.state() && window.__nanotagQC.state().times", timeout=20000)
            time.sleep(0.5)
            pg.screenshot(path=str(tmp / "fix.png"))
            if SHOT:
                shutil.copy(tmp / "fix.png", SHOT)
            b.close()
        got = json.loads(srv.py(f"""
import json
from nanotag.db import db, one
with db() as con:
    r = one(con, "SELECT e.*, s.name AS sname FROM events e JOIN annotation_sets s ON s.id = e.set_id "
                 "WHERE e.source_event_id = {st0['id']} AND e.deleted = 0")
print(json.dumps({{"set": r["sname"], "o1": r["event_start"], "e3": r["exit_peak_t"]}}))
""").strip().splitlines()[-1])
        assert got["set"] == "QC_corrected_Tags" and abs(got["o1"] - start - d) < 0.015 and abs(got["e3"] - end - d) < 0.015, got
        assert not errors, errors
        print("  browser: F / Z / Fix optical / E / O / Save in the QC editor; the fixed points are saved in QC_corrected_Tags")
    finally:
        srv.stop()
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


SHOT = None


if __name__ == "__main__":
    main()
