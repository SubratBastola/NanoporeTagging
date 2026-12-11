"""Fix (QC editor 0.1.31; O2 and E2/E3 rules and the Fix job 0.1.33; O1/O3 near the window edges 0.1.34): accuracy of the rule-based landmark
guesses on synthetic events, then the buttons in the QC editor and the Fix job on a whole set.

    python tests/fix_test.py [--n 300] [--seed 1] [--chromium PATH] [--no-browser] [--show]

Part 1 makes events that look like the lab's (from screenshots of real traps): the optical signal rises
in one to three steps over 10-250 ms, the plateau drifts and dips, the fall drops steeply then settles over
up to 150 ms; some traps have a hump in front of them. The electrical signal wanders, may step to another
level during the trap, and has an upward entry spike 5-140 ms after O1 and an exit spike of either sign
5-35 ms before O3 (where the people checking the lab's events put E2 and E3); one in five has no entry spike,
one in five no exit spike. O2 is the highest point of the optical signal between O1 and O3.
Everything goes through the display's 8-pole 100 Hz Bessel filter. The event's window is drawn the way
event CSVs draw them: the trap inside, O1 and O3 10-170 ms from its edges. The test feeds fixer.guess the
window only (no landmarks) and checks every landmark against the truth (shifted by the filter's delay).

Part 2 (with a server) runs Fix on a synthetic set whose landmarks were put in the wrong places: the
fix API for each part, the Fix job (Guess traps without NN and Fix traps) making new sets, and (with a
browser) the QC editor: Fix optical, Fix O2, Fix electrical and Fix all move the points, nothing is saved
until Save, Revert puts them back, keys O, H, E and F do the same.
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
    for name, at in (("entry", o1), ("exit", o3)):
        has = rng.uniform() > 0.2
        spikes[name] = has
        if not has:
            continue
        c = at + rng.uniform(0.005, 0.14) if name == "entry" else at - rng.uniform(0.005, 0.035)
        w = rng.uniform(0.003, 0.01)
        # entry spikes go up (0.1.36: Fix looks for the most prominent upward peak); exit spikes either way
        a_ = (1 if name == "entry" else rng.choice([-1, 1])) * rng.uniform(8, 25) * sd
        elec += a_ * np.exp(-0.5 * ((t - c) / w) ** 2)
        if name == "entry":
            e2 = c
        else:
            e3 = c
    opt_f, elec_f = lowpass(opt), lowpass(elec)
    # O2: the highest point of what the display shows (5 ms running mean) between O1 and O3
    d_ = filter_delay()
    o2 = fixer.plateau(t, opt_f, FS, o1 + d_, o3 + d_) - d_
    # the trap inside its window, O1 and O3 10-170 ms from its edges (where jake's are in 90 % of events)
    a = o1 - rng.uniform(0.01, 0.17)
    b = o3 + rng.uniform(0.01, 0.17)
    b = max(b, a + 0.1)
    truth = {"event_start": o1, "event_plateau": o2, "event_end": o3, "fall_start": fall_start,
             "entry_peak_t": e2, "exit_peak_t": e3}
    return t, opt_f, elec_f, (a, b), truth, spikes, sd


def accuracy(n, seed, show=False):
    rng = np.random.default_rng(seed)
    d = filter_delay()
    err = {k: [] for k in ("event_start", "event_plateau", "event_end", "entry_peak_t", "exit_peak_t")}
    err_given = {k: [] for k in ("event_plateau", "entry_peak_t", "exit_peak_t")}   # from the true O1 and O3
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
        known = {"event_start": truth["event_start"] + d, "event_end": truth["event_end"] + d}
        g2 = fixer.guess(t, opt, elec, FS, a, b, "o2+electrical", known)["times"]
        assert set(g2) == {"event_plateau"} | set(fixer.ELEC_F), g2
        err_given["event_plateau"].append(g2["event_plateau"] - truth["event_plateau"] - d)
        for k, s in (("entry_peak_t", "entry"), ("exit_peak_t", "exit")):
            if spikes[s]:
                err_given[k].append(g2[k] - truth[k] - d)
        lo_, hi_ = fixer.BASE_GAP_S          # 0.1.38: E1 / E4 100-400 ms from their spike
        assert lo_ - 1e-3 <= g["entry_peak_t"] - g["entry_base_t"] <= hi_ + 1e-3, g
        assert lo_ - 1e-3 <= g["exit_base_t"] - g["exit_peak_t"] <= hi_ + 1e-3, g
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
    for k, v in err_given.items():
        v = np.abs(np.array(v)) * 1000
        res["given " + k] = (np.median(v), np.percentile(v, 90), np.mean(v <= 20), np.mean(v <= 50))
        print(f"  {lab[k]:18s} from the true O1, O3: median {np.median(v):5.1f} ms   90th pct {np.percentile(v, 90):5.1f} ms")
    sp, sa = np.array(snr_present), np.array(snr_absent)
    print(f"  spike/noise where there is a spike: median {np.median(sp):.1f} (10th pct {np.percentile(sp, 10):.1f});"
          f" where there is none: median {np.median(sa):.1f} (90th pct {np.percentile(sa, 90):.1f})")
    return res, fails, order_bad, sp, sa


def edge_check():
    """A 1.6 s trap whose plateau drops most of the way back halfway (like 2026_10_14_0046 AC event 22):
    O3 must be at the real fall near the window's end, within EDGE_S of it, not at the dip."""
    rng = np.random.default_rng(7)
    t = np.arange(int(4.0 * FS)) / FS
    o1, dip, o3 = 1.2, 1.9, 2.8
    opt = np.where((t >= o1) & (t < o3), 1.0, 0.0)
    opt[(t >= dip) & (t < dip + 0.5)] = 0.25          # the plateau sags to a quarter of the step
    elec = rng.normal(0, 1, len(t))
    opt = lowpass(opt + rng.normal(0, 0.03, len(t)))
    d = filter_delay()
    g = fixer.guess(t, opt, lowpass(elec), FS, o1 - 0.1, o3 + 0.05, "all", {})["times"]
    assert abs(g["event_start"] - o1 - d) < 0.03 and abs(g["event_end"] - o3 - d) < 0.05, g
    assert abs(g["event_end"] - (o3 + 0.05)) <= fixer.EDGE_S and abs(g["event_start"] - (o1 - 0.1)) <= fixer.EDGE_S
    print(f"  window edges: a trap with a deep dip halfway keeps O3 at its real end ({g['event_end'] - o3 - d:+.3f} s)")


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
    edge_check()
    res, fails, order_bad, sp, sa = accuracy(a.n, a.seed, a.show)
    assert fails == 0 and order_bad == 0
    # median and 90th percentile of the absolute error (ms). O3's tail settles inside the noise on slow
    # falls (up to 290 ms here), so it is looser; E3 is looked for in the 40 ms before O3, so where O3 is
    # off by more than that E3 is too (from the true O1 and O3 it is within a few ms).
    # 0.1.36: O1 / O3 are the foot of the rise and the bottom of the steep part of the fall, where jake puts
    # them (tuned on his events). The synthetic truth is where the rise starts and where a slow fall has fully
    # settled, so O1 is a few ms late and O3 often early here; E3 follows O3. These limits catch breakage; the
    # accuracy that counts is measured on jake's events (README, Step 3a).
    limits = {"event_start": (20, 40), "event_plateau": (20, 80), "event_end": (80, 220),
              "entry_peak_t": (5, 30), "exit_peak_t": (90, 220),
              "given event_plateau": (1, 5), "given entry_peak_t": (3, 10), "given exit_peak_t": (3, 10)}
    for k, (med, p90) in limits.items():
        assert res[k][0] <= med and res[k][1] <= p90, (k, res[k])
    assert np.median(sp) > 2 * np.median(sa)
    if not a.no_browser:
        browser(a.chromium)
    print("FIX TEST PASSED")


PORT = 8177
PAD = 0.1          # the server part's events start PAD after their window's start and end PAD before its end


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
        # the synthetic events start 0.3 s after their window and end 0.3 s before its end (synthetic.py); real
        # windows are drawn closer (O1 and O3 a median of about 60 ms inside), so bring them to 0.1 s (PAD).
        # Then put every landmark in the wrong place, like the NN's bad guess (O1/O2 on the fall, E1/E2
        # mid-trap)
        srv.py(f"""
from nanotag.db import db
with db() as con:
    con.execute("UPDATE events SET window_start=window_start+0.2, window_end=window_end-0.2 WHERE set_id={sid}")
    con.execute("UPDATE events SET event_start=window_end-0.12, event_plateau=window_end-0.11, event_end=window_end-0.02, "
                "entry_base_t=(window_start+window_end)/2, entry_peak_t=(window_start+window_end)/2+0.01, "
                "exit_peak_t=window_end-0.11, exit_base_t=window_end-0.02 WHERE set_id={sid}")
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
            st, en = e["window_start"] + PAD, e["window_end"] - PAD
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
            # O2 only, from the event's O1 and O3 (the broken ones here): only O2 moves, and it lies between them
            r2 = s.post(f"{srv.base}/api/qc/events/{e['id']}/fix",
                        json={"part": "o2", "times": {f: g[f] for f in fixer.OPT_F}}).json()["times"]
            assert set(r2) == {"event_plateau"} and g["event_start"] <= r2["event_plateau"] <= g["event_end"], r2
        assert good >= 0.95 * len(evs), (good, len(evs))
        after = {x["id"]: x["version"] for x in events()}
        assert all(after[e["id"]] == e["version"] for e in evs), "Fix saved nothing"
        bad = s.post(f"{srv.base}/api/qc/events/{evs[0]['id']}/fix", json={"part": "nonsense"})
        assert bad.status_code == 422 and "Fix could not" in bad.json()["error"], bad.text
        print(f"  server: Fix all put the points of {good} of {len(evs)} broken synthetic events back "
              f"(O1, E2, E3 within 15 ms, O3 within 30 ms); Fix optical / O2 / electrical move only their points; nothing saved")
        job_check(srv, s, exp, sid, evs, d)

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
            start, end = ev["window_start"] + PAD, ev["window_end"] - PAD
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
            # H: Fix O2 (Fix optical put O2 at the highest point already)
            pg.keyboard.press("h")
            pg.wait_for_function("/Fix O2: /.test(document.getElementById('qe-msg').textContent)", timeout=15000)
            assert pg.locator("#qe-fix-o2").is_visible()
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
        print("  browser: F / Z / Fix optical / E / H / O / Save in the QC editor; the fixed points are saved in QC_corrected_Tags")
    finally:
        srv.stop()
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


SHOT = None


def job_check(srv, s, exp, sid, evs, d):
    """The Fix job on the whole (broken) set: Guess traps without NN and Fix traps (O2), each a new set."""
    import release_test as R        # noqa: E402
    before = {e["id"]: e["version"] for e in evs}
    R.ok(s.post(f"{srv.base}/experiments/{exp}/fix", data={"mode": "guess", "source_set_id": sid}), "guess")
    R.ok(s.post(f"{srv.base}/experiments/{exp}/fix", data={"mode": "fix", "part": "o2", "source_set_id": sid}), "fix o2")
    R.ok(s.post(f"{srv.base}/experiments/{exp}/fix", data={"mode": "fix", "part": "nonsense", "source_set_id": sid}), "bad")
    jobs_ = srv.wait_jobs(s, exp)["jobs"]
    fx = [j for j in jobs_ if j["kind"] == "fix"]
    assert len(fx) == 2 and all(j["status"] == "done" for j in fx), fx
    got = json.loads(srv.py(f"""
import json
from nanotag.db import db, rows, jload
with db() as con:
    sets = rows(con, "SELECT id, name, kind, formula, source_json FROM annotation_sets WHERE source_json LIKE '%FIX%' ORDER BY id")
    out = []
    for x in sets:
        ev = rows(con, "SELECT * FROM events WHERE set_id=? AND deleted=0 ORDER BY recording_id, event_no", (x["id"],))
        out.append({{"id": x["id"], "name": x["name"], "kind": x["kind"], "formula": x["formula"],
                    "src": jload(x["source_json"]), "events": ev}})
    orig = rows(con, "SELECT * FROM events WHERE set_id={sid} AND deleted=0 ORDER BY recording_id, event_no")
print(json.dumps({{"sets": out, "orig": orig}}))
""").strip().splitlines()[-1])
    assert len(got["sets"]) == 2, [x["name"] for x in got["sets"]]
    guess, fixo2 = sorted(got["sets"], key=lambda x: x["src"]["mode"] != "guess")   # the two jobs can finish in either order
    orig = got["orig"]
    assert all(e["version"] == before[e["id"]] for e in orig), "the source set is not changed"
    for x, mode, part in ((guess, "guess", "all"), (fixo2, "fix", "o2")):
        assert x["kind"] == "nn" and x["src"]["algorithm"] == "FIX" and x["src"]["mode"] == mode and x["src"]["part"] == part
        assert x["src"]["source_set_id"] == sid and x["src"]["fix_params"]["E3_BEFORE_S"] == fixer.E3_BEFORE_S
        assert len(x["events"]) == len(orig)
    assert guess["name"].startswith("Fix · guess from windows · on Tags · ") and fixo2["name"].startswith("Fix · fixed O2 · on Tags")
    # guess: from the windows alone, the points are back where they belong
    good = 0
    for e in guess["events"]:
        st, en = e["window_start"] + PAD, e["window_end"] - PAD
        good += (abs(e["event_start"] - st - d) < 0.015 and abs(e["entry_peak_t"] - st - d) < 0.015
                 and abs(e["exit_peak_t"] - en - d) < 0.015 and e["optical_rise"] is not None
                 and e["entry_peak"] is not None and (e["notes"] or "").startswith("Fix"))
    assert good >= 0.95 * len(guess["events"]), (good, len(guess["events"]))
    # Fix O2: only O2 (and the values under it) changed
    same = [f for f in ("window_start", "window_end", "event_start", "event_end") + fixer.ELEC_F +
            ("optical_base", "optical_end", "entry_base", "entry_peak", "exit_peak", "exit_base")]
    for e, o in zip(fixo2["events"], orig):
        assert all(e[f] == o[f] for f in same), [f for f in same if e[f] != o[f]]
        assert o["event_start"] <= e["event_plateau"] <= o["event_end"] and e["optical_rise"] is not None
    # the pages: ids are shown, the new sets say what made them, the Fix buttons are there
    pg = R.ok(s.get(f"{srv.base}/sets"), "sets page").text
    assert f"id {sid}</span>" in pg and f"?fix_set={sid}#fix" in pg and "Fix · fixed O2" in pg, "sets page"
    pg = R.ok(s.get(f"{srv.base}/experiments/{exp}?fix_set={sid}"), "experiment page").text
    assert 'id="fix"' in pg and "Guess traps without NN" in pg and f"id {fixo2['id']}</span>" in pg and \
        "Fix (fixer.py) moved O2 only" in pg, "experiment page"
    pg = R.ok(s.get(f"{srv.base}/experiments/{exp}/qc?set={fixo2['id']}"), "QC page").text
    assert f"set id {fixo2['id']}" in pg and "fix_set=" in pg, "QC page"
    print(f"  job: Guess traps without NN put {good} of {len(orig)} events right from the windows; Fix traps (O2) moved only O2; "
          f"the source set is unchanged; ids and Fix buttons on the sets, experiment and QC pages")
    # 0.1.40: no set picked (an experiment whose sets have no events) is a message, not Bad Request
    r = s.post(f"{srv.base}/experiments/{exp}/fix", data={"mode": "guess"}, allow_redirects=False)
    assert r.status_code in (302, 303), r.status_code
    # Guess windows: the traps of every recording found from the signal alone, with their points
    R.ok(s.post(f"{srv.base}/experiments/{exp}/fix", data={"mode": "windows", "points": "1"}), "guess windows")
    jobs_ = srv.wait_jobs(s, exp)["jobs"]
    wj = [j for j in jobs_ if j["kind"] == "fix" and json.loads(j.get("params_json") or "{}").get("mode") == "windows"] \
        if jobs_ and "params_json" in jobs_[0] else [j for j in jobs_ if j["kind"] == "fix"]
    assert all(j["status"] == "done" for j in wj), wj
    got = json.loads(srv.py(f"""
import json
from nanotag.db import db, rows, jload
with db() as con:
    x = rows(con, "SELECT id, name, source_json FROM annotation_sets WHERE source_json LIKE '%windows%' ORDER BY id DESC")[0]
    ev = rows(con, "SELECT * FROM events WHERE set_id=? AND deleted=0", (x["id"],))
print(json.dumps({{"name": x["name"], "src": jload(x["source_json"]), "events": ev}}))
""").strip().splitlines()[-1])
    assert got["src"]["mode"] == "windows" and got["name"].startswith("Fix · guessed windows and points"), got["name"]
    truth = [(e["recording_id"], e["window_start"] + PAD, e["window_end"] - PAD) for e in orig]
    found = matched = pts = 0
    used = set()
    for rid, a, b in truth:
        best = None
        for g in got["events"]:
            if g["recording_id"] != rid:
                continue
            ga, gb = g["window_start"] + fixer.WIN_PAD_S, g["window_end"] - fixer.WIN_PAD_S
            ov = min(b, gb) - max(a, ga); un = max(b, gb) - min(a, ga)
            if un > 0 and ov / un >= 0.5:
                best = g
        if best:
            found += 1; used.add(best["id"])
            pts += abs(best["event_start"] - a - d) < 0.015 and abs(best["exit_peak_t"] - b - d) < 0.015
    extra = len(got["events"]) - len(used)
    assert found >= 0.95 * len(truth) and extra <= 0.1 * len(truth) and pts >= 0.9 * found, (found, len(truth), extra, pts)
    print(f"  Guess windows: found {found} of {len(truth)} synthetic traps from the signal alone ({extra} other windows), "
          f"points right on {pts}; no set picked gives a message, not Bad Request")


if __name__ == "__main__":
    main()
