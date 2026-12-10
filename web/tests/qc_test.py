"""Quality control (0.1.22): flags and order, suppress / mark / review, the quick editor, the Tagger's
suppressed events, clustering without suppressed events, and Send to QC from a cluster report.
0.1.24: "modified by" (QC-editor saves, and older edits), original positions, time between points.

    python tests/qc_test.py [--chromium PATH]

Builds its own server and data (like report_test.py): synthetic recordings, the NN on its windows, a
clustering run. Then breaks a few events on purpose (entry spike moved to the end of the window) and checks
that QC finds them first, that fixing them in the editor clears the flags, and the rest.
"""
import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import browser_test as B        # noqa: E402
import release_test as R        # noqa: E402
from release_test import ok     # noqa: E402

PORT = 8174

CTX = """
from nanotag import tagger as T, annotations as A
from nanotag.db import db, one
def ctx_for(rec_id, set_id):
    with db() as con:
        rec = one(con, "SELECT * FROM recordings WHERE id=?", (rec_id,))
    s = A.get_set(set_id)
    from nanotag import store
    attrs = store.group_attrs(rec["zarr_path"])
    return {"rec_id": rec["id"], "set_id": set_id, "exp_id": rec["experiment_id"], "editable": True,
            "roles": {"opt": rec["role_opt"], "optref": rec["role_optref"], "elec": rec["role_elec"]},
            "channels": [], "file_name": rec["file_name"], "formula": s["formula"], "set_name": s["name"],
            "group": rec["zarr_path"], "fs": float(rec["display_fs"]), "n": int(rec["display_n"]),
            "duration": float(rec["duration"]), "levels": attrs.get("levels", []),
            "factor": attrs.get("pyramid_factor", 10)}
"""



def setup(srv, tmp):
    exp, recs, sid, n_total = B.build(srv, tmp)
    s = srv.session()
    page = s.get(f"{srv.base}/experiments/{exp}").text
    m = re.search(r'name="model_id"[^>]*>\s*<option value="(\d+)"', page)
    ok(s.post(f"{srv.base}/experiments/{exp}/nn", data={"source_set_id": sid, "model_id": m.group(1) if m else "1",
                                                       "out_name": "NN run"}), "nn")
    srv.wait_jobs(s, exp, timeout=900)
    nn = next(x["id"] for x in s.get(f"{srv.base}/api/experiments/{exp}").json()["sets"] if x["name"] == "NN run")
    # QC works on the set's QC corrections (0.1.28): these checks run on QC_corrected_NN run, where QC
    # changes events in place (corrections_test.py covers how the corrected set is made)
    nn = int(srv.py(f"from nanotag import corrections as CO; print(CO.make_corrected({nn}, 'admin')[0]['id'])"))
    return s, exp, nn


def cluster(srv, s, exp, nn, name):
    ok(s.post(f"{srv.base}/experiments/{exp}/cluster",
              data={"name": name, "set_ids": [nn], "alpha": "0.9", "max_k": "4", "n_boot": "6", "impute": "1",
                    "features": ["duration", "OSC", "entry_spike", "exit_spike"]}), "cluster")
    srv.wait_jobs(s, exp, timeout=900)
    run = s.get(f"{srv.base}/api/experiments/{exp}").json()["cluster_runs"][0]
    assert run["status"] == "done", run
    return run


def check_server(srv, s, exp, nn):
    base = srv.base
    api = f"{base}/api/qc"
    # ---- the page and the album
    r = ok(s.get(f"{base}/experiments/{exp}/qc", headers={"Referer": base + "/experiments"}), "qc page")
    boot = json.loads(re.search(r"window\.NANOTAG_QC = (\{.*?\});</script>", r.text).group(1).replace("<\\/", "</"))
    assert boot["set"]["id"] == nn, ("the QC page opens on the newest NN set", boot["set"])
    assert 'href="/experiments/%d/qc' % exp in s.get(f"{base}/experiments/{exp}").text
    evs = ok(s.get(f"{api}/sets/{nn}/events"), "events").json()["events"]
    n = len(evs)
    assert n > 10 and all(set(e) >= {"id", "flags", "red", "warn", "suppressed", "marked", "reviewed"} for e in evs)
    # ---- break three events: their entry spike at the end of the window -> red flags, listed first
    bad = [e["id"] for e in evs[3:6]]
    for eid in bad:
        d = ok(s.get(f"{api}/events/{eid}"), "event").json()
        t = d["event"]["times"]
        ws, we = t["window_start"], t["window_end"]
        r = ok(s.post(f"{api}/events/{eid}/save", json={"times": {"entry_base_t": we - 0.12 * (we - ws),
                                                                   "entry_peak_t": we - 0.1 * (we - ws)},
                                                        "version": d["event"]["version"]}), "save")
        assert r.json()["changed"] and any("entry spike in the second half" in f["text"] for f in r.json()["event"]["flags"])
    evs = ok(s.get(f"{api}/sets/{nn}/events"), "events").json()["events"]
    assert sorted(e["id"] for e in evs[:3]) == sorted(bad) and all(e["red"] for e in evs[:3]), [e["red"] for e in evs[:5]]
    # an exit spike at the start of the window is a red flag too
    from nanotag import qc as QC        # the rules themselves, on plain dicts
    e0 = {"window_start": 0.0, "window_end": 1.0, "event_start": 0.2, "event_plateau": 0.3, "event_end": 0.8,
          "entry_base_t": 0.21, "entry_peak_t": 0.22, "exit_peak_t": 0.1, "exit_base_t": 0.79}
    fl = [t for _, t in QC.flags(e0)]
    assert "exit spike in the first half of the window" in fl and any("E3 before E2" in t for t in fl), fl
    assert QC.flags(dict(e0, exit_peak_t=0.78)) == [], QC.flags(dict(e0, exit_peak_t=0.78))
    assert QC.flags(dict(e0, event_end=1.2, exit_peak_t=0.78)) == [], "a landmark outside the window is not a flag"
    # a stale version is refused (someone else changed it)
    assert s.post(f"{api}/events/{bad[0]}/save", json={"times": {"entry_base_t": 1.0}, "version": 1}).status_code == 409
    # preview changes nothing
    d = ok(s.get(f"{api}/events/{bad[0]}"), "event").json()["event"]
    t = d["times"]
    pv = ok(s.post(f"{api}/events/{bad[0]}/preview", json={"times": {"entry_base_t": t["event_start"],
                                                                     "entry_peak_t": t["event_start"] + 0.01}}),
            "preview").json()
    assert not any(f["level"] == "red" for f in pv["flags"]), pv["flags"]
    assert ok(s.get(f"{api}/events/{bad[0]}"), "event").json()["event"]["version"] == d["version"]
    # thumbnails
    th = ok(s.get(f"{api}/sets/{nn}/thumbs", params={"ids": ",".join(str(x) for x in bad)}), "thumbs").json()
    assert set(th) == {str(x) for x in bad} and all(v["trace"]["channels"] for v in th.values())
    # ---- suppress, mark, review; editing un-suppresses; revert
    eid = bad[0]
    ok(s.post(f"{api}/events/{eid}/state", json={"suppressed": True, "reason": "QC test"}), "suppress")
    ok(s.post(f"{api}/events/{eid}/state", json={"marked": True, "note": "fix E1"}), "mark")
    ok(s.post(f"{api}/events/{eid}/state", json={"reviewed": True}), "review")
    ev = ok(s.get(f"{api}/events/{eid}"), "event").json()["event"]
    assert ev["suppressed"] == 1 and ev["suppress_reason"] == "QC test" and ev["marked"] == 1 and ev["mark_note"] == "fix E1" \
        and ev["reviewed"], ev
    snap = ev
    r = ok(s.post(f"{api}/events/{eid}/save", json={"times": {"entry_base_t": ev["times"]["event_start"]},
                                                    "version": ev["version"]}), "save").json()["event"]
    assert r["suppressed"] == 0 and r["marked"] == 1, ("editing un-suppresses, the mark stays", r)
    rv = ok(s.post(f"{api}/events/{eid}/revert", json={"fields": dict(snap["times"], **snap["values"]), "version": r["version"],
                                                       "state": {"suppressed": 1, "suppress_reason": "QC test"}}),
            "revert").json()["event"]
    assert rv["times"] == snap["times"] and rv["values"] == snap["values"] and rv["suppressed"] == 1, (rv, snap)
    hist = json.loads(srv.py(f"import json; from nanotag import annotations as A; print(json.dumps([[h['action'], "
                             f"h['after_json']] for h in A.history({nn}) if h['event_id'] == {eid}]))"))
    acts = [h[0] for h in hist]
    for a in ("suppress", "mark", "qc"):
        assert a in acts, acts
    assert "update" not in acts, ("QC-editor saves are recorded as 'qc' (0.1.24)", acts)
    assert any(h[0] == "qc" and '"suppressed": 0' in (h[1] or "") for h in hist), "the edit that un-suppressed is in the history"
    # ---- the Tagger: a suppressed column and hatched bands, editing in the Tagger un-suppresses
    out = json.loads(srv.py(CTX + f"""
import json
e = A.get_event({eid})
ctx = ctx_for(e['recording_id'], {nn})
evs = T.fetch_events(ctx)
rows = T.table_rows(ctx, evs)
cols = [c['id'] for c in T.table_columns(rows)]
segs = T.segments(ctx, False)
fig, _ = T.build_figure(ctx, segs, evs, T.default_view(segs), {{}}, None, [0, 2, 3], 'zoom', None, False, None, False, 2000)
hatched = [t for t in fig.data if t.name == 'suppressed']
print(json.dumps({{'cols': cols, 'row': next(r['suppressed'] for r in rows if r['id'] == {eid}),
                  'hatched': len(hatched), 'pattern': hatched[0].marker.pattern.shape if hatched else None}}))"""))
    assert "suppressed" in out["cols"] and out["row"] == "suppressed (QC test)" and out["hatched"] == 3 \
        and out["pattern"] == "/", out
    assert "suppressed" not in json.loads(srv.py(CTX + f"""
import json
ctx = ctx_for(A.get_event({evs[-1]['id']})['recording_id'], {nn})
e = [x for x in T.fetch_events(ctx) if not x.get('suppressed')]
print(json.dumps([c['id'] for c in T.table_columns(T.table_rows(ctx, e))]))""")), "no suppressed column while none is suppressed"
    # ---- clustering leaves the suppressed event out, and says so
    run = cluster(srv, s, exp, nn, "qc test")
    assert run["n_events"] == n - 1, (run["n_events"], n)
    logs = srv.py("from nanotag.db import connect; c = connect(); "
                  "print(' '.join((r[0] or '') for r in c.execute(\"SELECT log FROM jobs WHERE kind='cluster'\")))")
    assert "1 suppressed event(s) left out" in logs, "the clustering log says how many were left out"
    # ---- Send to QC: the run's events with their cluster and distance from its median
    rid, fk = run["id"], run["final_k"]
    rep = ok(s.get(f"{base}/cluster/{rid}/report"), "report").text
    rb = json.loads(re.search(r"window\.NANOTAG_REPORT = (\{.*?\});</script>", rep).group(1).replace("<\\/", "</"))
    assert rb["urls"]["qc"] == f"/experiments/{exp}/qc" and rb["qc_set"] == nn, (rb["urls"].get("qc"), rb.get("qc_set"))
    d = ok(s.get(f"{api}/sets/{nn}/events", params={"run": rid, "k": fk}), "events with run").json()
    assert d["run"]["k"] == fk and len(d["run"]["colors"]) == fk
    clustered = [e for e in d["events"] if e["cluster"] is not None]
    assert len(clustered) == n - 1 and all(e["dist"] is not None for e in clustered)
    unflagged = [e for e in d["events"] if not e["red"] and not e["warn"] and e["dist"] is not None]
    assert all(unflagged[i]["dist"] >= unflagged[i + 1]["dist"] for i in range(len(unflagged) - 1)), "farthest first"
    exp_doc = ok(s.get(f"{base}/cluster/{rid}/report/export.html"), "export").text
    eb = json.loads(re.search(r"window\.NANOTAG_REPORT = (\{.*?\});</script>", exp_doc).group(1).replace("<\\/", "</"))
    assert eb["urls"] == {} and "qc_set" not in eb, "no Send to QC in the customer copy"
    # ---- locked set: read-only
    srv.py("from nanotag import auth; auth.add_user('qcuser', 'Qc-user-pass-2026!', enforce_policy=False)")
    srv.py(f"from nanotag import annotations as A; A.set_locked({nn}, True)")
    u = srv.session("qcuser", "Qc-user-pass-2026!")
    assert u.post(f"{api}/events/{bad[1]}/state", json={"suppressed": True}).status_code == 403
    assert u.post(f"{api}/events/{bad[1]}/save", json={"times": {}, "version": 1}).status_code == 403
    assert ok(u.get(f"{api}/sets/{nn}/events"), "read-only list").json()["can_edit"] is False
    srv.py(f"from nanotag import annotations as A; A.set_locked({nn}, False)")
    # ---- the Reports page: suspicious events per run, linking to QC on them
    page = ok(s.get(f"{base}/reports"), "reports").text
    m = re.search(r'<a href="([^"]*/qc\?[^"]*)"[^>]*>(\d+)</a> <span class="small"[^>]*>\((\d+) red\)', page)
    assert m, "Suspicious column"
    url = m.group(1).replace("&amp;", "&")
    assert f"run={rid}" in url and "show=flagged" in url and int(m.group(3)) == 2, (url, m.group(2), m.group(3))
    qb = json.loads(re.search(r"window\.NANOTAG_QC = (\{.*?\});</script>",
                              ok(s.get(base + url, headers={"Referer": base + "/reports"}), "qc from reports").text)
                    .group(1).replace("<\\/", "</"))
    assert qb["show"] == "flagged" and qb["run"]["id"] == rid, qb
    # ---- delete
    ok(s.post(f"{api}/events/{bad[2]}/delete", json={}), "delete")
    assert s.get(f"{api}/events/{bad[2]}").status_code == 404
    print(f"  QC: {n} events, the 3 broken ones first with red flags; exit-spike and order rules (outside the window is not a flag); "
          "stale saves refused; preview saves nothing; suppress / mark / review; editing un-suppresses; revert; "
          "Tagger column and hatched bands; clustering leaves suppressed events out; Send to QC orders by "
          "distance from the cluster median; not in the customer HTML; Reports page counts suspicious events per run; delete")
    return run, bad


def check_modified(srv, s, nn):
    """0.1.24: events saved in the QC editor are "modified"; Tagger edits are not; edits from before 0.1.24 are."""
    base, api = srv.base, f"{srv.base}/api/qc"
    since = float(srv.py("from nanotag import qc as QC; print(QC.qc_since())"))
    assert 0 < since <= time.time(), since
    evs = ok(s.get(f"{api}/sets/{nn}/events"), "events").json()["events"]
    fresh = [e for e in evs if not e["modified"] and not e["red"] and not e["warn"]]
    assert len(fresh) >= 4 and all(e["modified_by"] is None for e in fresh)
    a, b, c = fresh[0]["id"], fresh[1]["id"], fresh[2]["id"]
    # admin moves O2 by +5 ms in QC
    d = ok(s.get(f"{api}/events/{a}"), "event").json()["event"]
    assert d["qc"] is None, d["qc"]
    o2 = d["times"]["event_plateau"]
    r = ok(s.post(f"{api}/events/{a}/save", json={"times": {"event_plateau": o2 + 0.005}, "version": d["version"]}), "save").json()
    q = r["event"]["qc"]
    assert q["modified"] and q["by"] == "admin" and [x["user"] for x in q["editors"]] == ["admin"], q
    assert [x["field"] for x in q["changes"]] == ["event_plateau"] and abs(q["changes"][0]["d_ms"] - 5.0) < 0.01 \
        and abs(q["original"]["event_plateau"] - o2) < 1e-9 and q["changes"][0]["by"] == "admin", q
    # a second person (the contractor) moves E3: "modified by" names the last one, both are listed
    srv.py("from nanotag import auth; auth.add_user('contractor', 'Contractor-pass-2026!', enforce_policy=False)")
    u = srv.session("contractor", "Contractor-pass-2026!")
    d = ok(u.get(f"{api}/events/{a}"), "event").json()["event"]
    r = ok(u.post(f"{api}/events/{a}/save", json={"times": {"exit_peak_t": d["times"]["exit_peak_t"] - 0.002},
                                                   "version": d["version"]}), "save").json()["event"]["qc"]
    assert r["by"] == "contractor" and [x["user"] for x in r["editors"]] == ["admin", "contractor"], r
    assert {x["field"]: x["by"] for x in r["changes"]} == {"event_plateau": "admin", "exit_peak_t": "contractor"}, r
    # an edit in the Tagger (action 'update') is not a QC change
    srv.py(f"""from nanotag import annotations as A
e = A.get_event({b}); A.update_event({b}, {{'event_end': e['event_end'] + 0.01}}, e['version'], 'oguz')""")
    lst = {e["id"]: e for e in ok(s.get(f"{api}/sets/{nn}/events"), "events").json()["events"]}
    assert lst[a]["modified"] and lst[a]["modified_by"] == "contractor" and len(lst[a]["editors"]) == 2
    assert not lst[b]["modified"], "a Tagger edit made after 0.1.24 is not 'modified in QC'"
    # ...but edits made before 0.1.24 (QC and Tagger were not told apart then) count
    srv.py(f"from nanotag.db import db\nwith db() as con: con.execute(\"UPDATE site_meta SET value=? WHERE key='qc_tracking_since'\", (repr({time.time() + 3600}),))")
    lst = {e["id"]: e for e in ok(s.get(f"{api}/sets/{nn}/events"), "events").json()["events"]}
    assert lst[b]["modified"] and lst[b]["modified_by"] == "oguz", lst[b]
    srv.py(f"from nanotag.db import db\nwith db() as con: con.execute(\"UPDATE site_meta SET value=? WHERE key='qc_tracking_since'\", (repr({since}),))")
    # putting every point back: no longer modified (the history keeps the edits)
    d = ok(s.get(f"{api}/events/{c}"), "event").json()["event"]
    t0 = d["times"]["event_start"]
    d = ok(s.post(f"{api}/events/{c}/save", json={"times": {"event_start": t0 + 0.003}, "version": d["version"]}), "save").json()["event"]
    assert d["qc"]["modified"]
    d = ok(s.post(f"{api}/events/{c}/save", json={"times": {"event_start": t0}, "version": d["version"]}), "save").json()["event"]
    assert d["qc"] is not None and not d["qc"]["modified"] and d["qc"]["changes"] == [], d["qc"]
    # album pictures carry the original positions of modified events
    th = ok(s.get(f"{api}/sets/{nn}/thumbs", params={"ids": f"{a},{c}"}), "thumbs").json()
    assert set(th[str(a)]["orig"]) == {"event_plateau", "exit_peak_t"} and th[str(c)]["orig"] is None, th[str(a)]["orig"]
    print("  QC modified: QC saves are 'modified by' the last person (all of them listed), with the original positions "
          "and the change per point; Tagger edits after 0.1.24 don't count, older edits do; putting points back clears it")
    return a


def check_browser(srv, exp, nn, run, bad, chromium, mod_id=None):
    from playwright.sync_api import sync_playwright
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(**({"executable_path": chromium} if chromium else {}))
        bctx = b.new_context(viewport={"width": 1500, "height": 950})
        pg = bctx.new_page()
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.goto(srv.base + "/login")
        pg.fill("input[name=username]", "admin"); pg.fill("input[name=password]", "admin2025!!")
        pg.click("button[type=submit]")
        pg.goto(f"{srv.base}/experiments/{exp}", referer=srv.base + "/experiments")
        pg.click(".sidetools >> text=🔍 Quality control")
        pg.wait_for_selector(".qc-card canvas", timeout=30000)
        pg.wait_for_function("document.querySelectorAll('.qc-card').length > 10", timeout=30000)
        first = pg.locator(".qc-card").first
        assert "red" in (first.get_attribute("class") or ""), "flagged events first"
        # the thumbnails on screen are drawn without scrolling
        pg.wait_for_function("""(() => { const c = document.querySelector('.qc-card canvas'),
            d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
            let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] < 150) n++; return n > 200; })()""", timeout=20000)
        # picture size: - / + buttons and keys, remembered
        w0 = pg.evaluate("document.querySelector('.qc-card canvas').getBoundingClientRect().width")
        pg.click("#qc-larger"); pg.click("#qc-larger")
        w1 = pg.evaluate("document.querySelector('.qc-card canvas').getBoundingClientRect().width")
        pg.keyboard.press("-")
        w2 = pg.evaluate("document.querySelector('.qc-card canvas').getBoundingClientRect().width")
        assert w1 > w0 * 1.6 and w0 < w2 < w1, (w0, w1, w2)
        stored = pg.evaluate("localStorage.getItem('nanotag-qc-size')")
        assert stored == "2", stored
        pg.click("#qc-smaller")
        # the album's filter
        pg.select_option("#qc-show", "red")
        pg.wait_for_function("document.querySelectorAll('.qc-card').length === 2", timeout=10000)
        pg.select_option("#qc-show", "all")
        pg.wait_for_function("document.querySelectorAll('.qc-card').length > 10", timeout=10000)
        # open the editor with the mouse, drag E1 and E2 back to the start of the event
        pg.locator(".qc-card").first.click()
        pg.wait_for_function("window.__nanotagQC.state() && window.__nanotagQC.state().times", timeout=20000)
        time.sleep(0.4)
        st = pg.evaluate("window.__nanotagQC.state()")
        t = st["times"]
        yk = pg.evaluate("window.__nanotagQC.yOfChannel(2)")
        for f, target in (("entry_base_t", t["event_start"] + 0.002), ("entry_peak_t", t["event_start"] + 0.01)):
            x0 = pg.evaluate(f"window.__nanotagQC.xOf({t[f]})")
            x1 = pg.evaluate(f"window.__nanotagQC.xOf({target})")
            pg.mouse.move(x0, yk); pg.mouse.down(); pg.mouse.move((x0 + x1) / 2, yk, steps=4)
            pg.mouse.move(x1, yk, steps=4); pg.mouse.up()
        pg.wait_for_function("document.getElementById('qe-save').classList.contains('dirty')", timeout=5000)
        assert not pg.locator("#qe-save").is_disabled()
        pg.wait_for_function("!/second half/.test(document.getElementById('qe-flags').textContent)", timeout=5000)
        moved = pg.evaluate("window.__nanotagQC.state()")
        assert moved["times"]["entry_peak_t"] < (t["window_start"] + t["window_end"]) / 2, moved["times"]
        # the events around this one are fetched ahead: Next needs no request for its event
        pg.wait_for_function("document.querySelectorAll('.qc-card').length > 0", timeout=5000)
        time.sleep(2.0)
        reqs = []
        pg.on("request", lambda rq: reqs.append(rq.url) if "/api/qc/events/" in rq.url and rq.method == "GET" else None)
        # Next saves and counts the event as reviewed
        pg.click("#qe-next")
        pg.wait_for_function(f"window.__nanotagQC.state() && window.__nanotagQC.state().i === 1", timeout=15000)
        pg.wait_for_function(f"document.querySelector('.qc-card[data-id=\"{st['id']}\"] .qc-b.rev')", timeout=10000)
        assert "red" not in (pg.locator(f".qc-card[data-id='{st['id']}']").get_attribute("class") or "")
        assert not reqs, f"Next fetched its event again: {reqs}"
        assert pg.locator("#qe-save").is_disabled(), "Save is greyed out while there is nothing to save"
        # arrow keys: → next, ← previous
        pg.keyboard.press("ArrowRight")
        pg.wait_for_function("window.__nanotagQC.state() && window.__nanotagQC.state().i === 2", timeout=10000)
        pg.keyboard.press("ArrowLeft")
        pg.wait_for_function("window.__nanotagQC.state() && window.__nanotagQC.state().i === 1", timeout=10000)
        assert not reqs, f"arrows fetched events again: {reqs}"
        # keyboard: pick O1 (1), move it (Shift+,), save (Enter), then revert (Z)
        st2 = pg.evaluate("window.__nanotagQC.state()")
        pg.keyboard.press("1"); pg.keyboard.press("Shift+Comma")
        assert pg.evaluate("window.__nanotagQC.state().dirty")
        pg.keyboard.press("Enter")
        pg.wait_for_function("/Saved/.test(document.getElementById('qe-msg').textContent)", timeout=10000)
        assert pg.evaluate("window.__nanotagQC.state().times.event_start") < st2["times"]["event_start"]
        pg.keyboard.press("z")
        pg.wait_for_function("/opened it/.test(document.getElementById('qe-msg').textContent)", timeout=10000)
        assert abs(pg.evaluate("window.__nanotagQC.state().times.event_start") - st2["times"]["event_start"]) < 1e-9
        # suppress with the button, un-suppress with S; mark with a note; Previous goes back
        pg.click("#qe-sup")
        pg.wait_for_function("document.getElementById('qe-sup').textContent === 'Un-suppress'", timeout=10000)
        pg.keyboard.press("s")
        pg.wait_for_function("document.getElementById('qe-sup').textContent === 'Suppress'", timeout=10000)
        pg.fill("#qe-note", "check E4")
        pg.click("#qe-mark")
        pg.wait_for_function("document.getElementById('qe-mark').textContent === 'Unmark'", timeout=10000)
        assert "check E4" in pg.locator("#qe-status").inner_text()
        href = pg.locator("#qe-tagger").get_attribute("href")
        assert href.startswith("/tagger/?rec=") and f"&set={nn}&ev=" in href, href
        pg.click("#qe-prev")
        pg.wait_for_function("window.__nanotagQC.state() && window.__nanotagQC.state().i === 0", timeout=15000)
        pg.keyboard.press("Escape")
        pg.wait_for_function("!document.getElementById('qc-ed').classList.contains('on')", timeout=5000)
        n_marked = int(srv.py(f"from nanotag import annotations as A; print(sum(1 for e in A.list_events({nn}) if e['marked']))"))
        assert n_marked == 2, n_marked          # one marked by the server checks, one here
        pg.select_option("#qc-show", "marked")
        pg.wait_for_function(f"document.querySelectorAll('.qc-card').length === {n_marked}", timeout=10000)
        assert "reviewed" in pg.locator("#qc-prog").inner_text()
        print("  [browser] QC album (flagged first, filter), editor: mouse drag clears the red flag, Next saves and "
              "marks reviewed, events around it fetched ahead (Next and arrows make no request), Save greyed out when "
              "saved, keys 1 / Shift+, / Enter / Z / ← →, Suppress / S, Mark with a note, Previous, Esc; picture size")

        # Send to QC from the report (Cluster median properties)
        pg.goto(f"{srv.base}/cluster/{run['id']}/report", referer=srv.base + "/experiments")
        pg.wait_for_selector("#tab-report .nt-med-card", timeout=60000)
        link = pg.locator("#tab-report .nt-med-qcl").first.get_attribute("href")
        assert link.startswith(f"/experiments/{exp}/qc?set={nn}&run={run['id']}&k={run['final_k']}&cluster=0"), link
        q = bctx.new_page()
        q.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        q.goto(srv.base + link, referer=srv.base + "/experiments")
        q.wait_for_selector(".qc-card", timeout=30000)
        assert q.locator("#qc-cl").input_value() == "0" and "distance from the cluster median" in q.locator("#qc-prog").inner_text()
        print("  [browser] Send to QC from a cluster card opens QC on that cluster, ordered by distance from its median")

        # the Tagger: Show suppressed (ticked) and the Suppress / un-suppress button
        ev = srv.py(f"from nanotag import annotations as A; e = A.get_event({bad[1]}); print(e['recording_id'])")
        pg.goto(f"{srv.base}/tagger/?rec={ev}&set={nn}&ev={bad[1]}", referer=srv.base + "/experiments")
        pg.wait_for_selector("#graph .main-svg", timeout=60000)
        pg.wait_for_function("document.querySelector('#opts input[value=\"supp\"]')", timeout=30000)
        assert pg.locator("#opts input[value='supp']").is_checked()
        time.sleep(2.0)                     # the event in the address is selected
        pg.click("#supp-row")
        pg.wait_for_function("/Suppressed: the event is left out/.test(document.getElementById('msg').textContent)",
                             timeout=15000)
        pg.wait_for_function("document.querySelector('#graph .js-plotly-plot').data.some(t => t.name === 'suppressed')",
                             timeout=15000)
        pg.locator("#opts input[value='supp']").uncheck()
        pg.wait_for_function("!document.querySelector('#graph .js-plotly-plot').data.some(t => t.name === 'suppressed')",
                             timeout=15000)
        pg.locator("#opts input[value='supp']").check()
        pg.click("#supp-row")
        pg.wait_for_function("/Un-suppressed/.test(document.getElementById('msg').textContent)", timeout=15000)
        # ---- 0.1.24: modified by, original positions, time between points
        pg.goto(f"{srv.base}/experiments/{exp}/qc?set={nn}", referer=srv.base + "/experiments")
        pg.wait_for_selector(".qc-card", timeout=30000)
        assert pg.evaluate("[window.__nanotagQC.fmtGap(0.31), window.__nanotagQC.fmtGap(0.0042), "
                           "window.__nanotagQC.fmtGap(1.237), window.__nanotagQC.fmtGap(-0.012)]") == \
            ["310 ms", "4.2 ms", "1.24 s", "-12 ms"]
        card = pg.locator(f".qc-card[data-id='{mod_id}']")
        pg.select_option("#qc-show", "modified")
        pg.wait_for_function(f"document.querySelector('.qc-card[data-id=\"{mod_id}\"]')", timeout=10000)
        n_mod = pg.evaluate("document.querySelectorAll('.qc-card').length")
        assert n_mod == pg.evaluate("document.querySelectorAll('.qc-card .qc-mod').length") and n_mod >= 3, n_mod
        assert "modified by contractor" in card.locator(".qc-mod").inner_text() and card.locator(".qc-i").count() == 1
        assert "admin" in card.locator(".qc-mod").get_attribute("title")
        assert "modified in QC" in pg.locator("#qc-prog").inner_text()
        card.click()
        pg.wait_for_function(f"window.__nanotagQC.state() && window.__nanotagQC.state().id === {mod_id}", timeout=20000)
        pg.wait_for_function("/modified by contractor/.test(document.getElementById('qe-mod').textContent)", timeout=10000)
        rows = pg.locator("#qe-chg table tr").count()
        assert rows == 3 and "O2" in pg.locator("#qe-chg").inner_text() and "E3" in pg.locator("#qe-chg").inner_text(), rows
        time.sleep(0.3)
        gaps = pg.evaluate("window.__nanotagQC.gaps()")
        assert [(g["a"], g["b"], g["row"]) for g in gaps] == [
            ("event_start", "event_plateau", 0), ("event_plateau", "event_end", 0), ("event_start", "event_end", 1),
            ("entry_base_t", "entry_peak_t", 0), ("entry_peak_t", "exit_peak_t", 0), ("exit_peak_t", "exit_base_t", 0),
            ("entry_base_t", "exit_base_t", 1)], gaps
        st = pg.evaluate("window.__nanotagQC.state()")["times"]
        want = pg.evaluate(f"window.__nanotagQC.fmtGap({st['event_end']} - {st['event_start']})")
        assert gaps[2]["text"] == want and (want.endswith(" ms") or want.endswith(" s")), (gaps[2], want)
        # dragging a point updates its brackets
        yk = pg.evaluate("window.__nanotagQC.yOfChannel(0)")
        x0 = pg.evaluate(f"window.__nanotagQC.xOf({st['event_plateau']})")
        pg.mouse.move(x0, yk); pg.mouse.down(); pg.mouse.move(x0 + 40, yk, steps=4); pg.mouse.up()
        g2 = pg.evaluate("window.__nanotagQC.gaps()")
        assert g2[0]["text"] != gaps[0]["text"] and g2[2]["text"] == gaps[2]["text"], (g2[:3], gaps[:3])
        pg.click("#qe-revert")
        # the checkboxes: on by default, remembered
        assert pg.locator(".qc-view input[data-pref='gaps']").is_checked() and pg.locator(".qc-view input[data-pref='ghost']").is_checked()
        pg.locator(".qc-view input[data-pref='gaps']").uncheck()
        assert pg.evaluate("window.__nanotagQC.gaps()") == [] and pg.evaluate("localStorage.getItem('nanotag-qc-gaps')") == "0"
        pg.locator(".qc-view input[data-pref='gaps']").check()
        pg.locator(".qc-view input[data-pref='ghost']").uncheck()
        assert not pg.locator("#qc-bar input[data-pref='ghost']").is_checked(), "one setting for the album and the editor"
        pg.locator(".qc-view input[data-pref='ghost']").check()
        pg.keyboard.press("Escape")
        assert not errors, "browser errors:\n" + "\n".join(errors)
        print("  [browser] QC 0.1.24: 'modified by' on the pictures (with i for several people) and in the editor, Show: modified, "
              "the change table, time between points (7 brackets, updated while dragging), checkboxes on by default and remembered")
        assert not errors, "browser errors:\n" + "\n".join(errors)
        print("  [browser] Tagger: Show suppressed ticked by default, Suppress / un-suppress selected, hatched "
              "bands hidden when unticked")
        b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromium", default=None)
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="nanotag_qc_"))
    srv = R.Server("qc", PORT).start()
    try:
        s, exp, nn = setup(srv, tmp)
        sys.path.insert(0, str(HERE.parent))
        run, bad = check_server(srv, s, exp, nn)
        mod_id = check_modified(srv, s, nn)
        check_browser(srv, exp, nn, run, bad, args.chromium, mod_id)
        print("\nQC TEST PASSED")
    finally:
        srv.stop()
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
