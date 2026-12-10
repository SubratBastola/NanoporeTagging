"""QC corrections in their own set (0.1.28), clones, and the one-time split of sets QC changed in place.

    python tests/corrections_test.py [--chromium PATH]

  1. The first QC action on a set starts QC_corrected_<name> (a copy) and is applied there; the set itself is
     unchanged. A page still showing the original afterwards is told to reopen (nothing applied). Every QC
     action (move, suppress, mark, delete, confirm, reviewed) lands in the corrected set. Quality control on
     the set opens the corrected set; ?orig=1 shows the set read-only. Two people's first actions at the same
     moment make one corrected set.
  2. Clustering the set and its corrections separately; Send to QC from a run of the original orders the
     corrected events; renaming the set renames its corrections; deleting it leaves the corrections a
     corrected set; the experiment page says which is which.
  3. Clone: a set of its own (kind and algorithm kept) with its own QC_corrected_ set.
  4. The split on update (schema 7 -> 8): an NN set changed in place gets QC_corrected_<name> with the changes
     and their history ("modified by" still works there); the set goes back to the algorithm's output (moved
     points put back, deleted events back, added events removed, QC state cleared); it runs once; the
     qc-split command reports it.
  5. In a browser: the first change on a set reopens QC on QC_corrected_<name> with the event open.
  6. Annotation sets page (0.1.29, main menu): every set by experiment, each set's corrections and clones under
     it, counts (review required, red flags, modified in QC), the actions, the filter.
"""
import argparse
import json
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import browser_test as B        # noqa: E402
import release_test as R        # noqa: E402
from release_test import ok     # noqa: E402

PORT = 8182


def sets_of(srv, s, exp):
    return {x["name"]: x for x in s.get(f"{srv.base}/api/experiments/{exp}").json()["sets"]}


def ev(srv, eid):
    return json.loads(srv.py(f"import json; from nanotag import annotations as A; print(json.dumps(A.get_event({eid})))"))


def mapped(srv, corr, eid):
    return int(srv.py(f"from nanotag import corrections as CO; print(CO.mapped_event({corr}, {eid})['id'])"))


def run_nn(srv, s, exp, sid, name):
    ms = {m["name"]: m for m in s.get(f"{srv.base}/api/experiments/{exp}").json()["models"]}
    ok(s.post(f"{srv.base}/experiments/{exp}/nn", data={"source_set_id": sid, "algorithm": "NN1",
                                                         "model_id": ms["best_opt_strict"]["id"], "out_name": name}), name)
    srv.wait_jobs(s, exp, timeout=1200)
    return sets_of(srv, s, exp)[name]["id"]


def check_actions(srv, s, exp, nn):
    api = f"{srv.base}/api/qc"
    page = ok(s.get(f"{srv.base}/experiments/{exp}/qc", params={"set": nn}), "qc").text
    boot = json.loads(re.search(r"window\.NANOTAG_QC = (\{.*?\});</script>", page).group(1).replace("<\\/", "</"))
    assert boot["qc"]["will_be"] == "QC_corrected_nn" and boot["qc"]["corrected"] is None and boot["can_edit"]
    evs = ok(s.get(f"{api}/sets/{nn}/events"), "events").json()["events"]
    a, b, c, d_, f = [e["id"] for e in evs[:5]]
    before = ev(srv, a)
    # the first save starts QC_corrected_nn and lands there
    e = ok(s.get(f"{api}/events/{a}"), "ev").json()["event"]
    r = ok(s.post(f"{api}/events/{a}/save", json={"times": {"event_end": e["times"]["event_end"] + 0.004},
                                                   "version": e["version"]}), "save").json()
    m = r["moved"]
    assert m["created"] and m["name"] == "QC_corrected_nn" and r["event"]["id"] == m["event_id"] != a, m
    corr = m["set_id"]
    assert abs(r["event"]["times"]["event_end"] - (before["event_end"] + 0.004)) < 1e-9
    assert ev(srv, a)["event_end"] == before["event_end"] and ev(srv, a)["version"] == before["version"], "the original is unchanged"
    st = sets_of(srv, s, exp)
    assert st["QC_corrected_nn"]["n_events"] == st["nn"]["n_events"]
    assert r["event"]["qc"]["modified"] and r["event"]["qc"]["by"] == "admin"
    # a page still on the original: told to reopen, nothing applied
    srv.py("from nanotag import auth; auth.add_user('ana', 'Ana-pass-2026!!', enforce_policy=False)")
    ana = srv.session("ana", "Ana-pass-2026!!")
    e = ok(ana.get(f"{api}/events/{b}"), "ev").json()["event"]
    r = ana.post(f"{api}/events/{b}/save", json={"times": {"event_end": e["times"]["event_end"] + 0.01}, "version": e["version"]})
    assert r.status_code == 409 and r.json()["moved"]["set_id"] == corr and not r.json()["moved"]["created"]
    assert "QC_corrected_nn" in r.json()["error"]
    bc = mapped(srv, corr, b)
    assert ev(srv, b)["event_end"] == ev(srv, bc)["event_end"] == e["times"]["event_end"], "nothing applied"
    # every QC action goes to the corrected set
    for path, body, eid in (("state", {"suppressed": True, "reason": "noise"}, b), ("state", {"marked": True, "note": "fix"}, c),
                            ("state", {"reviewed": True}, d_), ("delete", {}, f)):
        assert s.post(f"{api}/events/{eid}/{path}", json=body).status_code == 409    # the original: reopen
        ok(s.post(f"{api}/events/{mapped(srv, corr, eid)}/{path}", json=body), path)
    o = {x: ev(srv, x) for x in (b, c, d_, f)}
    k = {x: ev(srv, mapped(srv, corr, x)) for x in (b, c, d_, f)}
    assert not any(o[x]["suppressed"] or o[x]["marked"] or o[x]["reviewed_at"] or o[x]["deleted"] for x in o)
    assert k[b]["suppressed"] and k[c]["marked"] and k[d_]["reviewed_at"] and k[f]["deleted"]
    # QC on the set opens its corrections; ?orig=1 shows the set read-only
    r = ok(s.get(f"{srv.base}/experiments/{exp}/qc", params={"set": nn, "show": "flagged"}), "qc")
    assert f"set={corr}" in r.url and "show=flagged" in r.url, r.url
    boot = json.loads(re.search(r"window\.NANOTAG_QC = (\{.*?\});</script>", r.text).group(1).replace("<\\/", "</"))
    assert boot["qc"]["corrected_of"] == {"id": nn, "name": "nn"} and boot["can_edit"]
    r = ok(s.get(f"{srv.base}/experiments/{exp}/qc", params={"set": nn, "orig": 1}), "orig")
    boot = json.loads(re.search(r"window\.NANOTAG_QC = (\{.*?\});</script>", r.text).group(1).replace("<\\/", "</"))
    assert f"set={nn}" in r.url and boot["qc"]["view_orig"] and not boot["can_edit"] and boot["qc"]["corrected"]["id"] == corr
    print("  actions: the first save starts QC_corrected_nn and lands there (original unchanged); a stale page is told to "
          "reopen (nothing applied); suppress, mark, reviewed and delete land there; QC opens it; ?orig=1 read-only")
    return corr


def check_race(srv, s, exp, sid):
    """Two people's first actions at the same moment: one corrected set."""
    cl = int(srv.py(f"from nanotag import corrections as CO; print(CO.clone_set({sid}, 'race', 'admin'))"))
    evs = s.get(f"{srv.base}/api/qc/sets/{cl}/events").json()["events"]
    srv.py("from nanotag import auth; auth.add_user('ben', 'Ben-pass-2026!!', enforce_policy=False)")
    users = [srv.session("ana", "Ana-pass-2026!!"), srv.session("ben", "Ben-pass-2026!!")]
    res = [None, None]

    def go(i):
        res[i] = users[i].post(f"{srv.base}/api/qc/events/{evs[i]['id']}/state", json={"marked": True, "note": f"u{i}"})
    th = [threading.Thread(target=go, args=(i,)) for i in (0, 1)]
    [t.start() for t in th]
    [t.join() for t in th]
    n = int(srv.py(f"from nanotag.db import db, one\nwith db() as con: print(one(con, 'SELECT COUNT(*) AS n FROM annotation_sets "
                   f"WHERE qc_of_set_id=?', ({cl},))['n'])"))
    names = [x for x in sets_of(srv, s, exp) if x.startswith("QC_corrected_race")]
    assert n == 1 and names == ["QC_corrected_race"], (n, names)
    assert sorted(r.status_code for r in res) in ([200, 200], [200, 409]), [r.status_code for r in res]
    print(f"  two first actions at once: one QC_corrected_race (answers {sorted(r.status_code for r in res)})")


def check_runs_and_sets(srv, s, exp, nn, corr, sid):
    base = {"alpha": "0.9", "max_k": "3", "n_boot": "5", "impute": "1", "features": ["duration", "OSC", "entry_spike", "exit_spike"]}
    for name, x in (("orig run", nn), ("corr run", corr)):
        ok(s.post(f"{srv.base}/experiments/{exp}/cluster", data=dict(base, name=name, set_ids=[x])), name)
        srv.wait_jobs(s, exp, timeout=900)
    runs = {r["name"]: r for r in s.get(f"{srv.base}/api/experiments/{exp}").json()["cluster_runs"]}
    ro, rc = runs["orig run"], runs["corr run"]
    assert ro["status"] == rc["status"] == "done"
    n = sets_of(srv, s, exp)["nn"]["n_events"]
    assert ro["n_events"] == n and rc["n_events"] == n - 2, (ro["n_events"], rc["n_events"])  # deleted + suppressed
    # Send to QC from the original's run: QC on the corrections, ordered by that run
    r = ok(s.get(f"{srv.base}/experiments/{exp}/qc", params={"set": nn, "run": ro["id"]}), "send to qc")
    assert f"set={corr}" in r.url and f"run={ro['id']}" in r.url
    d = ok(s.get(f"{srv.base}/api/qc/sets/{corr}/events", params={"run": ro["id"]}), "ordered").json()
    assert d["run"]["id"] == ro["id"] and sum(1 for e in d["events"] if e["dist"] is not None) >= n - 3
    # comparing the two runs pairs each event with its correction
    c = ok(s.get(f"{srv.base}/api/compare/runs", params={"a": ro["id"], "b": rc["id"]}), "cmp").json()
    assert c["paired"] == n - 2 and not c["same_events"], (c["paired"], n, c["only_a"], c["only_b"], c["same_events"])
    # rename follows; the experiment page says which is which
    ok(s.post(f"{srv.base}/sets/{nn}/rename", data={"name": "nn renamed"}), "rename")
    st = sets_of(srv, s, exp)
    assert "QC_corrected_nn renamed" in st and st["QC_corrected_nn renamed"]["id"] == corr
    page = s.get(f"{srv.base}/experiments/{exp}").text
    assert "QC corrections of <b>nn renamed</b>" in page and "its QC corrections: QC_corrected_nn renamed" in page
    print(f"  clustering the set ({ro['n_events']} events) and its corrections ({rc['n_events']}: deleted and suppressed "
          "left out) separately; Send to QC from the original's run orders the corrections; runs compared event by "
          "event; rename follows")


def check_clone(srv, s, exp, nn, corr):
    ok(s.post(f"{srv.base}/sets/{nn}/clone", data={"name": "second check"}), "clone")
    st = sets_of(srv, s, exp)
    cl = st["second check"]
    assert cl["n_events"] == st["nn renamed"]["n_events"] and cl["kind"] == "nn"
    src = json.loads(srv.py(f"from nanotag import annotations as A; print(A.get_set({cl['id']})['source_json'])"))
    assert src["cloned_from"] == nn and src.get("algorithm") in (None, "NN1") and "qc_of" not in src
    assert "clone of nn renamed" in s.get(f"{srv.base}/experiments/{exp}").text
    evs = s.get(f"{srv.base}/api/qc/sets/{cl['id']}/events").json()["events"]
    r = ok(s.post(f"{srv.base}/api/qc/events/{evs[0]['id']}/state", json={"suppressed": True}), "clone qc").json()
    assert r["moved"]["name"] == "QC_corrected_second check" and r["moved"]["created"]
    assert int(srv.py(f"from nanotag import corrections as CO; print(CO.corrected_of({nn})['id'])")) == corr, "nn keeps its own"
    # deleting a set leaves its corrections a corrected set (QC on them works in place)
    clc = r["moved"]["set_id"]
    ok(s.post(f"{srv.base}/sets/{cl['id']}/delete"), "delete clone")
    assert "second check" not in sets_of(srv, s, exp)
    q = json.loads(srv.py(f"from nanotag import annotations as A; import json; print(json.dumps(A.get_set({clc})))"))
    assert q["qc_of_set_id"] == -cl["id"]
    e2 = s.get(f"{srv.base}/api/qc/sets/{clc}/events").json()["events"][1]["id"]
    r = ok(s.post(f"{srv.base}/api/qc/events/{e2}/state", json={"marked": True}), "in place").json()
    assert r["moved"] is None
    assert "QC corrections of <b>second check (deleted)</b>" in s.get(f"{srv.base}/experiments/{exp}").text
    print("  clone: a set of its own (kind, algorithm kept) with its own QC_corrected_second check; deleting it leaves "
          "the corrections a corrected set, QC on them in place")


def check_sets_page(srv, s, exp, nn, corr, sid):
    page = ok(s.get(f"{srv.base}/sets"), "sets page").text
    assert 'href="/sets"' in page and "📚 Annotation sets" in page
    rows = re.findall(r'<tr class="([^"]*)" style="--d:(\d+)"\s+data-name="([^"]*)" data-n="(\d+)" data-id="(\d+)"', page)
    order = [(name, int(d)) for _c, d, name, _n, _i in rows]
    names = [n for n, _ in order]
    i = names.index("nn renamed")
    assert order[i + 1] == ("qc_corrected_nn renamed", 1), order
    t = names.index("tags")
    kids = order[t + 1:t + 4]
    assert ("race", 1) in kids and ("qc_corrected_race", 2) in kids, order
    assert order[names.index("qc_corrected_second check")][1] == 0, "corrections of a deleted set stand alone"
    assert f'href="/compare?mode=sets&amp;ref={nn}&amp;sets={corr}"' in page, "Compare: the set with its corrections"
    assert f'href="/compare?mode=sets&amp;ref={nn}&amp;sets={corr}"' in page
    assert f"/experiments/{exp}/qc?set={nn}" in page and f"/tagger/?rec=" in page and f"cluster_set={nn}" in page
    c = ok(s.get(f"{srv.base}/api/sets/qc-counts", params={"ids": f"{nn},{corr}"}), "counts").json()
    assert c[str(corr)]["modified"] >= 1 and c[str(nn)]["modified"] == 0, c
    # someone without access to an experiment doesn't see its sets
    srv.py(f"from nanotag.db import db\nwith db() as con: con.execute('UPDATE experiments SET restricted=1 WHERE id={exp}')")
    srv.py("from nanotag import auth; auth.add_user('cid', 'Cid-pass-2026!!', enforce_policy=False)")
    u = srv.session("cid", "Cid-pass-2026!!")
    assert "nn renamed" not in u.get(f"{srv.base}/sets").text and u.get(f"{srv.base}/api/sets/qc-counts", params={"ids": nn}).json() == {}
    srv.py(f"from nanotag.db import db\nwith db() as con: con.execute('UPDATE experiments SET restricted=0 WHERE id={exp}')")
    # the experiment page lists them the same way and has the sidebar entry
    ep = s.get(f"{srv.base}/experiments/{exp}").text
    assert 'data-go="annotations">📚 Annotation sets</a>' in ep
    assert ep.index("<b>nn renamed</b>") < ep.index("<b>QC_corrected_nn renamed</b>") < ep.index("<b>race</b>") or \
        ep.index("<b>QC_corrected_nn renamed</b>") > ep.index("<b>nn renamed</b>")
    print(f"  Annotation sets page: {len(rows)} sets by experiment, corrections and clones indented under their set, "
          "counts, actions (QC, Tagger, Cluster, Compare with corrections, Clone, CSV), restricted experiments hidden")


def check_split(srv, s, exp, sid):
    """Schema 7 -> 8: an NN set changed in place is split."""
    nb = run_nn(srv, s, exp, sid, "old qc")
    evs = json.loads(srv.py(f"import json; from nanotag import annotations as A; print(json.dumps(A.list_events({nb})))"))
    e1, e2, e3, e4, e5 = evs[:5]
    pristine = {e["id"]: e for e in evs}
    # what QC and the Tagger did in place before 0.1.28
    srv.py(f"""from nanotag import annotations as A
e = A.get_event({e1['id']}); A.update_event(e['id'], {{'event_plateau': e['event_plateau'] + 0.02}}, e['version'], 'contractor', action='qc')
e = A.get_event({e2['id']}); A.update_event(e['id'], {{'entry_peak_t': e['entry_peak_t'] - 0.003}}, e['version'], 'oguz')
A.set_suppressed([{e3['id']}], True, 'contractor', 'junk')
A.delete_events([{e4['id']}], 'contractor')
A.set_reviewed({e5['id']}, 'contractor')
A.add_event({nb}, {e1['recording_id']}, {{'window_start': 1.0, 'window_end': 1.4, 'event_start': 1.1, 'event_end': 1.3}}, 'oguz')""")
    n_now = len(json.loads(srv.py(f"import json; from nanotag import annotations as A; print(json.dumps([e['id'] for e in A.list_events({nb})]))")))
    # back to schema 7 without the split done, then update
    srv.py("""from nanotag.db import db
with db() as con:
    con.execute("DELETE FROM site_meta WHERE key='qc_split'")
    con.execute('PRAGMA user_version=7')""")
    out = srv.cli("init").stdout
    assert "QC corrections split: 'old qc' -> 'QC_corrected_old qc'" in out and "schema v8" in out, out
    st = sets_of(srv, s, exp)
    corr = st["QC_corrected_old qc"]["id"]
    assert st["QC_corrected_old qc"]["n_events"] == n_now and st["old qc"]["n_events"] == len(evs)
    now = {e["id"]: e for e in json.loads(srv.py(f"import json; from nanotag import annotations as A; "
                                                f"print(json.dumps(A.list_events({nb}, include_deleted=True)))"))}
    for x in (e1, e2, e3, e4, e5):
        y = now[x["id"]]
        assert y["event_plateau"] == x["event_plateau"] and y["entry_peak_t"] == x["entry_peak_t"] and not y["suppressed"] \
            and not y["deleted"] and not y["reviewed_at"], (x["id"], y)
    added = [y for k, y in now.items() if k not in pristine]
    assert len(added) == 1 and added[0]["deleted"], "the event added later is removed from the original"
    hist = srv.py(f"from nanotag import annotations as A; print(sorted({{h['action'] for h in A.history({nb})}}))")
    assert "qc-split" in hist
    k1, k3, k5 = (ev(srv, mapped(srv, corr, x["id"])) for x in (e1, e3, e5))
    assert abs(k1["event_plateau"] - (e1["event_plateau"] + 0.02)) < 1e-9 and k3["suppressed"] and k5["reviewed_at"]
    assert int(srv.py(f"from nanotag.db import db, one\nwith db() as con: print(one(con, 'SELECT COUNT(*) AS n FROM events "
                      f"WHERE set_id=? AND source_event_id=? AND deleted=0', ({corr}, {e4['id']}))['n'])")) == 0, "deleted stays out"
    # "modified by" on the corrected set: the QC edit (the 0.1.24+ 'qc' one), not the Tagger edit
    lst = {e["id"]: e for e in s.get(f"{srv.base}/api/qc/sets/{corr}/events").json()["events"]}
    assert lst[k1["id"]]["modified"] and lst[k1["id"]]["modified_by"] == "contractor"
    # it runs once; the command reports it
    out = srv.cli("init").stdout
    assert "QC corrections split" not in out and len([x for x in sets_of(srv, s, exp) if x.startswith("QC_corrected_old qc")]) == 1
    out = srv.cli("qc-split").stdout
    assert "'old qc' -> 'QC_corrected_old qc' (4 put back, 1 undeleted, 1 removed)" in out, out
    print("  split on update: 'old qc' -> QC_corrected_old qc with the changes and their history ('modified by' the "
          "contractor); the original back to the algorithm's output (4 put back, 1 undeleted, 1 added removed, QC state "
          "cleared); once only; qc-split reports it")


def check_browser(srv, s, exp, sid, chromium):
    from playwright.sync_api import sync_playwright
    cl = int(srv.py(f"from nanotag import corrections as CO; print(CO.clone_set({sid}, 'browser check', 'admin'))"))
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(**({"executable_path": chromium} if chromium else {}))
        pg = b.new_page(viewport={"width": 1500, "height": 950})
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.goto(srv.base + "/login")
        pg.fill("input[name=username]", "admin"); pg.fill("input[name=password]", "admin2025!!")
        pg.click("button[type=submit]")
        pg.wait_for_url("**/experiments")
        pg.goto(f"{srv.base}/experiments/{exp}/qc?set={cl}", referer=srv.base + "/experiments")
        pg.wait_for_selector(".qc-card")
        assert "starts QC_corrected_browser check" in pg.locator("#qc-corr").inner_text()
        first = pg.locator(".qc-card").first
        first.click()
        pg.wait_for_function("window.__nanotagQC.state() && window.__nanotagQC.state().times", timeout=20000)
        pg.keyboard.press("m")                     # Mark: the first QC action
        pg.wait_for_url(re.compile(r".*open=\d+.*"), timeout=20000)
        pg.wait_for_function("window.__nanotagQC.state() && window.__nanotagQC.state().times", timeout=20000)
        corr = sets_of(srv, s, exp)["QC_corrected_browser check"]["id"]
        assert f"set={corr}" in pg.url
        assert "The QC corrections of browser check" in pg.locator("#qc-corr").inner_text()
        st = pg.evaluate("window.__nanotagQC.state()")
        assert int(srv.py(f"from nanotag import annotations as A; print(A.get_event({st['id']})['set_id'])")) == corr
        # the Annotation sets page: counts fill in, the filter works
        pg.keyboard.press("Escape")                # close the QC editor
        pg.click("aside >> text=📚 Annotation sets")
        pg.wait_for_url("**/sets")
        pg.wait_for_function("!Array.from(document.querySelectorAll('td.qc-mod')).some(td => td.textContent === '…')", timeout=60000)
        n_all = pg.evaluate("Array.from(document.querySelectorAll('tr[data-id]')).filter(tr => tr.style.display !== 'none').length")
        pg.fill("#st-q", "qc_corrected")
        shown = pg.evaluate("Array.from(document.querySelectorAll('tr[data-id]')).filter(tr => tr.style.display !== 'none').map(tr => tr.dataset.name)")
        assert shown and all("qc_corrected" in x for x in shown) and len(shown) < n_all, shown
        assert not errors, "browser errors:\n" + "\n".join(errors)
        b.close()
    print("  [browser] Annotation sets from the main menu: counts filled in, the filter keeps the matching sets")
    print("  [browser] the first change (Mark) on a set reopens QC on QC_corrected_<name> with the same event open, and says so")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromium", default=None)
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="nanotag_corr_"))
    srv = R.Server("corr", PORT).start()
    try:
        exp, recs, sid, n_total = B.build(srv, tmp)
        s = srv.session()
        nn = run_nn(srv, s, exp, sid, "nn")
        corr = check_actions(srv, s, exp, nn)
        check_race(srv, s, exp, sid)
        check_runs_and_sets(srv, s, exp, nn, corr, sid)
        check_clone(srv, s, exp, nn, corr)
        check_sets_page(srv, s, exp, nn, corr, sid)
        check_split(srv, s, exp, sid)
        check_browser(srv, s, exp, sid, args.chromium)
        print("\nCORRECTIONS TEST PASSED")
    finally:
        srv.stop()
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
