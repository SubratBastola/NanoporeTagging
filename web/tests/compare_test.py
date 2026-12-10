"""Compare outputs (0.1.26): annotation sets against a reference, and two clustering runs.

    python tests/compare_test.py [--chromium PATH]

On a throw-away server with synthetic recordings, NN1 and NN2 sets, a hand-made set in another experiment
(the same ABF imported there), QC edits and two clustering runs:
  1. Annotation sets: matching by ABF file and window (also across experiments), the statistics per landmark
     and feature, a set before its QC edits against the set now (moved points, a deleted event), events
     listed by disagreement, the event panel (signal + every set's points), the CSV, access rules.
  2. Clustering runs: the cross table, agreement (ARI, corresponding clusters), a run against itself, a cell's
     events, and the annotation comparison limited to one cell.
  3. In a browser: both modes draw, the event plot is drawn, arrow keys step, a cell lists its events, the
     Sankey is drawn, no errors and no missing files.
  4. Save as PDF (0.1.27): the print copy holds the selections, the tables (with their colors in print: heat
     map, chips, histograms, "not found"), the selected event and the Sankey as pictures; only it is printed;
     a real PDF is made from it (kept with --keep-pdf DIR).
"""
import argparse
import io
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

PORT = 8178
ROOT = HERE.parent


def sets_of(srv, s, exp):
    return {x["name"]: x for x in s.get(f"{srv.base}/api/experiments/{exp}").json()["sets"]}


def setup(srv, s, tmp, exp, sid):
    srv.cli("register-model", str(ROOT / "vendor" / "best_opt_strict2.pt"), "--name", "best_opt_strict2")
    ms = {m["name"]: m for m in s.get(f"{srv.base}/api/experiments/{exp}").json()["models"]}
    for algo, m, name in (("NN1", "best_opt_strict", "nn1"), ("NN2", "best_opt_strict2", "nn2")):
        ok(s.post(f"{srv.base}/experiments/{exp}/nn", data={"source_set_id": sid, "algorithm": algo,
                                                             "model_id": ms[m]["id"], "out_name": name}), algo)
        srv.wait_jobs(s, exp, timeout=1200)
    st = sets_of(srv, s, exp)
    # a hand-made set in another experiment: the first recording imported there, NN1's landmarks as "hand" tags
    r = ok(s.post(srv.base + "/experiments/new", data={"name": "Hand"}), "exp")
    hexp = int(re.search(r"/experiments/(\d+)", r.url).group(1))
    f = sorted(tmp.glob("*.fakeabf.npz"))[0]
    R.upload(srv, s, f, hexp)
    srv.wait_jobs(s, hexp)
    x = ok(s.get(f"{srv.base}/sets/{st['nn1']['id']}/export", params={"layout": "legacy", "fmt": "csv"}), "export")
    ok(s.post(f"{srv.base}/experiments/{hexp}/import-events",
              files={"files": ("hand.csv", x.content, "text/csv")}, data={"new_name": "Hand tags"}), "import")
    hand = sets_of(srv, s, hexp)["Hand tags"]
    assert hand["n_events"] == 15, hand        # the events of the one recording imported there
    return st["nn1"]["id"], st["nn2"]["id"], hand["id"], hexp


def check_sets(srv, s, exp, sid, nn1, nn2, hand, hexp):
    api = f"{srv.base}/api/compare"
    page = ok(s.get(f"{srv.base}/compare", params={"exp": exp}), "page").text
    boot = json.loads(re.search(r"window\.NANOTAG_CMP = (\{.*?\});</script>", page).group(1).replace("<\\/", "</"))
    assert {x["id"] for x in boot["sets"]} >= {sid, nn1, nn2, hand} and not any(x["qc"] for x in boot["sets"])
    assert next(x for x in boot["sets"] if x["id"] == nn2)["algo"] == "NN2"
    assert 'href="/compare"' in page and f'href="/compare?exp={exp}"' in s.get(f"{srv.base}/experiments/{exp}").text
    n = sets_of(srv, s, exp)["nn1"]["n_events"]
    # NN1 against NN2 (same windows) and against itself
    d = ok(s.get(f"{api}/sets", params={"ref": nn1, "sets": f"{nn2},{nn1}"}), "sets").json()
    a, same = d["sets"]
    assert a["matched"] == n and a["missing"] == 0 and a["extra"] == 0 and len(d["rows"]) == n
    assert [l["lab"] for l in a["landmarks"]] == ["O1", "O2", "O3", "E1", "E2", "E3", "E4"]
    assert all(l["n"] == 0 or (l["med_abs"] >= 0 and 0 <= l["w20"] <= 100 and sum(l["hist"]) == l["n"]) for l in a["landmarks"])
    assert all(l["med_abs"] == 0 and l["changed"] == 0 and l["w5"] == 100 for l in same["landmarks"] if l["n"]), same["landmarks"]
    assert all(f["med_abs"] == 0 for f in same["features"] if f["n"])
    scores = [r["score"] for r in d["rows"]]
    assert scores == sorted(scores, key=lambda x: (-x[0], -x[1], -x[2])), "events listed by disagreement"
    # the window set (half of its events tagged by hand) as the reference: every window matched, points measured
    # only where the reference has them
    d = ok(s.get(f"{api}/sets", params={"ref": sid, "sets": nn1}), "sets").json()
    n_tagged = int(srv.py(f"from nanotag import annotations as A; print(sum(1 for e in A.list_events({sid}) if e['event_start'] is not None))"))
    assert d["sets"][0]["matched"] == n and 0 < n_tagged < n and all(l["n_ref"] == n_tagged for l in d["sets"][0]["landmarks"])
    # across experiments: the hand-made set (one recording) against NN1 -> its 15 events match by file name
    d = ok(s.get(f"{api}/sets", params={"ref": hand, "sets": nn1}), "sets").json()
    h = d["sets"][0]
    assert h["matched"] == 15 and h["extra"] == n - 15 and all(l["med_abs"] == 0 for l in h["landmarks"] if l["n"]), h
    # QC (0.1.28: in QC_corrected_nn1): move O2 of two events, delete one -> nn1 against its corrections
    evs = ok(s.get(f"{srv.base}/api/qc/sets/{nn1}/events"), "qc").json()["events"]
    moved = [e["id"] for e in evs if not e["red"]][:2]
    gone = [e["id"] for e in evs if e["id"] not in moved][0]
    corr = None
    for eid in moved:
        if corr:
            eid = int(srv.py(f"from nanotag import corrections as CO; print(CO.mapped_event({corr}, {eid})['id'])"))
        e = ok(s.get(f"{srv.base}/api/qc/events/{eid}"), "ev").json()["event"]
        r = ok(s.post(f"{srv.base}/api/qc/events/{eid}/save", json={"times": {"event_plateau": e["times"]["event_plateau"] + 0.012},
                                                                     "version": e["version"]}), "save").json()
        corr = corr or r["moved"]["set_id"]
    gone_c = int(srv.py(f"from nanotag import corrections as CO; print(CO.mapped_event({corr}, {gone})['id'])"))
    ok(s.post(f"{srv.base}/api/qc/events/{gone_c}/delete", json={}), "delete")
    cname = sets_of(srv, s, exp)
    cname = next(k for k, v in cname.items() if v["id"] == corr)
    assert cname == "QC_corrected_nn1", cname
    page = ok(s.get(f"{srv.base}/compare"), "page").text
    boot = json.loads(re.search(r"window\.NANOTAG_CMP = (\{.*?\});</script>", page).group(1).replace("<\\/", "</"))
    b1 = next(x for x in boot["sets"] if x["id"] == nn1)
    assert b1["corrected_id"] == corr and not b1["qc"] and next(x for x in boot["sets"] if x["id"] == corr)["qc_of"] == nn1
    d = ok(s.get(f"{api}/sets", params={"ref": nn1, "sets": corr}), "nn1 vs corrected").json()
    q = d["sets"][0]
    assert d["ref"]["n"] == n and q["matched"] == n - 1 and q["missing"] == 1, q
    o2 = q["landmarks"][1]
    assert o2["changed"] == 2 and o2["hist"][9] == 2 and all(l["changed"] == 0 for k, l in enumerate(q["landmarks"]) if k != 1), q["landmarks"]
    assert d["rows"][0]["cells"] == [None] and d["rows"][0]["ref"]["id"] == gone
    assert {r["ref"]["id"] for r in d["rows"][1:3]} == set(moved), "the moved events come next"
    src = json.loads(srv.py(f"import json; from nanotag import annotations as A; "
                            f"print(json.dumps({{e['id']: e['source_event_id'] for e in A.list_events({corr})}}))"))
    assert all(src[str(r["cells"][0]["id"])] == r["ref"]["id"] for r in d["rows"] if r["cells"][0]), "paired with the event each came from"
    # the corrected set before its own QC edits is nn1 again
    d = ok(s.get(f"{api}/sets", params={"ref": f"{corr}:before", "sets": nn1}), "before").json()
    assert d["ref"]["n"] == n and all(l["changed"] == 0 for l in d["sets"][0]["landmarks"] if l["n"]), d["sets"][0]["landmarks"]
    # the event panel: original and corrected, the signal
    mc = int(srv.py(f"from nanotag import corrections as CO; print(CO.mapped_event({corr}, {moved[0]})['id'])"))
    ev = ok(s.get(f"{api}/event", params={"specs": f"{nn1},{corr}", "ids": f"{moved[0]},{mc}"}), "event").json()
    b4, now = ev["events"]
    assert abs((now["times"]["event_plateau"] - b4["times"]["event_plateau"]) - 0.012) < 1e-6 and ev["trace"]["channels"], ev["events"]
    tr = ok(s.get(f"{api}/trace", params={"rec": ev["rec"], "t0": b4["times"]["event_start"] - 0.05,
                                          "t1": b4["times"]["event_end"] + 0.05}), "trace").json()["trace"]
    assert len(tr["channels"]) == 3 and len(tr["channels"][0]["t"]) > 100
    # CSV
    x = ok(s.get(f"{api}/sets.csv", params={"ref": nn1, "sets": f"{corr},{nn2}"}), "csv")
    import pandas as pd
    df = pd.read_csv(io.BytesIO(x.content))
    col = "O2 [QC_corrected_nn1] - ref (ms)"
    assert len(df) == n and col in df.columns and "found [nn2]" in df.columns, list(df.columns)[:8]
    assert (df[col].abs() > 11).sum() == 2
    # access: a restricted experiment's set is not shown to someone without access
    srv.py("from nanotag import auth; auth.add_user('cid', 'Cid-pass-2026!!', enforce_policy=False)")
    srv.py(f"from nanotag.db import db\nwith db() as con: con.execute('UPDATE experiments SET restricted=1 WHERE id={hexp}')")
    u = srv.session("cid", "Cid-pass-2026!!")
    assert u.get(f"{api}/sets", params={"ref": hand, "sets": nn1}).status_code == 404
    assert hand not in [x["id"] for x in json.loads(re.search(r"window\.NANOTAG_CMP = (\{.*?\});</script>",
                        u.get(f"{srv.base}/compare").text).group(1).replace("<\\/", "</"))["sets"]]
    srv.py(f"from nanotag.db import db\nwith db() as con: con.execute('UPDATE experiments SET restricted=0 WHERE id={hexp}')")
    print(f"  sets: NN1 vs NN2 ({n} matched), a set vs itself (all 0), the window set as reference, a set in another experiment "
          "(matched by file name), nn1 vs QC_corrected_nn1 (paired by origin; 2 moved O2 by 12 ms, 1 deleted listed first), "
          "the corrected set before its QC edits = nn1, event panel and trace, CSV, restricted experiments hidden")
    return corr


def check_runs(srv, s, exp, nn1, nn2):
    base = {"alpha": "0.9", "max_k": "3", "n_boot": "5", "impute": "1", "include_review": "1",
            "features": ["duration", "OSC", "entry_spike", "exit_spike"]}
    for name, sid in (("run nn1", nn1), ("run nn2", nn2)):
        ok(s.post(f"{srv.base}/experiments/{exp}/cluster", data=dict(base, name=name, set_ids=[sid])), name)
        srv.wait_jobs(s, exp, timeout=900)
    runs = {r["name"]: r for r in s.get(f"{srv.base}/api/experiments/{exp}").json()["cluster_runs"]}
    a, b = runs["run nn1"], runs["run nn2"]
    assert a["status"] == b["status"] == "done"
    api = f"{srv.base}/api/compare/runs"
    d = ok(s.get(api, params={"a": a["id"], "b": a["id"]}), "self").json()
    assert d["ari"] == 1.0 and d["agree"] == 100.0 and d["same_events"] and d["paired"] == a["n_events"]
    d = ok(s.get(api, params={"a": a["id"], "b": b["id"]}), "runs").json()
    tab = d["table"]
    assert len(tab) == a["final_k"] and len(tab[0]) == b["final_k"] and not d["same_events"]
    assert sum(map(sum, tab)) == d["paired"] and d["paired"] + sum(d["only_a"]) == a["n_events"] \
        and d["paired"] + sum(d["only_b"]) == b["n_events"], (d["paired"], d["only_a"], d["only_b"])
    assert -1 <= d["ari"] <= 1 and 0 < d["agree"] <= 100 and len(d["assign"]) == min(a["final_k"], b["final_k"])
    assert d["a"]["medians"]["clusters"] and len(d["a"]["display"]) == a["final_k"]
    # the biggest cell: its events, and the annotation comparison limited to them
    i, j = max(((i, j) for i in range(len(tab)) for j in range(len(tab[0]))), key=lambda p: tab[p[0]][p[1]])
    c = ok(s.get(f"{api}/cell", params={"a": a["id"], "b": b["id"], "ka": a["final_k"], "kb": b["final_k"], "ca": i, "cb": j}),
           "cell").json()
    assert c["n"] == tab[i][j] and all(e["set_a"] == nn1 and e["set_b"] == nn2 for e in c["events"])
    cell = f"{a['id']}:{b['id']}:{a['final_k']}:{b['final_k']}:{i}:{j}"
    d2 = ok(s.get(f"{srv.base}/api/compare/sets", params={"ref": nn1, "sets": nn2, "cell": cell}), "cell sets").json()
    assert d2["ref"]["n"] == tab[i][j] and {r["ref"]["id"] for r in d2["rows"]} == {e["a"] for e in c["events"]}
    # someone without access to the experiment can't compare its runs
    srv.py(f"from nanotag.db import db\nwith db() as con: con.execute('UPDATE experiments SET restricted=1 WHERE id={exp}')")
    u = srv.session("cid", "Cid-pass-2026!!")
    assert u.get(api, params={"a": a["id"], "b": b["id"]}).status_code == 404
    srv.py(f"from nanotag.db import db\nwith db() as con: con.execute('UPDATE experiments SET restricted=0 WHERE id={exp}')")
    print(f"  runs: a run against itself (ARI 1, 100 %), NN1 vs NN2 runs ({d['paired']} paired, ARI {d['ari']}, {d['agree']} % "
          f"corresponding), cross table sums, a cell's {c['n']} events and the landmark comparison of just those, access")
    return a, b, cell


PRINT_STYLE = """([sel, prop]) => { const e = document.querySelector(sel); return e ? getComputedStyle(e)[prop] : null; }"""


def check_pdf(pg, srv, nn1, nn2, a, b, keep, corr):
    """Save as PDF in both modes: the print copy, its colors in print media, and a real PDF from it."""
    import subprocess
    pg.evaluate("window.__printed = 0; window.print = () => { window.__printed++; }; 0")
    out = []
    # ---- annotation sets
    pg.goto(f"{srv.base}/compare?mode=sets&ref={nn1}&sets={corr},{nn2}", referer=srv.base + "/experiments")
    pg.wait_for_function("window.__nanotagCMP.event() && window.__nanotagCMP.event()[0]", timeout=60000)
    pg.evaluate("window.__printed = 0; window.print = () => { window.__printed++; }; 0")
    assert pg.locator("#c-pdf").is_visible()
    pg.select_option("#c-pdf-n", "all")
    pg.click("#c-pdf")
    pg.wait_for_function("window.__printed >= 1", timeout=20000)
    time.sleep(1.0)
    assert pg.evaluate("window.__printed") == 1, ("printed once", pg.evaluate("window.__printed"))
    box = pg.locator("#cmp-print")
    txt = box.inner_text()
    n = pg.evaluate("window.__nanotagCMP.sets().rows.length")
    assert "Reference:" in txt and "QC_corrected_nn1" in txt and "Differences per point and feature" in txt
    assert f"Events, largest difference first ({n})" in txt and box.locator(".cmp-prows tr[data-k]").count() == n
    assert box.locator("img.cmp-pimg").count() == 1 and pg.evaluate("document.querySelector('#cmp-print img.cmp-pimg').naturalWidth") == 2000
    assert box.locator("svg rect").count() > 20, "the histograms are in it"
    pg.emulate_media(media="print")
    assert pg.evaluate(PRINT_STYLE, ["#cmp-print", "display"]) == "block"
    assert pg.evaluate(PRINT_STYLE, ["#p-sets", "display"]) == "none" and pg.evaluate(PRINT_STYLE, ["aside.side", "display"]) == "none"
    assert pg.evaluate(PRINT_STYLE, ["#cmp-print .chip", "printColorAdjust"]) == "exact"
    assert pg.evaluate(PRINT_STYLE, ["#cmp-print .nf", "color"]) == "rgb(185, 28, 28)"
    chip = pg.evaluate(PRINT_STYLE, ["#cmp-print .cmp-phead .chip", "backgroundColor"])
    assert chip == "rgb(25, 25, 25)", chip
    pdf1 = Path(keep or "/tmp") / "compare_sets.pdf"
    pg.pdf(path=str(pdf1), landscape=True, print_background=False, prefer_css_page_size=True)
    out.append(pdf1)
    pg.emulate_media(media="screen")
    # ---- clustering runs
    pg.goto(f"{srv.base}/compare?mode=runs&a={a['id']}&b={b['id']}", referer=srv.base + "/experiments")
    pg.wait_for_selector("#cmp-sankey .main-svg", timeout=60000)
    pg.evaluate("window.__printed = 0; window.print = () => { window.__printed++; }; 0")
    pg.locator(".heat td.c").first.click()
    pg.wait_for_function("/events/.test(document.getElementById('r-cell').textContent)", timeout=20000)
    pg.click("#r-pdf")
    pg.wait_for_function("window.__printed >= 1", timeout=20000)
    time.sleep(1.0)
    assert pg.evaluate("window.__printed") == 1, ("printed once", pg.evaluate("window.__printed"))
    txt = box.inner_text()
    assert "Run A:" in txt and "Events per cluster pair" in txt and "Cluster medians" in txt and "Adjusted Rand index" in txt
    assert pg.evaluate("document.querySelector('#cmp-print img.cmp-pimg').naturalWidth") == 2000, "the Sankey picture"
    pg.emulate_media(media="print")
    shaded = pg.evaluate("""Array.from(document.querySelectorAll('#cmp-print table.heat td.c')).map(td => getComputedStyle(td).backgroundColor)""")
    assert len(set(shaded)) >= 2 and any(c != "rgb(255, 255, 255)" for c in shaded), shaded
    assert pg.evaluate(PRINT_STYLE, ["#cmp-print table.heat td.c", "printColorAdjust"]) == "exact"
    assert pg.evaluate(PRINT_STYLE, ["#cmp-print table.heat td[data-corr]", "outlineStyle"]) == "solid", "corresponding pairs outlined"
    pdf2 = Path(keep or "/tmp") / "compare_runs.pdf"
    pg.pdf(path=str(pdf2), landscape=True, print_background=False, prefer_css_page_size=True)
    out.append(pdf2)
    pg.emulate_media(media="screen")
    # the PDFs carry the colors even with "background graphics" off (print_background=False)
    for f in out:
        info = subprocess.run(["pdfinfo", str(f)], capture_output=True, text=True).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        w, h = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info).groups())
        assert pages >= 1 and w > h, info
        png = f.with_suffix("")
        subprocess.run(["pdftoppm", "-r", "60", "-png", "-f", "1", "-l", "1", str(f), str(png)], check=True)
    return out


def check_browser(srv, exp, nn1, nn2, a, b, cell, chromium, keep=None, corr=None):
    from playwright.sync_api import sync_playwright
    errors, missing = [], []
    with sync_playwright() as p:
        br = p.chromium.launch(**({"executable_path": chromium} if chromium else {}))
        pg = br.new_page(viewport={"width": 1500, "height": 1000})
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("response", lambda r: missing.append(r.url) if r.status >= 400 and "favicon" not in r.url else None)
        pg.goto(srv.base + "/login")
        pg.fill("input[name=username]", "admin"); pg.fill("input[name=password]", "admin2025!!")
        pg.click("button[type=submit]")
        pg.wait_for_url("**/experiments")
        # from the experiment's sidebar
        pg.goto(f"{srv.base}/experiments/{exp}", referer=srv.base + "/experiments")
        pg.click(".sidetools >> text=⚖ Compare outputs")
        pg.wait_for_selector("#c-ref")
        # What changed in QC
        pg.click(f"#c-sets a[data-qc='{nn1}']")
        pg.wait_for_function("window.__nanotagCMP.event()", timeout=60000)
        d = pg.evaluate("window.__nanotagCMP.sets()")
        assert d["ref"]["spec"] == str(nn1) and d["sets"][0]["spec"] == str(corr), "the set against its QC corrections"
        assert "not found" in pg.locator("#c-rows tr[data-k='0']").inner_text()
        time.sleep(0.5)
        drawn = """(() => { const c = document.getElementById('c-cv'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                   let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] < 200) n++; return n; })()"""
        pg.keyboard.press("ArrowDown")
        pg.wait_for_function("window.__nanotagCMP.row() === 1 && window.__nanotagCMP.event() && window.__nanotagCMP.event()[1]", timeout=20000)
        time.sleep(0.5)
        assert pg.evaluate(drawn) > 2000, "the event plot is drawn"
        assert pg.locator("#c-times").inner_text().count("O2") == 1
        assert "?mode=sets" in pg.url and f"ref={nn1}&sets={corr}" in pg.url
        # an address with sets opens straight on them
        pg.goto(f"{srv.base}/compare?mode=sets&ref={nn1}&sets={nn2}", referer=srv.base + "/experiments")
        pg.wait_for_function("window.__nanotagCMP.event()", timeout=60000)
        assert pg.locator(".cmp-blocks table").count() == 2
        # clustering runs: cross table, a cell, the Sankey
        pg.goto(f"{srv.base}/compare?mode=runs&a={a['id']}&b={b['id']}", referer=srv.base + "/experiments")
        pg.wait_for_function("window.__nanotagCMP.runs()", timeout=60000)
        pg.wait_for_selector("#cmp-sankey .main-svg", timeout=30000)
        pg.locator(".heat td.c").first.click()
        pg.wait_for_function("/events/.test(document.getElementById('r-cell').textContent)", timeout=20000)
        link = pg.locator("#r-cell a.btn")
        if link.count():
            href = link.get_attribute("href")
            assert "mode=sets" in href and "cell=" in href, href
        try:
            pdfs = check_pdf(pg, srv, nn1, nn2, a, b, keep, corr)
        except Exception:
            print("browser errors:", errors)
            print("pdfSets:", pg.evaluate("window.__nanotagCMP.pdfSets().then(() => 'ok ' + window.__printed, e => String(e && e.stack || e))"))
            raise
        assert not errors, "browser errors:\n" + "\n".join(errors)
        assert not missing, f"failed requests: {missing}"
        br.close()
    print("  [browser] sidebar link, What changed in QC (deleted event first, plot drawn, ↓ steps), opening from an address, "
          "runs: cross table, a cell's events with a link to their landmarks, Sankey; no errors, no failed requests")
    print("  [browser] Save as PDF, both modes: print copy with tables, event and Sankey pictures; only it prints; heat-map "
          "shades, chips and red text keep their colors in print; landscape PDFs made: " + ", ".join(p.name for p in pdfs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromium", default=None)
    ap.add_argument("--keep-pdf", default=None, help="folder to keep the two PDFs and their first pages as PNG")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="nanotag_cmp_"))
    srv = R.Server("cmp", PORT).start()
    try:
        exp, recs, sid, n_total = B.build(srv, tmp)
        s = srv.session()
        nn1, nn2, hand, hexp = setup(srv, s, tmp, exp, sid)
        corr = check_sets(srv, s, exp, sid, nn1, nn2, hand, hexp)
        a, b, cell = check_runs(srv, s, exp, nn1, nn2)
        check_browser(srv, exp, nn1, nn2, a, b, cell, args.chromium, args.keep_pdf, corr)
        print("\nCOMPARE TEST PASSED")
    finally:
        srv.stop()
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
