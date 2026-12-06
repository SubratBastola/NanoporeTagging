"""Tests for the 0.1.16 changes (clustering report), on a throw-away server with synthetic data.

    python tests/report_test.py [--chromium /path/to/chrome]      (from the source/release folder, inside the venv)

  1. Slow connections: pages / JSON / scripts are gzip-compressed, binary downloads are not; a report loads
     the server's own copy of plotly.js (kept by the browser) instead of the 4.8 MB copy inside the file.
  2. Cluster names with several lines (\\n, ✎²) and cluster colors (per K, palette, reset), schema v4.
  3. The clusters at every K: saved by new runs, recovered exactly for older runs; Explore-other-K data.
  4. A full report at a chosen K, with its ZIP and labels CSV.
  5. In a real browser (skipped without Playwright): two pencils per cluster, names and colors drawn in
     the tables and plots, the Explore tab's axis choices and size, the 3D plots rotating after many
     renames (also on the right part of the Explore plot), the print snapshot of the 3D Explorer.
"""
import argparse
import io
import json
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import browser_test as B  # noqa: E402
import release_test as R  # noqa: E402

PORT = 8171
ok = R.ok


def setup(srv, tmp):
    exp, recs, sid, n_total = B.build(srv, tmp)
    s = srv.session()
    page = s.get(f"{srv.base}/experiments/{exp}").text
    m = re.search(r'name="model_id"[^>]*>\s*<option value="(\d+)"', page)
    ok(s.post(f"{srv.base}/experiments/{exp}/nn", data={"source_set_id": sid, "model_id": m.group(1) if m else "1",
                                                       "out_name": "NN run"}), "nn")
    srv.wait_jobs(s, exp, timeout=900)
    nn = next(x["id"] for x in s.get(f"{srv.base}/api/experiments/{exp}").json()["sets"] if x["name"] == "NN run")
    ok(s.post(f"{srv.base}/experiments/{exp}/cluster",
              data={"name": "report test", "set_ids": [nn], "alpha": "0.9", "max_k": "5", "n_boot": "8", "impute": "1",
                    "features": ["duration", "OSC", "entry_spike", "exit_spike"]}), "cluster")
    srv.wait_jobs(s, exp, timeout=900)
    run = s.get(f"{srv.base}/api/experiments/{exp}").json()["cluster_runs"][-1]
    assert run["status"] == "done" and run["final_k"] >= 2, run
    return s, exp, run


def check_server(srv, s, exp, run):
    rid, fk = run["id"], run["final_k"]
    base = srv.base
    out_dir = srv.data / "jobs" / f"cluster_run_{rid}"

    # ---- 1. compression and the shared plotly.js
    r = ok(s.get(f"{base}/cluster/{rid}/report"), "report")
    assert r.headers.get("Content-Encoding") == "gzip", r.headers
    disk = (out_dir / "cluster_report.html").read_text()
    assert "plotly.js v" in disk and "nanotag" not in disk.lower(), "the report file on disk must stay as written"
    m = re.search(r'<script src="(/report-assets/plotly-[\d.]+\.min\.js)"></script>', r.text)
    assert m and "* plotly.js v" not in r.text, "the report should load the server's plotly.js"
    assert len(r.text) < len(disk) - 4_000_000, (len(r.text), len(disk))
    a = ok(s.get(base + m.group(1)), "plotly asset")
    assert a.headers.get("Content-Encoding") == "gzip" and "immutable" in a.headers.get("Cache-Control", ""), a.headers
    assert s.get(base + "/report-assets/plotly-0.0.1.min.js").status_code == 404
    lay = ok(s.get(f"{base}/tagger/_dash-layout"), "dash layout")
    assert lay.headers.get("Content-Encoding") == "gzip", lay.headers
    z = ok(s.get(f"{base}/cluster/{rid}/download.zip"), "zip")
    assert "Content-Encoding" not in z.headers, z.headers
    rec = s.get(f"{base}/api/experiments/{exp}").json()["recordings"][0]
    abf = s.get(f"{base}/recordings/{rec['id']}/abf", stream=True)
    if abf.status_code == 200:
        assert "Content-Encoding" not in abf.headers, abf.headers
    abf.close()
    print("  gzip on pages/JSON/scripts, not on ZIP/ABF; report loads the cached plotly.js "
          f"({len(disk) // 1000} kB file -> {int(r.headers.get('Content-Length', 0)) // 1000} kB sent)")

    # ---- 2. schema, names, colors
    assert srv.py("from nanotag.db import connect; c = connect(); print(c.execute('PRAGMA user_version').fetchone()[0])") == "4"
    out = srv.py("""
import sqlite3, tempfile, os
from nanotag.db import migrate
p = os.path.join(tempfile.mkdtemp(), 'old.sqlite3')
c = sqlite3.connect(p); migrate(c); c.execute('DROP TABLE cluster_colors'); c.execute('PRAGMA user_version=3'); c.commit()
print(migrate(c), [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE name='cluster_colors'")])""")
    assert out == "4 ['cluster_colors']", out
    api = f"{base}/api/cluster/{rid}"

    def name(k, c, v):
        return ok(s.post(api + "/names", json={"k": k, "cluster": c, "name": v, "view_k": fk}), "name").json()
    d = name(fk, 0, "  Full \\n  Narrow   band \n\n")
    assert d["names"][str(fk)]["0"] == "Full\nNarrow band", d["names"]
    assert "ksel" in d["figs"] and "pairs" in d["figs"] and "sankey" not in d["figs"], sorted(d["figs"])
    d = name(fk, 1, "a\\nb\\nc\\nd\\ne")
    assert d["names"][str(fk)]["1"] == "a\nb\nc\nd", d["names"]
    d = name(fk, 1, "x" * 70 + "\nsecond")
    assert d["names"][str(fk)]["1"] == "x" * 60 + "\nsecond", d["names"]
    d = name(fk, 1, "\nonly a second line")
    assert d["names"][str(fk)]["1"] == "\nonly a second line", d["names"]
    d = name(fk, 1, " \n ")
    assert "1" not in d["names"][str(fk)], d["names"]
    assert s.post(api + "/colors", json={"k": fk, "cluster": 0, "color": "red"}).status_code == 400
    assert s.post(api + "/colors", json={"k": fk, "cluster": fk, "color": "#112233"}).status_code == 400
    d = ok(s.post(api + "/colors", json={"k": fk, "cluster": 0, "color": "#00a6a6", "view_k": fk}), "color").json()
    assert d["colors"] == {str(fk): {"0": "#00A6A6"}}, d["colors"]
    assert {"ksel", "pairs", "sankey"} <= set(d["figs"]) and str(fk) in d["figs"]["pies"], sorted(d["figs"])
    d = ok(s.post(api + "/colors", json={"k": 2, "cluster": 1, "color": "#7f7f7f"}), "color k2").json()
    assert str(2) in d["figs"]["pies"] and d["colors"]["2"] == {"1": "#7F7F7F"}, d
    d = ok(s.post(api + "/colors", json={"k": 2, "reset": True}), "reset").json()
    assert "2" not in d["colors"] and str(fk) in d["colors"], d["colors"]
    rep = s.get(f"{base}/cluster/{rid}/report").text
    boot = json.loads(re.search(r"window\.NANOTAG_REPORT = (\{.*?\});</script>", rep).group(1).replace("<\\/", "</"))
    assert boot["colors"] == {str(fk): {"0": "#00A6A6"}} and boot["figs"].get("sankey"), sorted(boot)
    pal = srv.py("from nanotag.report_views import palette_from; "
                 "print(palette_from(['#AA0000', '#00BB00', '#0000CC'], {'0': '#00BB00'}))")
    assert pal == "['#00BB00', '#AA0000', '#0000CC']", pal      # C1 gives up the color C0 took
    print("  names: \\n lines, 4 x 60 limit, second line alone; colors: per K, validated, reset; schema v4")

    # ---- 3. the clusters at every K
    npz = out_dir / "nanotag_sweep.npz"
    assert npz.exists(), "a new run saves the clusters of every K"
    out = srv.py(f"""
import numpy as np, json
from pathlib import Path
from nanotag.db import db, one
from nanotag import report_views as RV
with db() as con: run = one(con, 'SELECT * FROM cluster_runs WHERE id={rid}')
z = dict(np.load('{npz}')); src = str(z['source'])
Path('{npz}').unlink()
RV._sweeps.clear()
sw = RV.load_sweep(run)
same = all(np.array_equal(sw.labels_by_k[k], z['labels'][i]) for i, k in enumerate(z['ks']))
z2 = np.load('{npz}')
print(json.dumps([src, str(z2['source']), bool(same), sw.ks, [sw.counts(k) for k in sw.ks]]))""")
    src, src2, same, ks, counts = json.loads(out)
    assert src == "run" and src2 == "refit" and same, out
    e = ok(s.get(api + "/explore"), "explore").json()
    assert len(e["X"]["duration"]) == run["n_events"] and sorted(map(int, e["labels"])) == ks, (len(e["X"]["duration"]), ks)
    for k, c in zip(ks, counts):
        assert [e["labels"][str(k)].count(i) for i in range(k)] == c, (k, c)
    print(f"  clusters at every K saved by the run and recovered exactly by refitting (K = {ks[0]}..{ks[-1]})")

    # ---- 4. a report at a chosen K
    ck = next(k for k in ks if k != fk and k >= 2)
    assert s.get(f"{base}/cluster/{rid}/k/{ck}/download.zip").status_code == 404
    assert s.get(f"{base}/cluster/{rid}/report/k/{fk}", allow_redirects=False).status_code == 302
    assert s.get(f"{base}/cluster/{rid}/report/k/{max(ks) + 1}").status_code == 409
    t0 = time.time()
    r = ok(s.get(f"{base}/cluster/{rid}/report/k/{ck}"), "chosen report")
    t_build = time.time() - t0
    assert f"Chosen K = {ck} (the sequential bootstrap LRT recommended K = {fk}" in r.text, "chosen wording"
    assert f"<th class='final'>K={ck} (chosen)</th>" in r.text and f">{ck} (chosen)</option>" in r.text
    assert '"chosen": true' in r.text and "report_names.js" in r.text
    cdir = out_dir / f"chosen_K{ck}"
    pooled = pd.read_csv(cdir / "pooled_cluster_labels.csv")
    assert pooled["cluster"].max() == ck - 1 and len(pooled) == run["n_events"]
    zc = zipfile.ZipFile(io.BytesIO(ok(s.get(f"{base}/cluster/{rid}/k/{ck}/download.zip"), "chosen zip").content))
    assert {"cluster_report.html", "pooled_cluster_labels.csv", "clustering_results.xlsx", "k_breakdown.csv"} <= set(zc.namelist())
    lab = pd.read_csv(io.BytesIO(ok(s.get(f"{base}/cluster/{rid}/k/{ck}/labels.csv"), "chosen labels").content))
    assert len(lab) == run["n_events"] and lab["db_event_id"].notna().all(), lab.head()
    assert sorted(lab["cluster"].unique()) == [f"C{i}" for i in range(ck)]
    # the event matching is right: at the recommended K it reproduces the run's own labels.csv
    own = pd.read_csv(io.BytesIO(ok(s.get(f"{base}/cluster/{rid}/labels.csv"), "labels").content))
    chk = json.loads(srv.py(f"""
from nanotag.db import db, one
from nanotag import report_views as RV
with db() as con: run = one(con, 'SELECT * FROM cluster_runs WHERE id={rid}')
print(RV.chosen_labels_frame(run, RV.load_sweep(run), {fk}).to_json(orient='records'))"""))
    mine = pd.DataFrame(chk)[["db_event_id", "cluster"]].sort_values("db_event_id").reset_index(drop=True)
    theirs = own[["db_event_id", "cluster"]].sort_values("db_event_id").reset_index(drop=True)
    assert mine.astype(str).equals(theirs.astype(str)), (mine.head(), theirs.head())
    page = s.get(f"{base}/experiments/{exp}").text
    assert f"/cluster/{rid}/report/k/{ck}" in page and f"/cluster/{rid}/k/{ck}/labels.csv" in page
    d = ok(s.post(api + "/colors", json={"k": ck, "cluster": 0, "color": "#8B4513", "view_k": ck}), "chosen color").json()
    assert {"ksel", "pairs", "sankey"} <= set(d["figs"]), sorted(d["figs"])
    print(f"  report at chosen K = {ck} (built in {t_build:.1f} s): wording, ZIP, labels CSV matched to the events")
    return ck


def check_browser(srv, run, ck, chromium):
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("  playwright not installed — browser checks skipped")
        return
    rid = run["id"]
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=chromium) if chromium else p.chromium.launch()
        pg = b.new_page(viewport={"width": 1400, "height": 950})
        errors = []
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console.error: {m.text}")
              if m.type == "error" and "favicon" not in m.text and "404" not in m.text else None)
        pg.goto(srv.base + "/login")
        pg.fill("input[name=username]", "oguz")
        pg.fill("input[name=password]", "oguzpass1")
        pg.click("button[type=submit], input[type=submit]")
        pg.goto(f"{srv.base}/cluster/{rid}/report", referer=srv.base + "/experiments")
        pg.wait_for_function("document.getElementById('explorer3d') && document.getElementById('explorer3d')._fullLayout",
                             timeout=60000)
        time.sleep(1.5)
        n_cells = pg.locator("table.kbreak-table td[data-nt-c]").count()
        assert n_cells > 0 and pg.locator("table.kbreak-table button.nt-edit").count() == 2 * n_cells
        cell = "table.kbreak-table td.final"

        def edit(nth, text):
            pg.locator(cell + " button.nt-edit").nth(nth).click()
            inp = pg.locator("input.nt-name-input:not([disabled])")
            inp.fill(text)
            inp.press("Enter")
            pg.wait_for_function("document.querySelectorAll('input.nt-name-input').length == 0", timeout=60000)
        edit(0, "Short\\nfast events")
        edit(3, "line two")                                   # C1's ✎²
        txt = pg.locator(cell).nth(0).inner_text()
        assert "C0 (Short)" in txt and "fast events" in txt, txt
        assert "line two" in pg.locator(cell).nth(1).inner_text()
        leg = pg.evaluate("document.getElementById('explorer3d').data.map(t => t.name)")
        assert leg[0].startswith("C0 (Short)") and "<br>fast events" in leg[0], leg
        pg.locator("#nt-kb-tools button").click()
        pg.locator(".nt-panel .nt-row").nth(1).locator(".nt-chip").nth(11).click()      # C1 -> gray
        pg.wait_for_function("document.getElementById('nt-panel-status') && "
                             "document.getElementById('nt-panel-status').textContent === ''", timeout=60000)
        pg.keyboard.press("Escape")
        col = pg.evaluate("document.getElementById('explorer3d').data[1].marker.color")
        assert col.upper() == "#7F7F7F", col
        print("  [browser] ✎ and ✎² on every cluster; two-line names in the table and 3D legend; color panel")

        # many renames, then the 3D Explorer still rotates (and no hidden plot copies were made)
        for i in range(20):
            edit(0, f"r{i}")

        def rotates(gid, fx):
            gd = pg.locator("#" + gid)
            gd.scroll_into_view_if_needed()
            time.sleep(0.4)
            box = gd.bounding_box()
            cx, cy = box["x"] + box["width"] * fx, box["y"] + box["height"] * 0.55
            g = f"JSON.stringify(document.getElementById('{gid}')._fullLayout.scene._scene.getCamera().eye)"
            c0 = pg.evaluate(g)
            pg.mouse.move(cx, cy)
            pg.mouse.down()
            pg.mouse.move(cx + 180, cy + 30, steps=10)
            pg.mouse.up()
            time.sleep(0.8)
            return c0 != pg.evaluate(g)
        assert rotates("explorer3d", 0.35), "the 3D Explorer does not rotate after renaming"
        print("  [browser] the 3D Explorer still rotates after 20 renames")

        # print snapshot from the live plot
        pg.evaluate("window.dispatchEvent(new Event('beforeprint'))")
        assert pg.evaluate("document.getElementById('nt-print-3d').classList.contains('nt-ready')")
        print("  [browser] print snapshot of the 3D Explorer drawn from the live plot")

        # Explore other K: sized to the page, axis choices, rotation on its right part, report link
        pg.click("#btn-explore")
        pg.wait_for_function("!document.getElementById('nt-ex-x').disabled", timeout=60000)
        pg.wait_for_function("document.getElementById('exploreK3d')._fullLayout.width > 1000", timeout=15000)
        w = pg.evaluate("document.getElementById('exploreK3d')._fullLayout.width")
        pg.select_option("#nt-ex-x", "OSC")
        time.sleep(0.8)
        t = pg.evaluate("document.getElementById('exploreK3d')._fullLayout.scene.xaxis.title.text")
        assert "Optical" in t, t
        tx = pg.evaluate("(() => { const d = document.getElementById('exploreK3d').data.find(t => t.visible !== false);"
                         " return d.text && d.text[0]; })()")
        assert tx and ", row " in tx, tx
        assert rotates("exploreK3d", 0.68), "the Explore plot does not rotate on its right part"
        pg.select_option("#k-select", str(ck))
        time.sleep(0.5)
        href = pg.locator("#nt-report-k").get_attribute("href")
        assert href.endswith(f"/cluster/{rid}/report/k/{ck}"), href
        print(f"  [browser] Explore other K: full width ({w}px), X/Y/Z choices with point details, rotates; "
              f"report link for K = {ck}")
        pg.goto(srv.base + href, referer=f"{srv.base}/cluster/{rid}/report")
        pg.wait_for_function("document.getElementById('nt-chosen-banner')", timeout=60000)
        assert f"chosen K = {ck}" in pg.locator("#nt-chosen-banner").inner_text()
        assert not errors, "browser errors:\n" + "\n".join(errors)
        print("  [browser] chosen-K report opens with its banner; no browser errors")
        b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromium", default=None, help="Chromium/Chrome executable (default: Playwright's)")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="nanotag_rep_"))
    srv = R.Server("rep", PORT).start()
    try:
        s, exp, run = setup(srv, tmp)
        print(f"run {run['id']}: Final K = {run['final_k']}, {run['n_events']} events")
        ck = check_server(srv, s, exp, run)
        check_browser(srv, run, ck, args.chromium)
        # deleting the run removes its names, colors and chosen-K reports
        r = srv.session()
        ok(r.post(f"{srv.base}/cluster/{run['id']}/delete"), "delete run")
        left = srv.py(f"from nanotag.db import connect; c = connect(); print([c.execute(f'SELECT COUNT(*) FROM {{t}} "
                      f"WHERE run_id={run['id']}').fetchone()[0] for t in ('cluster_names', 'cluster_colors')])")
        assert left == "[0, 0]", left
        assert not (srv.data / "jobs" / f"cluster_run_{run['id']}").exists()
        print("  deleting the run removes its names, colors and chosen-K reports")
        print("\nREPORT TEST PASSED")
    finally:
        srv.stop()
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
