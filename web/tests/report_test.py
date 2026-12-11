"""Tests for the 0.1.16 - 0.1.20 changes (clustering report, cluster view), on a throw-away server with synthetic data.

    python tests/report_test.py [--chromium /path/to/chrome]      (from the source/release folder, inside the venv)

  1. Slow connections: pages / JSON / scripts are gzip-compressed, binary downloads are not; a report loads
     the server's own copy of plotly.js (kept by the browser) instead of the 4.8 MB copy inside the file.
  2. Cluster names with several lines (\\n, ✎²) and cluster colors (per K, palette, reset), schema v4.
  3. The clusters at every K: saved by new runs, recovered exactly for older runs; Explore-other-K data.
  4. A full report at a chosen K, with its ZIP and labels CSV.
  5. The event behind a point of a 3D plot (0.1.17): its run values, the signal around it, its status
     (edited / deleted after the run); the read-only cluster view (/cluster-view/) and its callbacks;
     the cached previews of every event (0.1.18): browser-cacheable, remade when an event changes.
  6. In a real browser (skipped without Playwright): two pencils per cluster, names and colors drawn in
     the tables and plots, the Explore tab's axis choices and size, the 3D plots rotating after many
     renames (also on the right part of the Explore plot), the print snapshot of the 3D Explorer; the
     event panel (hover, click, radar, ◀ ▶, View in Tagger) and the cluster view (bands in the cluster colors,
     legend, cluster column, filter, greyed edit controls); 0.1.18: tooltips = the axis values, a rotation
     that starts on a point does not keep it (a click does, and rotation goes on), previews from the cache,
     larger title and sample name, the cluster view's ‹ › through the selected event's cluster.
  7. 0.1.19: the report as one HTML file for customers (also inside both ZIPs), opened from disk with no
     server: names, colors, 3D plots, Explore other K, event previews, radar; nothing that edits, no user
     names, no server addresses. The cluster view draws landmark markers only when few events are in view.
  8. 0.1.20: Live preview beside each 3D plot, the tip under the plot, the radar legend names the cluster;
     Cluster median properties (overlay radar, per cluster median radar, median values, most typical event)
     at the report's K and at the K chosen in Explore other K, hidden and left out of PDF / HTML when unticked.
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
    assert srv.py("from nanotag.db import connect; c = connect(); print(c.execute('PRAGMA user_version').fetchone()[0])") == "8"
    out = srv.py("""
import sqlite3, tempfile, os
from nanotag.db import migrate
p = os.path.join(tempfile.mkdtemp(), 'old.sqlite3')
c = sqlite3.connect(p); migrate(c); c.execute('DROP TABLE cluster_colors'); c.execute('PRAGMA user_version=3'); c.commit()
print(migrate(c), [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE name='cluster_colors'")])""")
    assert out == "8 ['cluster_colors']", out
    out = srv.py("""
import sqlite3, tempfile, os
from nanotag.db import migrate
p = os.path.join(tempfile.mkdtemp(), 'v4.sqlite3')
c = sqlite3.connect(p); migrate(c)
for col in ('suppressed', 'suppress_reason', 'marked', 'mark_note', 'reviewed_by', 'reviewed_at'):
    c.execute(f'ALTER TABLE events DROP COLUMN {col}')
c.execute('PRAGMA user_version=4'); c.commit()
print(migrate(c), sorted(r[1] for r in c.execute('PRAGMA table_info(events)') if r[1] in
      ('suppressed', 'suppress_reason', 'marked', 'mark_note', 'reviewed_by', 'reviewed_at')))""")
    assert out == "8 ['mark_note', 'marked', 'reviewed_at', 'reviewed_by', 'suppress_reason', 'suppressed']", out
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
    check_points(srv, s, run)
    check_medians(srv, s, run, ck)
    check_export(srv, s, run, ck)
    check_landmarks(srv, run)
    return ck


def check_medians(srv, s, run, ck):
    """0.1.20: Cluster median properties at the report's K and at another K."""
    base, rid, fk = srv.base, run["id"], run["final_k"]
    labels = pd.read_csv(srv.data / "jobs" / f"cluster_run_{rid}" / "pooled_cluster_labels.csv")
    for k in (fk, ck):
        d = ok(s.get(f"{base}/api/cluster/{rid}/medians", params={"k": k}), "medians").json()
        assert d["k"] == k and len(d["clusters"]) == k and sum(c["n"] for c in d["clusters"]) == run["n_events"] == d["n"]
        members = sorted(i for c in d["clusters"] for i in c["members"])
        assert members == list(range(d["n"])) and all(len(c["members"]) == c["n"] for c in d["clusters"])
        F = len(d["features"])
        for c in d["clusters"]:
            assert len(c["rank"]) == len(c["value"]) == F and all(v is None or 0 <= v <= 1 for v in c["rank"]), c["rank"]
            if c["n"] == 0:
                continue
            ex = c["example"]
            assert ex and len(ex["trace"]["channels"]) == 3 and set(ex["event"]) == {"event_no", "file_name"}, ex and ex.keys()
            if k == fk:                                   # the example belongs to its cluster
                assert int(labels["cluster"].iloc[ex["i"]]) == c["c"], (c["c"], ex["i"])
                vals = labels[labels["cluster"] == c["c"]][d["features"]].median()
                assert all(abs(float(vals.iloc[j]) - c["value"][j]) <= 1e-3 * max(1.0, abs(float(vals.iloc[j])))
                           for j in range(F) if c["value"][j] is not None), (vals.tolist(), c["value"])
    assert s.get(f"{base}/api/cluster/{rid}/medians", params={"k": 99}).status_code == 404
    assert s.get(f"{base}/api/cluster/{rid}/medians", params={"k": "x"}).status_code == 400
    print(f"  cluster median properties at K = {fk} and K = {ck}: sizes, median ranks and values, "
          "a typical example from each cluster")


def check_export(srv, s, run, ck):
    """0.1.19: Download HTML (report K and chosen K) and the same file inside the ZIPs."""
    import base64
    import gzip
    base, rid, fk = srv.base, run["id"], run["final_k"]
    r = ok(s.get(f"{base}/cluster/{rid}/report/export.html"), "export")
    assert r.headers["Content-Disposition"].startswith("attachment;") and f'_report_K{fk}.html"' in r.headers["Content-Disposition"]
    doc = r.text
    assert "* plotly.js v" in doc and "/report-assets/" not in doc, "plotly.js must be inside the file"
    assert 'src="/' not in doc and "href=\"/" not in doc, "no server addresses"
    boot = json.loads(re.search(r"window\.NANOTAG_REPORT = (\{.*?\});</script>", doc).group(1).replace("<\\/", "</"))
    assert boot["export"] is True and boot["run_id"] is None and boot["urls"] == {} and boot["final_k"] == fk
    assert boot["names"][str(fk)]["0"] == "Full\nNarrow band" and boot["colors"][str(fk)]["0"] == "#00A6A6", boot["names"]
    data = boot["data"]
    assert data["explore"] and str(ck) in data["explore"]["labels"], "Explore other K data"
    assert data["medians"] and {str(fk), str(ck)} <= set(data["medians"]), "Cluster median properties at every K"
    off = ok(s.get(f"{base}/cluster/{rid}/report/export.html", params={"medians": "0"}), "export without medians")
    b0 = json.loads(re.search(r"window\.NANOTAG_REPORT = (\{.*?\});</script>", off.text).group(1).replace("<\\/", "</"))
    assert b0["data"]["medians"] is None and b0["data"]["previews"], "medians=0 leaves out only the medians"
    items = json.loads(gzip.decompress(base64.b64decode(data["previews"])))
    assert len(items) == run["n_events"] == data["manifest"]["n"], (len(items), run["n_events"])
    assert sum(1 for it in items if it["trace"]) >= run["n_events"] - 2
    assert all(set(it["event"]) <= {"event_no", "file_name"} for it in items if it["event"]), items[0]["event"]
    users = srv.py("from nanotag.db import connect; c = connect(); print('|'.join(r[0] for r in c.execute('SELECT username FROM users')))")
    i0, i1 = doc.find("* plotly.js v"), doc.find("</script>", doc.find("* plotly.js v"))
    outside = doc[:i0] + doc[i1:]
    for u in users.split("|"):
        assert not re.search(r"\b%s\b" % re.escape(u), outside), f"user name {u!r} in the export"
    again = ok(s.get(f"{base}/cluster/{rid}/report/export.html"), "export again")
    assert again.content == r.content
    rc = ok(s.get(f"{base}/cluster/{rid}/report/k/{ck}/export.html"), "chosen export")
    assert f'_report_K{ck}-chosen.html"' in rc.headers["Content-Disposition"]
    bc = json.loads(re.search(r"window\.NANOTAG_REPORT = (\{.*?\});</script>", rc.text).group(1).replace("<\\/", "</"))
    assert bc["chosen"] and bc["final_k"] == ck and bc["data"]["manifest"]["vk"] == ck
    assert s.get(f"{base}/cluster/{rid}/report/k/{fk}/export.html", allow_redirects=False).status_code == 302
    z = zipfile.ZipFile(io.BytesIO(ok(s.get(f"{base}/cluster/{rid}/download.zip"), "zip").content))
    names = z.namelist()
    assert any(n.endswith(f"_report_K{fk}.html") for n in names) and not any("nanotag_previews" in n for n in names), names
    zc = zipfile.ZipFile(io.BytesIO(ok(s.get(f"{base}/cluster/{rid}/k/{ck}/download.zip"), "chosen zip").content))
    assert any(n.endswith(f"_report_K{ck}-chosen.html") for n in zc.namelist()), zc.namelist()
    exp_dir = srv.data / "export_check"
    exp_dir.mkdir(exist_ok=True)
    (exp_dir / "report.html").write_bytes(r.content)
    (exp_dir / "report_chosen.html").write_bytes(rc.content)
    print(f"  Download HTML: one file ({len(r.content) // 1000} kB, previews of {len(items)} events inside), "
          "no user names or server addresses; chosen K too; in both ZIPs (without the preview cache)")


def check_landmarks(srv, run):
    """0.1.19: the cluster view leaves out landmark markers while many events are in view."""
    out = json.loads(srv.py(f"""
import json
from nanotag import tagger as T, annotations as A
from nanotag.db import db, one
with db() as con:
    e = one(con, "SELECT e.set_id, e.recording_id FROM cluster_labels l JOIN events e ON e.id=l.event_id WHERE l.run_id={run['id']} LIMIT 1")
    rec = one(con, "SELECT * FROM recordings WHERE id=?", (e['recording_id'],))
roles = {{'opt': rec['role_opt'], 'optref': rec['role_optref'], 'elec': rec['role_elec']}}
ctx = {{'rec_id': rec['id'], 'set_id': e['set_id'], 'exp_id': rec['experiment_id'], 'editable': False,
        'roles': roles, 'channels': []}}
res = {{}}
segs = T.segments(ctx, ['on'])
evs = T.view_events(ctx, segs, ['on'], A.list_events(e['set_id']))
tot = T.total_of(segs)
for name, lim, win in (('editing', None, (0, tot)), ('few', 10 ** 6, (0, tot)), ('many', 5, (0, tot)),
                       ('zoomed', 5, (T._ev_span(evs[0])[0] - 0.1, T._ev_span(evs[0])[1] + 0.1))):
    fig, _ = T.build_figure(ctx, segs, evs, win, {{}}, None, list(roles.values()), 'zoom', None, False, None, False, 2000,
                            allf=True, clusters={{}}, lm_limit=lim)
    marks = sum(len(t.x) for t in fig.data if t.type == 'scatter' and t.mode and 'markers' in t.mode)
    res[name] = [marks, 'landmarks hidden' in fig.layout.xaxis.title.text]
print(json.dumps(res))"""))
    assert out["editing"][0] > 0 and not out["editing"][1], out
    assert out["few"][0] == out["editing"][0] and not out["few"][1], out        # few events in view: as before
    assert out["many"] == [0, True], out
    assert 0 < out["zoomed"][0] < out["editing"][0] and not out["zoomed"][1], out
    print(f"  cluster view: landmark markers only near the window, none (with a note) while many events are in view; "
          f"without the limit the figure is unchanged")


def check_points(srv, s, run):
    """0.1.17: the event behind a 3D point, and the cluster view's server side."""
    base, rid, fk = srv.base, run["id"], run["final_k"]
    labels = pd.read_csv(io.BytesIO(ok(s.get(f"{base}/cluster/{rid}/labels.csv"), "labels").content))
    by_id = dict(zip(labels["db_event_id"], labels["cluster"]))
    seen = 0
    for c in range(fk):
        for j in (0, 1):
            r = s.get(f"{base}/api/cluster/{rid}/point", params={"k": fk, "c": c, "j": j})
            if r.status_code == 404:
                continue
            d = ok(r, "point").json()
            assert d["cluster"] == c and d["status"] == "ok" and d["event"], d
            assert by_id[d["event"]["id"]] == f"C{c}", (c, j, d["event"])       # the point is that cluster's event
            assert len(d["trace"]["channels"]) == 3 and all(len(ch["t"]) > 10 for ch in d["trace"]["channels"])
            assert {m["label"] for ch in d["trace"]["channels"] for m in ch["marks"]} >= {"O1", "O3", "E1", "E4"}
            assert d["viewer"] == f"/cluster-view/?run={rid}&k={fk}&ev={d['event']['id']}&vk={fk}", d["viewer"]
            rd = d["radar"]
            assert sorted(rd["features"]) == sorted(d["features"]) and len(rd["event"]) == len(rd["cluster_median"]) == len(rd["features"])
            assert all(v is None or 0 <= v <= 1 for v in rd["event"] + rd["cluster_median"]), rd
            seen += 1
    assert seen >= fk, seen
    assert s.get(f"{base}/api/cluster/{rid}/point", params={"k": fk, "c": 0, "j": 10 ** 6}).status_code == 404
    assert s.get(f"{base}/api/cluster/{rid}/point", params={"k": "x", "c": 0, "j": 0}).status_code == 400
    # cached previews (0.1.18): manifest, one gzipped file per 100 events, kept by the browser
    man = ok(s.get(f"{base}/api/cluster/{rid}/previews", params={"vk": fk}), "previews").json()
    assert man["n"] == run["n_events"] and len(man["labels_vk"]) == man["n"] and len(man["ranks"]) == man["n"], man.keys()
    part = ok(s.get(f"{base}/api/cluster/{rid}/previews/{man['stamp']}/0"), "preview part")
    assert part.headers.get("Content-Encoding") == "gzip" and "immutable" in part.headers.get("Cache-Control", "")
    items = part.json()["items"]
    assert len(items) == min(man["n"], man["part_size"]) and items[0]["i"] == 0
    tr0 = items[0]["trace"]["channels"]
    assert len(tr0) == 3 and all(len(c["q"]) > 10 and max(c["q"]) <= 999 for c in tr0), [len(c["q"]) for c in tr0]
    assert s.get(f"{base}/api/cluster/{rid}/previews/abcdef012345/0").status_code == 404
    pt = ok(s.get(f"{base}/api/cluster/{rid}/point", params={"k": fk, "c": 0, "j": 0}), "p").json()
    i0 = [i for i, x in enumerate(man["labels_vk"]) if x == 0][0]
    pv = next((x for x in items if x["i"] == i0), None)
    if pv:
        assert pv["event"]["id"] == pt["event"]["id"] and pv["features"] == pt["features"], (pv["event"], pt["event"])
    # an event edited after the run, and one deleted after it
    d0 = ok(s.get(f"{base}/api/cluster/{rid}/point", params={"k": fk, "c": 0, "j": 0}), "p0").json()
    d1 = ok(s.get(f"{base}/api/cluster/{rid}/point", params={"k": fk, "c": 0, "j": 1}), "p1").json()
    srv.py(f"""
from nanotag import annotations as A
e = A.get_event({d0['event']['id']}); A.update_event(e['id'], {{'notes': 'edited after the run'}}, e['version'], 'oguz')
A.delete_events([{d1['event']['id']}], 'oguz')""")
    e0 = ok(s.get(f"{base}/api/cluster/{rid}/point", params={"k": fk, "c": 0, "j": 0}), "p0b").json()
    man2 = ok(s.get(f"{base}/api/cluster/{rid}/previews", params={"vk": fk}), "previews 2").json()
    assert man2["stamp"] != man["stamp"], "an edit must give the previews a new address"
    assert s.get(f"{base}/api/cluster/{rid}/previews/{man['stamp']}/0").status_code == 404
    e1 = ok(s.get(f"{base}/api/cluster/{rid}/point", params={"k": fk, "c": 0, "j": 1}), "p1b").json()
    assert e0["status"] == "changed" and e0["trace"], e0["status"]
    assert e1["status"] == "deleted" and e1["trace"] is None and "viewer" not in e1, e1["status"]
    srv.py(f"""
from nanotag.db import db, tx
with db() as con, tx(con): con.execute('UPDATE events SET deleted=0 WHERE id={d1['event']['id']}')""")
    # another K, through the clusters of every K
    k2 = 2 if fk != 2 else 3
    d = ok(s.get(f"{base}/api/cluster/{rid}/point", params={"k": k2, "c": 1, "j": 0}), "point other K").json()
    assert d["k"] == k2 and d["cluster"] == 1 and d["event"], d
    # cluster view: the page, and no callback that saves anything (the editing Tagger keeps all of its own)
    ok(s.get(f"{base}/cluster-view/", params={"run": rid, "k": fk, "ev": d0["event"]["id"], "vk": fk}), "cluster view")
    dv = ok(s.get(f"{base}/cluster-view/_dash-dependencies"), "viewer deps").json()
    dt = ok(s.get(f"{base}/tagger/_dash-dependencies"), "tagger deps").json()
    ins_v = {i["id"] + "." + i["property"] for cb in dv for i in cb["inputs"]}
    ins_t = {i["id"] + "." + i["property"] for cb in dt for i in cb["inputs"]}
    for w in ("del-row.n_clicks", "save-roles.n_clicks", "graph.clickData", "table.data_timestamp"):
        assert w in ins_t and w not in ins_v, w
    assert {"cl.data", "cl-show.value", "cl-only.value"} <= ins_v
    assert not {"cl.data", "cl-show.value", "cl-only.value"} & ins_t
    info = json.loads(srv.py(f"""
import json
from flask_login import login_user
from nanotag.web import create_app
from nanotag import auth, cluster_view as CV
app = create_app()
with app.test_request_context():
    login_user(auth.User(auth.get_user_row('oguz')))
    d = CV.info({rid}, {fk}, {fk})
print(json.dumps(dict(k=d['k'], colors=d['colors'], report=d['report'], n=len(d['labels']))))"""))
    assert info["n"] == run["n_events"] and info["colors"][0] == "#00A6A6" and info["report"] == f"/cluster/{rid}/report", info
    print(f"  points of the 3D plots -> their events ({seen} checked), edited/deleted after the run flagged; "
          "cluster view has no saving callbacks")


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
        # the plot fills its column (beside the event panel); drawn while hidden it was 700 px
        pg.wait_for_function("(() => { const g = document.getElementById('exploreK3d'); "
                             "return g._fullLayout.width > 0.95 * g.parentNode.clientWidth && "
                             "g.parentNode.clientWidth > 750; })()", timeout=15000)
        w = pg.evaluate("document.getElementById('exploreK3d')._fullLayout.width")
        pg.select_option("#nt-ex-x", "OSC")
        time.sleep(0.8)
        t = pg.evaluate("document.getElementById('exploreK3d')._fullLayout.scene.xaxis.title.text")
        assert "Optical" in t, t
        tx = pg.evaluate("document.getElementById('exploreK3d').data[0].hovertemplate")
        assert tx.startswith("OSC %{x:.4g} · "), tx                       # tooltip = the chosen axes' values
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

        # 0.1.17: event panel beside the 3D Explorer
        pg.goto(f"{srv.base}/cluster/{rid}/report", referer=srv.base + "/experiments")
        pg.wait_for_function("document.querySelector('.nt-ev-panel')", timeout=60000)
        time.sleep(1)
        tip = pg.evaluate("document.getElementById('explorer3d').data[0].hovertemplate")
        assert tip.count("%{") == 3 and "<extra></extra>" in tip, tip
        fs = pg.evaluate("[getComputedStyle(document.querySelector('h1')).fontSize, "
                         "getComputedStyle(document.querySelector('.meta.nt-sample')).fontSize]")
        assert fs == ["30px", "21px"], fs
        pg.wait_for_function("window.performance.getEntriesByType('resource')"
                             ".some(e => /previews\\/[0-9a-f]{12}\\/0$/.test(e.name))", timeout=60000)
        time.sleep(1.5)
        pg.evaluate("document.getElementById('explorer3d').emit('plotly_hover', {points: [{curveNumber: 0, pointNumber: 0}]})")
        pg.wait_for_function("document.querySelector('.nt-ev-info').textContent.indexOf(', row ') > 0", timeout=30000)
        assert pg.evaluate("getComputedStyle(document.querySelector('.nt-ev-canvas')).display") == "block"
        assert pg.evaluate("getComputedStyle(document.querySelector('.nt-ev-radar')).display") == "block"
        pg.locator(".nt-ev-radar-show").first.uncheck()
        assert pg.evaluate("getComputedStyle(document.querySelector('.nt-ev-radar')).display") == "none"
        pg.locator(".nt-ev-radar-show").first.check()
        # 0.1.35 / 0.1.37: feature histograms under the radar (off by default): the hovered event's cluster
        # (Live preview), all events when the mouse leaves the points, the clicked event's cluster with the
        # event marked (a dark line) once one is kept
        assert pg.evaluate("getComputedStyle(document.querySelector('.nt-ev-hist')).display") == "none"
        pg.locator(".nt-ev-hist-show").first.check()
        assert pg.evaluate("getComputedStyle(document.querySelector('.nt-ev-hist')).display") == "block"
        pg.wait_for_function("/^C\\d+ K\\d+$/.test(document.querySelector('.nt-ev-hist').getAttribute('data-shows'))", timeout=30000)
        pg.evaluate("document.getElementById('explorer3d').emit('plotly_unhover', {})")
        pg.wait_for_function("document.querySelector('.nt-ev-hist').getAttribute('data-shows') === 'all'", timeout=30000)
        assert pg.evaluate("document.querySelector('.nt-ev-hist').height") > 200
        dark = ("(sel => { const c = document.querySelector(sel), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;"
                " let n = 0, ink = 0; for (let i = 0; i < d.length; i += 4) { if (d[i] < 40 && d[i+1] < 50 && d[i+2] < 60) n++;"
                " if (d[i] < 235) ink++; } return [n, ink]; })")
        n_all, ink_all = pg.evaluate(dark + "('.nt-ev-hist')")
        pg.evaluate("document.getElementById('explorer3d').emit('plotly_click', {points: [{curveNumber: 0, pointNumber: 2}]})")
        pg.wait_for_function("document.querySelector('.nt-ev-pos').textContent.indexOf('3 of') === 0", timeout=30000)
        shows = pg.evaluate("document.querySelector('.nt-ev-hist').getAttribute('data-shows')")
        assert shows.startswith("C") and shows.endswith(f"K{run['final_k']}"), shows
        n_ev, ink_ev = pg.evaluate(dark + "('.nt-ev-hist')")
        assert ink_all > 2000 and ink_ev > 2000 and n_ev > n_all + 100, (n_all, n_ev, ink_all, ink_ev)
        man = srv.session().get(f"{srv.base}/api/cluster/{rid}/previews?vk={run['final_k']}").json()
        assert len(man["values"]) == man["n"] and len(man["values"][0]) == len(man["features"]), "manifest values"
        print(f"  [browser] Show histograms: {len(man['features'])} feature histograms, the hovered event's cluster, all "
              f"events when not hovering, the clicked event's cluster ({shows}) with the event marked")
        # 0.1.37: the Feature histograms section: all events, then each cluster, one histogram per feature
        nf = len(man["features"])
        pg.wait_for_function(f"document.querySelectorAll('#tab-report .nt-hs-row').length === {run['final_k'] + 1}", timeout=30000)
        assert pg.locator("#tab-report .nt-hs-row").first.locator("canvas").count() == nf
        assert pg.locator("#tab-report .nt-hs-row[data-c='all']").count() == 1
        pg.locator("#tab-report .nt-hs-show").uncheck()
        assert pg.evaluate("getComputedStyle(document.querySelector('#tab-report .nt-hs-body')).display") == "none"
        assert "hists=0" in pg.locator("#nt-export-btn").get_attribute("href")
        pg.locator("#tab-report .nt-hs-show").check()
        assert "hists=0" not in (pg.locator("#nt-export-btn").get_attribute("href") or "")
        print(f"  [browser] Feature histograms section: all events and {run['final_k']} clusters x {nf} features; Show off hides it "
              f"and leaves it out of Download HTML")
        # 0.1.39: Save as PDF keeps the colors with "Background graphics" off, and a long section's heading
        # is on the same page as its first rows (no blank pages before it)
        pg.emulate_media(media="print")
        adj = pg.evaluate("getComputedStyle(document.querySelector('.kbreak-table .nt-dot') || document.querySelector('.nt-dot')).printColorAdjust")
        brk = pg.evaluate("getComputedStyle(document.querySelector('#tab-report .nt-hs-body')).breakInside")
        assert adj == "exact" and brk == "auto", (adj, brk)
        import shutil as _sh, subprocess as _sp
        if _sh.which("pdftotext") and _sh.which("pdfinfo"):
            pdf = srv.data / "report_print.pdf"
            pg.pdf(path=str(pdf), format="A4", print_background=False)     # with print media (emulated above)
            npg = int(re.search(r"Pages:\s+(\d+)", _sp.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
            texts = [_sp.run(["pdftotext", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True, text=True).stdout
                     for i in range(1, npg + 1)]
            empty = [i + 1 for i, t in enumerate(texts) if len(t.strip()) < 5]
            assert not empty, f"blank pages in the PDF: {empty}"
            hp = [i for i, t in enumerate(texts) if "Feature histograms" in t]
            assert hp and "One histogram per feature" in texts[hp[0]], "Feature histograms heading alone on its page"
            assert "All events" in texts[hp[0]] + texts[min(hp[0] + 1, npg - 1)], "the first row right after the heading"
            mp = [i for i, t in enumerate(texts) if "Cluster median properties" in t]
            assert mp and "Each radar shows" in texts[mp[0]], "medians heading alone on its page"
            assert not any("Show histograms" in t or "Live preview" in t for t in texts), "the event panel is not printed"
            print(f"  [browser] Save as PDF ({npg} pages): colors kept without background graphics; the Feature histograms "
                  f"and Cluster median properties headings stay with their content; no blank pages")
        pg.emulate_media(media="screen")
        sizes = pg.evaluate("document.getElementById('explorer3d').data[0].marker.size")
        assert isinstance(sizes, list) and sizes[2] > sizes[0], sizes
        pg.locator(".nt-ev-next").first.click()
        pg.wait_for_function("document.querySelector('.nt-ev-pos').textContent.indexOf('4 of') === 0", timeout=30000)
        view = pg.locator(".nt-ev-view").first.get_attribute("href")
        assert view and view.startswith(f"/cluster-view/?run={rid}&k={run['final_k']}&ev="), view
        pg.keyboard.press("Escape")
        pg.wait_for_function("typeof document.getElementById('explorer3d').data[0].marker.size === 'number'")
        pg.wait_for_function("document.querySelector('.nt-ev-hist').getAttribute('data-shows') === 'all'", timeout=30000)
        pg.locator(".nt-ev-hist-show").first.uncheck()
        assert pg.evaluate("getComputedStyle(document.querySelector('.nt-ev-hist')).display") == "none"
        pg.locator(".nt-ev-show").first.uncheck()
        pg.evaluate("document.getElementById('explorer3d').emit('plotly_hover', {points: [{curveNumber: 1, pointNumber: 0}]})")
        time.sleep(0.6)
        assert pg.evaluate("getComputedStyle(document.querySelector('.nt-ev-canvas')).display") == "none"
        assert pg.evaluate("getComputedStyle(document.getElementById('explorer3d-print-img')).display") == "none"
        pg.locator(".nt-ev-show").first.check()
        # 0.1.18: hovering is served from the cached previews (no request per point)
        n_point = pg.evaluate("window.performance.getEntriesByType('resource').filter(e => e.name.indexOf('/point?') > 0).length")
        pg.evaluate("document.getElementById('explorer3d').emit('plotly_hover', {points: [{curveNumber: 1, pointNumber: 1}]})")
        pg.wait_for_function("document.querySelector('.nt-ev-info').textContent.indexOf(', row ') > 0", timeout=5000)
        assert pg.evaluate("window.performance.getEntriesByType('resource').filter(e => e.name.indexOf('/point?') > 0).length") == n_point
        # 0.1.18: plotly reports a 'click' when the button goes down near a point; a rotation that starts there
        # must not keep the point, a real click must, and the plot must rotate afterwards
        gd = pg.locator("#explorer3d")
        gd.scroll_into_view_if_needed()
        box = gd.bounding_box()
        cx, cy = box["x"] + box["width"] * 0.35, box["y"] + box["height"] * 0.6
        cam = "JSON.stringify(document.getElementById('explorer3d')._fullLayout.scene._scene.getCamera().eye)"
        emit = "document.getElementById('explorer3d').emit('plotly_click', {points: [{curveNumber: 1, pointNumber: 1}]})"
        c0 = pg.evaluate(cam)
        pg.mouse.move(cx, cy); pg.mouse.down(); pg.evaluate(emit)
        pg.mouse.move(cx + 150, cy + 30, steps=10); pg.mouse.up(); time.sleep(0.8)
        kept = pg.locator(".nt-ev-pos").first.inner_text()
        assert pg.evaluate(cam) != c0, "no rotation"
        assert kept == "", f"a rotation kept a point: {kept!r}"
        pg.mouse.move(cx, cy); pg.mouse.down(); pg.evaluate(emit); pg.mouse.up()
        pg.wait_for_function("document.querySelector('.nt-ev-pos').textContent.indexOf('2 of') === 0", timeout=10000)
        time.sleep(0.6)
        c1 = pg.evaluate(cam)
        pg.mouse.move(cx, cy); pg.mouse.down(); pg.mouse.move(cx - 150, cy - 20, steps=10); pg.mouse.up(); time.sleep(0.8)
        assert pg.evaluate(cam) != c1, "no rotation after keeping a point"
        pg.keyboard.press("Escape")
        print("  [browser] tooltips = axis values; title/sample larger; hover from the cached previews; "
              "rotation from a point keeps nothing, a click keeps it and rotation goes on")
        print("  [browser] event panel: hover preview with graph and radar, click keeps it (ring), ◀ ▶, "
              "Esc, Show graph off")

        # 0.1.20: Live preview (ticked = follows the mouse; a click unticks it), the tip under the plot,
        # the radar legend names the cluster
        live = "document.querySelector('.nt-ev-live').checked"
        hover = "document.getElementById('explorer3d').emit('plotly_hover', {points: [{curveNumber: %d, pointNumber: %d}]})"
        info = "document.querySelector('.nt-ev-info').textContent"
        assert pg.evaluate(live) is True
        assert "Click a point to keep its event" in pg.locator(".nt-ev-plot .nt-ev-tip").first.inner_text()
        assert pg.locator(".nt-ev-hint").count() == 0
        pg.evaluate("""(() => { window.__txt = []; const f = CanvasRenderingContext2D.prototype.fillText;
            CanvasRenderingContext2D.prototype.fillText = function (t) { window.__txt.push(String(t)); return f.apply(this, arguments); }; })()""")
        pg.evaluate(hover % (0, 0))
        pg.wait_for_function(f"{info}.indexOf(', row ') > 0", timeout=10000)
        first = pg.evaluate(info)
        txt = pg.evaluate("window.__txt")
        assert "cluster median of " in txt and any(x.startswith("C0 (") for x in txt), txt[-12:]
        pg.evaluate(emit.replace("curveNumber: 1, pointNumber: 1", "curveNumber: 0, pointNumber: 0"))
        pg.wait_for_function(f"!({live})", timeout=5000)                    # a click unticks Live preview
        kept = pg.evaluate(info)
        pg.evaluate(hover % (1, 2)); time.sleep(0.6)
        assert pg.evaluate(info) == kept, "hover changed a kept event"
        pg.locator(".nt-ev-live").first.check()                             # back to following the mouse
        assert pg.locator(".nt-ev-pos").first.inner_text() == ""
        pg.evaluate(hover % (1, 2))
        pg.wait_for_function(f"{info} !== {kept!r}", timeout=10000)
        pg.locator(".nt-ev-live").first.uncheck()                           # unticked by hand: keeps what is shown
        pg.wait_for_function("document.querySelector('.nt-ev-pos').textContent.indexOf(' of ') > 0", timeout=5000)
        pg.keyboard.press("Escape")                                         # Esc = tick it again
        pg.wait_for_function(live, timeout=5000)
        # 0.1.20: Cluster median properties
        pg.wait_for_function(f"document.querySelectorAll('#tab-report .nt-med-card').length === {run['final_k']}", timeout=60000)
        assert pg.locator("#tab-report .nt-med canvas").count() >= 1 + 2 * run["final_k"] - 1
        assert not pg.locator("#tab-report .nt-med-all").is_checked() and pg.locator("#tab-report .nt-med-all-box").count() == 0
        pg.locator("#tab-report .nt-med-all").check()                      # Show all events: a second radar per card
        pg.wait_for_function(f"document.querySelectorAll('#tab-report .nt-med-all-box canvas').length === {run['final_k']}",
                             timeout=60000)
        assert pg.locator("#tab-explore .nt-med-all").is_checked()
        pg.locator("#tab-report .nt-med-all").uncheck()
        pg.wait_for_function("document.querySelectorAll('.nt-med-all-box').length === 0", timeout=10000)
        pg.locator("#tab-report .nt-med-show").uncheck()
        assert pg.evaluate("getComputedStyle(document.querySelector('#tab-report .nt-med-body')).display") == "none"
        assert pg.locator("#tab-report .nt-med-all").is_disabled()
        assert pg.locator("#nt-export-btn").get_attribute("href").endswith("?medians=0")
        pg.emulate_media(media="print")
        assert pg.evaluate("getComputedStyle(document.querySelector('#tab-report .nt-med')).display") == "none"
        pg.emulate_media(media="screen")
        pg.locator("#tab-report .nt-med-show").check()
        assert not pg.locator("#nt-export-btn").get_attribute("href").endswith("?medians=0")
        pg.evaluate("showReportTab('explore')")
        pg.select_option("#k-select", str(ck))
        pg.wait_for_function(f"document.querySelectorAll('#tab-explore .nt-med-card').length === {ck}", timeout=60000)
        pg.evaluate("showReportTab('report')")
        assert first and not errors, "browser errors:\n" + "\n".join(errors)
        print("  [browser] Cluster median properties at the report's K and at Explore's K; Show all events adds "
              "a radar of every event per card and goes away when unticked; Show unticked: hidden, not printed, "
              "left out of Download HTML")
        print("  [browser] Live preview: a click unticks it and the panel stays on that event; ticking it or Esc "
              "follows the mouse again; tip under the plot; radar legend names the cluster")

        # 0.1.17: the cluster view
        pg.goto(srv.base + view, referer=f"{srv.base}/cluster/{rid}/report")
        pg.wait_for_function("document.querySelector('#graph .js-plotly-plot') && "
                             "document.querySelector('#graph .js-plotly-plot').data.some(t => t.name === 'clusters')",
                             timeout=60000)
        time.sleep(1)
        bands = pg.evaluate("Array.from(new Set(document.querySelector('#graph .js-plotly-plot').data"
                            ".filter(t => t.name === 'clusters').map(t => t.marker.color)))")
        assert "rgba(0,166,166,0.22)" in bands, bands                        # C0's color from the report
        assert pg.locator("#cl-legend > span").count() == run["final_k"] + 1
        assert pg.evaluate("document.getElementById('mode').disabled") is True
        assert pg.evaluate("document.getElementById('del-row').disabled") is True
        assert pg.evaluate("document.querySelector('.nt-wheel.v') !== null && document.querySelector('.nt-wheel.h') !== null")
        assert pg.locator("#cl-report").get_attribute("href") == f"/cluster/{rid}/report"
        assert pg.locator("#edit-link").get_attribute("href").startswith("/tagger/?rec=")
        col = "#table tbody tr td[data-dash-column='cluster']"
        pg.wait_for_function(f"document.querySelectorAll(\"{col}\").length > 0", timeout=30000)
        n_all = pg.evaluate(f"document.querySelectorAll(\"{col}\").length")
        pg.click("#cl-only")
        pg.locator(".dash-dropdown-option").nth(1).click()                 # the first cluster, C0
        pg.wait_for_function(f"document.querySelectorAll(\"{col}\").length < {n_all}", timeout=30000)
        cl_col = pg.evaluate(f"Array.from(document.querySelectorAll(\"{col}\")).map(td => td.textContent)")
        assert cl_col and all(x.startswith("C0") for x in cl_col), cl_col[:5]
        # ◀ Prev / Next ▶ event go through the cluster shown
        sel_cl = ("(() => { const r = Array.from(document.querySelectorAll('#table tbody tr'))"
                  ".find(tr => tr.querySelector('input:checked')); "
                  "return r ? r.querySelector(\"td[data-dash-column='cluster']\").textContent : null; })()")
        for _ in range(3):
            before = pg.evaluate("document.querySelector('#graph .js-plotly-plot').layout.xaxis.range.join()")
            pg.click("#next-ev")
            pg.wait_for_function(f"document.querySelector('#graph .js-plotly-plot').layout.xaxis.range.join() !== '{before}'",
                                 timeout=30000)
            time.sleep(0.5)
            got = pg.evaluate(sel_cl)
            assert got and got.startswith("C0"), got
        # 0.1.18: ‹ › step through the selected event's cluster, whatever is shown
        pg.click("#cl-only")
        pg.locator(".dash-dropdown-option").nth(0).click()                 # all clusters again
        time.sleep(1)
        for btn, want in (("#cl-next", 2), ("#cl-next", 3), ("#cl-prev", 2)):
            before = pg.locator("#cl-pos").inner_text()
            pg.click(btn)
            pg.wait_for_function(f"document.querySelector('#cl-pos').textContent !== {before!r}", timeout=30000)
            time.sleep(0.4)
            pos = pg.locator("#cl-pos").inner_text()
            got = pg.evaluate(sel_cl)
            assert got and got.startswith("C0") and " in C0" in pos, (pos, got)
        pg.locator("#cl-show input").uncheck()
        pg.wait_for_function("!document.querySelector('#graph .js-plotly-plot').data.some(t => t.name === 'clusters')",
                             timeout=30000)
        assert not errors, "browser errors:\n" + "\n".join(errors)
        print("  [browser] cluster view: bands in the report's colors, legend, cluster column and filter, "
              "thumbwheels, greyed edit controls, links back to the report and to the editing Tagger")

        # 0.1.19: the Download HTML button, and the exported file opened from disk with no server
        pg.goto(f"{srv.base}/cluster/{rid}/report", referer=srv.base + "/experiments")
        pg.wait_for_selector("#nt-export-btn", timeout=60000)
        assert pg.locator("#nt-export-btn").get_attribute("href") == f"/cluster/{rid}/report/export.html"
        ctx = b.new_context(viewport={"width": 1400, "height": 950})
        net = []
        ctx.on("request", lambda rq: net.append(rq.url) if not rq.url.startswith(("file:", "data:", "blob:")) else None)
        q = ctx.new_page()
        q.on("pageerror", lambda e: errors.append(f"export pageerror: {e}"))
        q.on("console", lambda m: errors.append(f"export console.error: {m.text}") if m.type == "error" else None)
        q.goto((srv.data / "export_check" / "report.html").as_uri())
        q.wait_for_function("document.getElementById('explorer3d') && document.getElementById('explorer3d')._fullLayout",
                            timeout=60000)
        time.sleep(1.5)
        assert q.locator(".nt-edit").count() == 0 and q.locator("#nt-export-btn").count() == 0
        assert q.locator(".nt-ev-view").count() == 0 and q.locator("#nt-kb-tools").count() == 0
        assert "Narrow band" in q.locator("table.kbreak-table").inner_text()
        q.evaluate("document.getElementById('explorer3d').emit('plotly_click', {points: [{curveNumber: 0, pointNumber: 1}]})")
        q.wait_for_function("document.querySelector('.nt-ev-panel .nt-ev-pos').textContent.indexOf(' of ') > 0", timeout=30000)
        ink = ("(sel => { const c = document.querySelector(sel), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;"
               " let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] < 200) n++; return n; })")
        assert q.evaluate(ink + "('.nt-ev-panel .nt-ev-canvas')") > 500, "preview drawn"
        assert q.evaluate(ink + "('.nt-ev-panel .nt-ev-radar')") > 300, "radar drawn"
        q.locator(".nt-ev-panel .nt-ev-hist-show").first.check()
        assert q.evaluate(ink + "('.nt-ev-panel .nt-ev-hist')") > 1000, "histograms drawn in the exported copy"
        q.wait_for_function(f"document.querySelectorAll('#tab-report .nt-hs-row').length === {run['final_k'] + 1}", timeout=30000)
        pos = q.locator(".nt-ev-panel .nt-ev-pos").first.inner_text()
        q.locator(".nt-ev-panel .nt-ev-next").first.click()
        time.sleep(0.3)
        assert q.locator(".nt-ev-panel .nt-ev-pos").first.inner_text() != pos
        q.evaluate("showReportTab('explore')")
        q.wait_for_function("!document.getElementById('nt-ex-x').disabled", timeout=30000)
        assert q.locator("#nt-report-k").count() == 0
        q.select_option("#k-select", str(ck))
        q.wait_for_function(f"document.querySelectorAll('#tab-explore .nt-med-card').length === {ck}", timeout=30000)
        assert q.locator("#tab-report .nt-med-card").count() == run["final_k"]
        q.wait_for_function(f"document.querySelectorAll('#tab-explore .nt-hs-row').length === {ck + 1}", timeout=30000)
        q2 = ctx.new_page()
        q2.on("pageerror", lambda e: errors.append(f"export pageerror: {e}"))
        q2.goto((srv.data / "export_check" / "report_chosen.html").as_uri())
        q2.wait_for_selector("#nt-chosen-banner", timeout=60000)
        assert "chosen K = %d" % ck in q2.locator("#nt-chosen-banner").inner_text()
        assert q2.locator("#nt-chosen-banner a").count() == 0
        assert not net, f"the exported report asked the network for {net[:3]}"
        assert not errors, "browser errors:\n" + "\n".join(errors)
        print("  [browser] exported report opened from disk with no server: names, previews, radar, histograms, ◀ ▶, "
              "Explore other K; no pencils, colors, View in Tagger or links; no network requests")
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
