"""Cluster reports say where their events came from (0.1.30).

    python tests/report_source_test.py [--chromium PATH]

A run pooling two annotation sets (an NN set and its QC corrections):
  1. The report page knows its experiment, the sets (with what made them and their number of events), the
     ABF files (condition, events, set) and the conditions clustered; the numbers add up to the run's.
  2. Download HTML keeps the Data source section, or leaves it out with ?source=0 (the experiment's name
     stays either way); the two are cached apart.
  3. The Reports page names each run's annotation sets.
  4. In a browser: the experiment's name under the title, the Data source section first in the Report tab,
     its Show box (remembered) hides it, leaves it out of the PDF (print media) and adds source=0 to
     Download HTML; the downloaded file shows the section and its own Show box works there too.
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

PORT = 8184


def boot_of(html):
    m = re.search(r"window\.NANOTAG_REPORT = (\{.*?\});</script>", html, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromium", default=None)
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="nanotag_src_"))
    srv = R.Server("src", PORT).start()
    try:
        exp, recs, sid, n_total = B.build(srv, tmp)
        s = srv.session()
        ms = {m["name"]: m for m in s.get(f"{srv.base}/api/experiments/{exp}").json()["models"]}
        ok(s.post(f"{srv.base}/experiments/{exp}/nn", data={"source_set_id": sid, "algorithm": "NN1",
                                                             "model_id": ms["best_opt_strict"]["id"], "out_name": "nn"}), "nn")
        srv.wait_jobs(s, exp, timeout=1200)
        sets = {x["name"]: x for x in s.get(f"{srv.base}/api/experiments/{exp}").json()["sets"]}
        nn = sets["nn"]["id"]
        corr = int(srv.py(f"from nanotag import corrections as CO; print(CO.make_corrected({nn}, 'admin')[0]['id'])"))
        ok(s.post(f"{srv.base}/experiments/{exp}/cluster", data={
            "name": "pooled", "set_ids": [nn, corr], "alpha": "0.9", "max_k": "3", "n_boot": "5", "impute": "1",
            "features": ["duration", "OSC", "entry_spike", "exit_spike"]}), "cluster")
        srv.wait_jobs(s, exp, timeout=900)
        run = next(r for r in s.get(f"{srv.base}/api/experiments/{exp}").json()["cluster_runs"] if r["name"] == "pooled")
        assert run["status"] == "done", run
        exp_name = srv.py(f"from nanotag.db import db, one\nwith db() as con: print(one(con, 'SELECT name FROM experiments WHERE id=?', ({exp},))['name'])")

        # 1. the report page
        page = ok(s.get(f"{srv.base}/cluster/{run['id']}/report"), "report").text
        src = boot_of(page)["source"]
        assert src["experiment"] == exp_name and src["n"] == run["n_events"], (src["experiment"], src["n"], run["n_events"])
        names = [x["name"] for x in src["sets"]]
        assert names == ["nn", "QC_corrected_nn"], names
        assert src["sets"][0]["about"].startswith("NN1 · best_opt_strict.pt") and "QC corrections of nn" in src["sets"][1]["about"]
        assert sum(x["n"] for x in src["sets"]) == src["n"] == sum(f["n"] for f in src["files"])
        assert len(src["files"]) == len(recs) and all(f["sets"] == ["nn", "QC_corrected_nn"] for f in src["files"])
        assert all(f["file"].endswith(".abf") or f["file"] for f in src["files"])
        print(f"  report page: experiment '{exp_name}', sets {names} ({[x['n'] for x in src['sets']]} events), "
              f"{len(src['files'])} files; the numbers add up to the run's {src['n']}")

        # 2. Download HTML with and without the section
        full = ok(s.get(f"{srv.base}/cluster/{run['id']}/report/export.html"), "export").text
        bare = ok(s.get(f"{srv.base}/cluster/{run['id']}/report/export.html", params={"source": "0"}), "export s0").text
        bf, bb = boot_of(full), boot_of(bare)
        assert bf["source"]["files"] and bf["experiment"] == exp_name
        assert bb["source"] is None and bb["experiment"] == exp_name
        assert src["files"][0]["file"] in full
        print("  Download HTML: with the Data source section, or without it (source=0); the experiment's name in both")

        # 3. the Reports page
        rp = ok(s.get(f"{srv.base}/reports"), "reports").text
        assert '<th>Annotation set</th>' in rp and "nn, QC_corrected_nn" in rp
        print("  Reports page: an Annotation set column")

        # 4. in a browser
        from playwright.sync_api import sync_playwright
        errors = []
        with sync_playwright() as p:
            b = p.chromium.launch(**({"executable_path": args.chromium} if args.chromium else {}))
            pg = b.new_page(viewport={"width": 1400, "height": 950}, accept_downloads=True)
            pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            pg.goto(srv.base + "/login")
            pg.fill("input[name=username]", "admin"); pg.fill("input[name=password]", "admin2025!!")
            pg.click("button[type=submit]")
            pg.wait_for_url("**/experiments")
            pg.goto(f"{srv.base}/cluster/{run['id']}/report", referer=srv.base + "/reports")
            pg.wait_for_selector(".nt-src")
            head = pg.locator(".nt-exp-head").inner_text()
            assert exp_name in head and "EXPERIMENT" in head.upper()
            assert pg.evaluate("document.querySelector('h1').nextElementSibling.className") == "nt-exp-head"
            assert pg.evaluate("document.getElementById('tab-report').firstElementChild.className") == "nt-src"
            assert pg.locator(".nt-src-body tr").count() == len(recs) + 1
            href = pg.get_attribute("#nt-export-btn", "href")
            assert "source=0" not in href
            pg.emulate_media(media="print")
            assert pg.evaluate("getComputedStyle(document.querySelector('.nt-src-body')).display") != "none"
            assert pg.evaluate("getComputedStyle(document.querySelector('.nt-src-toggle')).display") == "none"
            pg.emulate_media(media="screen")
            pg.uncheck(".nt-src-show")
            assert not pg.locator(".nt-src-body").is_visible() and "source=0" in pg.get_attribute("#nt-export-btn", "href")
            pg.emulate_media(media="print")
            assert pg.evaluate("getComputedStyle(document.querySelector('.nt-src')).display") == "none", "left out of the PDF"
            pg.emulate_media(media="screen")
            pg.reload()
            pg.wait_for_selector(".nt-src")
            assert not pg.locator(".nt-src-show").is_checked(), "remembered"
            assert exp_name in pg.locator(".nt-exp-head").inner_text(), "the experiment stays"
            pg.check(".nt-src-show")
            # the downloaded file
            f = tmp / "export.html"
            f.write_text(full, encoding="utf-8")
            pg.goto(f.as_uri())
            pg.wait_for_selector(".nt-src")
            assert exp_name in pg.locator(".nt-exp-head").inner_text() and pg.locator(".nt-src-body").is_visible()
            pg.uncheck(".nt-src-show")
            assert not pg.locator(".nt-src-body").is_visible()
            f2 = tmp / "bare.html"
            f2.write_text(bare, encoding="utf-8")
            pg.goto(f2.as_uri())
            pg.wait_for_selector(".nt-exp-head")
            time.sleep(0.5)
            assert pg.locator(".nt-src").count() == 0
            assert not errors, "browser errors:\n" + "\n".join(errors)
            b.close()
        print("  [browser] experiment under the title, Data source first in the Report tab; Show off hides it, keeps it "
              "out of print and adds source=0 to Download HTML; remembered; the downloaded files show it or not")
        print("\nREPORT SOURCE TEST PASSED")
    finally:
        srv.stop()
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
