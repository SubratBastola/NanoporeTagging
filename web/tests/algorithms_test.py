"""Landmark algorithms (0.1.25): NN1 and NN2, checkpoints per algorithm, review_required.

    python tests/algorithms_test.py [--chromium PATH]

On a throw-away server with synthetic recordings:
  1. Checkpoints: NanoTag tells NN1 from NN2 by the key names in the file (any file name); anything else is
     refused. Plain users can upload checkpoints and delete their own; only an admin sets the default (one per
     algorithm). A database from 0.1.24 gets its checkpoints classified when it is migrated.
  2. NN2 runs NeuralNetwork2.py on a set's windows: the new set is named after the algorithm, checkpoint, source
     set, date and user, and records the script's and checkpoint's SHA-256. A checkpoint of the wrong algorithm
     is refused.
  3. review_required: NN2 keeps its guesses (times and features) and marks the event; QC lists those events
     after the red flags; clustering leaves them out unless "include review_required traps" is ticked; a QC
     save or Confirm clears the mark.
  4. NN1 still runs exactly as before.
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

PORT = 8176
ROOT = HERE.parent


def upload_file(srv, s, path, extra, check=True):
    """Chunked upload like the browser; returns the JSON of /complete."""
    size = path.stat().st_size
    init = ok(s.post(srv.base + "/api/uploads/init", json=dict(filename=path.name, size=size, **extra)), "init").json()
    cs = init["chunk_size"]
    with open(path, "rb") as f:
        for i in range(max(1, -(-size // cs))):
            f.seek(i * cs)
            ok(s.put(f"{srv.base}/api/uploads/{init['upload_id']}/chunk", params={"index": i}, data=f.read(cs)), "chunk")
    r = s.post(f"{srv.base}/api/uploads/{init['upload_id']}/complete")
    if check:
        ok(r, "complete")
    return r.json()


def models(srv, s):
    return {m["name"]: m for m in s.get(f"{srv.base}/api/experiments/1").json()["models"]}


def check_checkpoints(srv, s, tmp):
    from nanotag.algorithms import detect_checkpoint
    v = ROOT / "vendor"
    assert detect_checkpoint(v / "best_opt_strict.pt") == "NN1" and detect_checkpoint(v / "best_opt_strict2.pt") == "NN2"
    junk = tmp / "junk.pt"
    junk.write_bytes(b"not a checkpoint")
    assert detect_checkpoint(junk) is None
    # the CLI refuses it; the bundled NN2 checkpoint is registered and becomes NN2's default
    r = srv.cli("register-model", str(junk), check=False)
    assert r.returncode and "isn't a checkpoint" in (r.stdout + r.stderr), r.stdout + r.stderr
    srv.cli("register-model", str(v / "best_opt_strict2.pt"), "--name", "best_opt_strict2")
    out = srv.cli("register-model", str(v / "best_opt_strict2.pt")).stdout
    assert "already registered" in out, out
    ms = models(srv, s)
    assert ms["best_opt_strict"]["algorithm"] == "NN1" and ms["best_opt_strict"]["is_default"]
    assert ms["best_opt_strict2"]["algorithm"] == "NN2" and ms["best_opt_strict2"]["is_default"], ms
    # a plain user uploads an NN2 checkpoint with an odd name (.pth); a junk file is refused
    import torch
    ck = torch.load(v / "best_opt_strict2.pt", map_location="cpu", weights_only=True)
    ck["seed"] = 4242
    other = tmp / "my weird name.pth"
    torch.save(ck, other)
    srv.py("from nanotag import auth; auth.add_user('ana', 'Ana-pass-2026!!', enforce_policy=False); "
           "auth.add_user('ben', 'Ben-pass-2026!!', enforce_policy=False)")
    ana, ben = srv.session("ana", "Ana-pass-2026!!"), srv.session("ben", "Ben-pass-2026!!")
    up = upload_file(srv, ana, other, {"purpose": "model"})
    assert up.get("ok") and up["algorithm"] == "NN2", up
    bad = upload_file(srv, ana, junk, {"purpose": "model"}, check=False)
    assert "isn't a checkpoint" in bad.get("error", ""), bad
    assert not list((srv.data / "models").glob("junk*")), "a refused checkpoint is not kept"
    ms = models(srv, s)
    mine = ms["my weird name"]
    assert mine["algorithm"] == "NN2" and not mine["is_default"], mine
    page = ok(s.get(f"{srv.base}/models"), "models").text
    assert "my weird name.pth" in page and "default for NN2" in page and "default for NN1" in page
    # users can't set defaults nor delete other people's checkpoints; they can delete their own
    assert ana.post(f"{srv.base}/models/{mine['id']}/default").status_code == 403
    assert ben.post(f"{srv.base}/models/{mine['id']}/delete").status_code == 403
    assert ana.post(f"{srv.base}/models/{ms['best_opt_strict2']['id']}/delete").status_code == 403
    # the admin makes it NN2's default: NN1's default is untouched
    ok(s.post(f"{srv.base}/models/{mine['id']}/default"), "default")
    ms = models(srv, s)
    assert ms["my weird name"]["is_default"] and not ms["best_opt_strict2"]["is_default"] and ms["best_opt_strict"]["is_default"]
    ok(s.post(f"{srv.base}/models/{ms['best_opt_strict2']['id']}/default"), "default back")
    ok(ana.post(f"{srv.base}/models/{mine['id']}/delete"), "delete own")
    assert "my weird name" not in models(srv, s)
    # migration from 0.1.24 (schema 6): checkpoints classified, one default per algorithm
    out = srv.py(f"""
import sqlite3, tempfile, os, shutil
from nanotag.db import migrate
p = os.path.join(tempfile.mkdtemp(), 'v6.sqlite3')
c = sqlite3.connect(p); migrate(c)
for col in ('algorithm', 'filename'):
    c.execute(f'ALTER TABLE models DROP COLUMN {{col}}')
for col in ('review_required', 'review_note', 'algo_json'):
    c.execute(f'ALTER TABLE events DROP COLUMN {{col}}')
c.execute("INSERT INTO models(name, path, sha256, is_default, uploaded_by, created_at) VALUES "
          "('best_opt_strict', '{v / 'best_opt_strict.pt'}', 'a', 1, 'x', 1), ('best_opt_strict2', '{v / 'best_opt_strict2.pt'}', 'b', 0, 'x', 2)")
c.execute('PRAGMA user_version=6'); c.commit()
print(migrate(c), [tuple(r) for r in c.execute('SELECT name, algorithm, is_default, filename FROM models ORDER BY id')])""")
    assert out == ("8 [('best_opt_strict', 'NN1', 1, 'best_opt_strict.pt'), "
                   "('best_opt_strict2', 'NN2', 1, 'best_opt_strict2.pt')]"), out
    print("  checkpoints: NN1 / NN2 told apart from the file (any name, .pt or .pth), junk refused (CLI and web, not kept); "
          "users upload and delete their own, only admins set defaults (one per algorithm); schema 7 migration classifies them")


def run_nn(srv, s, exp, sid, algo, model):
    ok(s.post(f"{srv.base}/experiments/{exp}/nn", data={"source_set_id": sid, "algorithm": algo, "model_id": model}), algo)
    srv.wait_jobs(s, exp, timeout=1200)
    return max(s.get(f"{srv.base}/api/experiments/{exp}").json()["sets"], key=lambda x: x["id"])


def check_nn2(srv, s, exp, sid):
    ms = models(srv, s)
    # the wrong checkpoint for the algorithm is refused
    n_sets = len(s.get(f"{srv.base}/api/experiments/{exp}").json()["sets"])
    r = s.post(f"{srv.base}/experiments/{exp}/nn", data={"source_set_id": sid, "algorithm": "NN2",
                                                         "model_id": ms["best_opt_strict"]["id"]})
    assert "belongs to NN2" in r.text and len(s.get(f"{srv.base}/api/experiments/{exp}").json()["sets"]) == n_sets
    # the form: algorithm select, NN1 first
    page = s.get(f"{srv.base}/experiments/{exp}").text
    assert re.search(r'<select name="algorithm" id="nn-algo"><option value="NN1" selected>', page), "NN1 is the default"
    assert 'data-algo="NN2" data-default="1"' in page
    t0 = time.time()
    st = run_nn(srv, s, exp, sid, "NN2", ms["best_opt_strict2"]["id"])
    took = time.time() - t0
    assert re.fullmatch(r"NN2 · best_opt_strict2 · on Tags · \d{4}-\d\d-\d\d \d\d:\d\d · admin", st["name"]), st["name"]
    src = json.loads(srv.py(f"from nanotag import annotations as A; print(A.get_set({st['id']})['source_json'])"))
    assert src["algorithm"] == "NN2" and src["script"] == "NeuralNetwork2.py" and len(src["script_sha256"]) == 64 \
        and src["model_file"] == "best_opt_strict2.pt" and src["model_sha256"] == __import__("hashlib").sha256((ROOT / "vendor" / "best_opt_strict2.pt").read_bytes()).hexdigest() \
        and src["source_set_name"] == "Tags" and src["run_by"] == "admin", src
    assert "NN2 · best_opt_strict2.pt" in s.get(f"{srv.base}/experiments/{exp}").text, "the set says which algorithm made it"
    evs = json.loads(srv.py(f"""import json; from nanotag import annotations as A
print(json.dumps([{{k: e[k] for k in ('id', 'event_start', 'event_plateau', 'event_end', 'entry_peak_t', 'exit_peak_t',
                   'review_required', 'review_note', 'algo_json', 'notes', 'derived_json')}} for e in A.list_events({st['id']})]))"""))
    n_tags = int(srv.py(f"from nanotag import annotations as A; print(len(A.list_events({sid})))"))
    assert len(evs) == n_tags, (len(evs), n_tags)
    landmarked = [e for e in evs if e["event_start"] is not None and e["event_end"] is not None]
    assert len(landmarked) >= 0.9 * len(evs), f"{len(landmarked)} of {len(evs)} events have landmarks"
    rr = [e for e in evs if e["review_required"]]
    for e in evs:
        a = json.loads(e["algo_json"])
        assert a["QC_status"] in ("accepted", "review_required") and "rise_z" in a, a
        assert (a["QC_status"] == "review_required") == bool(e["review_required"]), (a, e["review_required"])
    for e in rr:                    # the guesses are kept, with the script's note
        assert e["review_note"] and "uncertain" in e["review_note"] and e["event_start"] is not None, e
    print(f"  NN2: {len(evs)} events in {took:.0f} s ({len(rr)} review_required, guesses kept with the script's notes); "
          f"set named '{st['name']}', script and checkpoint SHA-256 recorded; the wrong checkpoint is refused")
    return st["id"], [e["id"] for e in evs], len(rr)


def check_review(srv, s, exp, nn2, ids, n_rr):
    api = f"{srv.base}/api/qc"
    # make sure there are review_required events to work with (synthetic data may give few)
    extra = [i for i in ids[:6]]
    srv.py(f"""from nanotag.db import db
with db() as con:
    con.execute("UPDATE events SET review_required=1, review_note='neural electrical uncertain' WHERE id IN ({','.join(map(str, extra))})")""")
    lst = ok(s.get(f"{api}/sets/{nn2}/events"), "qc events").json()["events"]
    rr = [e for e in lst if e["review"]]
    n_rr = len(rr)
    assert n_rr >= 6 and all(e["flags"][0]["level"] == "review" for e in rr)
    order = [(1 if e["red"] else 2 if e["review"] else 3 if e["warn"] else 4) for e in lst]
    assert order == sorted(order), "red flags, then review required, then warnings"
    assert "neural electrical uncertain" in rr[0]["flags"][0]["text"]
    # clustering leaves them out by default ...
    base = {"set_ids": [nn2], "alpha": "0.9", "max_k": "3", "n_boot": "5", "impute": "1",
            "features": ["duration", "OSC", "entry_spike", "exit_spike"]}
    ok(s.post(f"{srv.base}/experiments/{exp}/cluster", data=dict(base, name="no review")), "cluster")
    srv.wait_jobs(s, exp, timeout=900)
    ok(s.post(f"{srv.base}/experiments/{exp}/cluster", data=dict(base, name="with review", include_review="1")), "cluster2")
    srv.wait_jobs(s, exp, timeout=900)
    runs = {r["name"]: r for r in s.get(f"{srv.base}/api/experiments/{exp}").json()["cluster_runs"]}
    a, b = runs["no review"], runs["with review"]
    assert a["status"] == b["status"] == "done", (a["status"], b["status"])
    assert b["n_events"] - a["n_events"] == n_rr, (a["n_events"], b["n_events"], n_rr)
    logs = srv.py("from nanotag.db import connect; c = connect(); "
                  "print(' '.join((r[0] or '') for r in c.execute(\"SELECT log FROM jobs WHERE kind='cluster'\")))")
    assert f"{n_rr} review_required event(s) left out" in logs and f"{n_rr} review_required event(s) included" in logs
    page = s.get(f"{srv.base}/experiments/{exp}").text
    assert 'name="include_review" value="1"> include review_required traps' in page, "the checkbox is off by default"
    # a QC save clears it; so does Confirm (Save with nothing moved)
    e1, e2 = rr[0]["id"], rr[1]["id"]
    d = ok(s.get(f"{api}/events/{e1}"), "event").json()["event"]
    assert d["review_required"] == 1
    r = ok(s.post(f"{api}/events/{e1}/save", json={"times": {"event_end": d["times"]["event_end"] + 0.002},
                                                    "version": d["version"]}), "save").json()
    assert r["changed"] and r["event"]["review_required"] == 0 and not any(f["level"] == "review" for f in r["event"]["flags"])
    # (0.1.28: the save went to the set's QC corrections; NN2's own set keeps the mark)
    corr = r["moved"]["set_id"]
    assert r["moved"]["created"] and r["moved"]["name"].startswith("QC_corrected_NN2 · ")
    assert ok(s.get(f"{api}/events/{e1}"), "orig").json()["event"]["review_required"] == 1
    e2 = int(srv.py(f"from nanotag import corrections as CO; print(CO.mapped_event({corr}, {e2})['id'])"))
    d = ok(s.get(f"{api}/events/{e2}"), "event").json()["event"]
    r = ok(s.post(f"{api}/events/{e2}/save", json={"times": d["times"], "version": d["version"]}), "confirm").json()
    assert r["changed"] and r["event"]["review_required"] == 0 and r["event"]["qc"] is None, "Confirm moves nothing"
    hist = srv.py(f"from nanotag import annotations as A; print([h['action'] for h in A.history({corr}) if h['event_id'] == {e2}])")
    assert "confirm" in hist, hist
    print(f"  review_required: QC lists {n_rr} after the red flags; clustering leaves them out ({a['n_events']} events) "
          f"unless ticked ({b['n_events']}), and logs it; a QC save or Confirm clears it (history: confirm)")
    return e2


def check_browser(srv, exp, nn2, chromium):
    from playwright.sync_api import sync_playwright
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(**({"executable_path": chromium} if chromium else {}))
        pg = b.new_page(viewport={"width": 1500, "height": 950})
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.goto(srv.base + "/login")
        pg.fill("input[name=username]", "admin"); pg.fill("input[name=password]", "admin2025!!")
        pg.click("button[type=submit]")
        # the form: picking NN2 shows only NN2 checkpoints, with its default selected
        pg.goto(f"{srv.base}/experiments/{exp}#nn", referer=srv.base + "/experiments")
        pg.wait_for_selector("#nn-algo")
        sel = "Array.from(document.querySelectorAll('#nn-model option')).filter(o => !o.hidden).map(o => o.dataset.algo)"
        assert set(pg.evaluate(sel)) == {"NN1"}
        pg.select_option("#nn-algo", "NN2")
        assert set(pg.evaluate(sel)) == {"NN2"} and \
            pg.evaluate("document.getElementById('nn-model').selectedOptions[0].dataset.default") == "1"
        # QC: Show review required, Confirm in the editor
        pg.goto(f"{srv.base}/experiments/{exp}/qc?set={nn2}", referer=srv.base + "/experiments")
        pg.wait_for_selector(".qc-card")
        pg.select_option("#qc-show", "review")
        pg.wait_for_function("document.querySelectorAll('.qc-card').length > 0", timeout=10000)
        n = pg.evaluate("document.querySelectorAll('.qc-card.review').length")
        assert n >= 3 and "review required" in pg.locator("#qc-prog").inner_text(), n
        pg.locator(".qc-card.review").first.click()
        pg.wait_for_function("window.__nanotagQC.state() && window.__nanotagQC.state().times", timeout=20000)
        pg.wait_for_function("document.getElementById('qe-save').textContent === 'Confirm'", timeout=5000)
        assert not pg.locator("#qe-save").is_disabled()
        pg.keyboard.press("Enter")
        pg.wait_for_function("/Confirmed/.test(document.getElementById('qe-msg').textContent)", timeout=10000)
        assert pg.locator("#qe-save").text_content() == "Save" and pg.locator("#qe-save").is_disabled()
        pg.keyboard.press("Escape")
        assert pg.evaluate("document.querySelectorAll('.qc-card.review').length") == n - 1
        assert "The QC corrections of" in pg.locator("#qc-corr").inner_text(), "QC opened the corrected set"
        assert not errors, "browser errors:\n" + "\n".join(errors)
        b.close()
    print("  [browser] NN form shows each algorithm's checkpoints with its default; QC: Show review required, Confirm (Enter)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromium", default=None)
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="nanotag_algo_"))
    srv = R.Server("algo", PORT).start()
    try:
        exp, recs, sid, n_total = B.build(srv, tmp)
        s = srv.session()
        check_checkpoints(srv, s, tmp)
        nn2, ids, n_rr = check_nn2(srv, s, exp, sid)
        check_review(srv, s, exp, nn2, ids, n_rr)
        # NN1 still runs as before (its default checkpoint, no review_required)
        ms = models(srv, s)
        st = run_nn(srv, s, exp, sid, "NN1", ms["best_opt_strict"]["id"])
        assert st["name"].startswith("NN1 · best_opt_strict · on Tags · ") and st["n_events"] == n_total, st
        assert srv.py(f"from nanotag import annotations as A; print(sum(e['review_required'] for e in A.list_events({st['id']})))") == "0"
        print("  NN1: runs as before on the same windows (no review_required)")
        check_browser(srv, exp, nn2, args.chromium)
        print("\nALGORITHMS TEST PASSED")
    finally:
        srv.stop()
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
