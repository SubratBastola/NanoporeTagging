"""Check that the editing Tagger is exactly the same in two releases.

    python tests/tagger_fingerprint.py OLD_RELEASE_FOLDER          (from the new release folder, inside the venv)
    e.g.  python tests/tagger_fingerprint.py /opt/nanotag/releases/0.1.16

Builds a throw-away data folder with synthetic recordings and events, then, with each release's code on the
same data, records a fingerprint of the editing Tagger (/tagger/):
  * its page, its layout and its callback graph exactly as the browser receives them (version number
    and per-start tokens taken out);
  * the figure it draws and the table it shows for every recording and set, one file and all files,
    in Zoom, Edit Points (with a selected event, long labels, author colors) and Add Event (pending click).
Any difference is listed and the check fails. Used for 0.1.17, whose cluster view is built from the
Tagger's own code: the editing Tagger had to stay exactly as it was.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def fingerprint(code_dir):
    """(run in a subprocess, with NANOTAG_DATA set) fingerprint of the Tagger of the code in code_dir."""
    sys.path.insert(0, str(code_dir))
    import plotly
    from flask_login import login_user
    from nanotag import annotations as A
    from nanotag import auth
    from nanotag import tagger as T
    from nanotag.config import cfg
    from nanotag.db import db, one, rows
    from nanotag.web import create_app

    app = create_app()
    ver = cfg().VERSION.encode()
    out = {}

    def h(x):
        return hashlib.sha256(json.dumps(x, sort_keys=True, cls=plotly.utils.PlotlyJSONEncoder).encode()).hexdigest()[:16]

    with app.test_client() as cl:
        cl.post("/login", data={"username": "admin", "password": "admin2025!!"},
                headers={"Referer": "http://localhost/experiments"})
        for path in ("/tagger/_dash-layout", "/tagger/_dash-dependencies"):
            d = cl.get(path).data.replace(ver, b"VER")
            out[path] = hashlib.sha256(d).hexdigest()[:16]
        body = cl.get("/tagger/", headers={"Referer": "http://localhost/experiments"}).data
        body = re.sub(rb'"end_id":"[^"]*"', b"", re.sub(rb'"csrf[^"]*"\s*:\s*"[^"]*"', b"", body)).replace(ver, b"VER")
        out["/tagger/ page"] = hashlib.sha256(body).hexdigest()[:16]
    with db() as con:
        recs = rows(con, "SELECT id, experiment_id FROM recordings WHERE status='ready' ORDER BY id")
        sets = rows(con, "SELECT id, experiment_id FROM annotation_sets ORDER BY id")
        admin = one(con, "SELECT * FROM users WHERE username='admin'")
    with app.test_request_context():
        login_user(auth.User(admin))
        for rec in recs:
            for s in [x for x in sets if x["experiment_id"] == rec["experiment_id"]]:
                ctx, _ = T.load_context(rec["id"], s["id"])
                ctx = json.loads(json.dumps(ctx))
                evs = T.fetch_events(ctx)
                for allf in (False, True):
                    segs = T.segments(ctx, allf)
                    vevs = T.view_events(ctx, segs, allf, evs)
                    for mode, opts, sel in (("zoom", [], None),
                                            ("edit", ["long", "author"], evs[0]["id"] if evs else None),
                                            ("add", [], None)):
                        win = T.default_view(segs)
                        fig, tmap = T.build_figure(ctx, segs, vevs, win, {},
                                                   {"stage": "optical", "optical_times": [win[0] + 1]},
                                                   [0, 2, 3], mode, sel, "long" in opts, None, "author" in opts,
                                                   8000, allf=allf)
                        out[f"figure rec {rec['id']} set {s['id']} {'all files' if allf else 'one file'} {mode}"] = \
                            h([fig.to_plotly_json(), tmap])
                    labels = {t["rec_id"]: t["label"] for t in T.experiment_tracks(ctx["exp_id"])} if allf else None
                    tr = T.table_rows(ctx, A.list_events(ctx["set_id"]) if allf else evs, file_labels=labels)
                    out[f"table rec {rec['id']} set {s['id']} {'all files' if allf else 'one file'}"] = \
                        h([tr, T.table_columns(tr, allf)])
    print(json.dumps(out, sort_keys=True))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--fingerprint":
        fingerprint(Path(sys.argv[2]))
        return
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    old = Path(sys.argv[1]).resolve()
    if not (old / "nanotag" / "tagger.py").exists():
        sys.exit(f"{old} is not a NanoTag release folder")
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT))
    import browser_test as B
    import release_test as R
    srv = R.Server("fp", 8173).start()
    tmp = Path(tempfile.mkdtemp(prefix="nanotag_fp_"))
    try:
        B.build(srv, tmp)                       # recordings, an annotation set with tagged events, windows
    finally:
        srv.stop()
    try:
        env = dict(os.environ, NANOTAG_DATA=str(srv.data), MPLBACKEND="Agg")
        res = {}
        for name, code in (("old", old), ("new", ROOT)):
            p = subprocess.run([sys.executable, __file__, "--fingerprint", str(code)], env=env, cwd=str(code),
                               capture_output=True, text=True, timeout=600)
            if p.returncode:
                sys.exit(f"fingerprint of the {name} release failed:\n{p.stderr[-3000:]}")
            res[name] = json.loads(p.stdout.strip().splitlines()[-1])
        diff = sorted(k for k in set(res["old"]) | set(res["new"]) if res["old"].get(k) != res["new"].get(k))
        print(f"{len(res['new'])} items compared ({sum(k.startswith('figure') for k in res['new'])} figures, "
              f"{sum(k.startswith('table') for k in res['new'])} tables, page, layout, callbacks)")
        if diff:
            print("DIFFERENT:\n  " + "\n  ".join(diff))
            sys.exit(1)
        print("EDITING TAGGER IDENTICAL")
    finally:
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
