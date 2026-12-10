"""export-snippets (0.1.32): the signal around each event of a set with its points, for tuning Fix.

    python tests/snippets_test.py

A synthetic experiment (browser_test.build), its set copied to QC_corrected_Tags with some points moved
(like a QC checker), then `nanotag-admin export-snippets` by name and by id, with --n, --modified-only
and --no-fix. Checks: the events and their points, which points moved and where from, the saved signal
against the display store, and Fix rerun on the saved signal against Fix's guesses in the file.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import browser_test as B        # noqa: E402
import release_test as R        # noqa: E402
from nanotag import fixer, snippets  # noqa: E402

PORT = 8178


def cli(srv, *args):
    code = f"import sys; from nanotag import cli; cli.main({list(args)!r})"
    return srv.py(code)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="nanotag_snip_"))
    srv = R.Server("snip", PORT).start()
    try:
        exp, recs, sid, n = B.build(srv, tmp)
        cid = int(srv.py(f"from nanotag import corrections as CO; print(CO.make_corrected({sid}, 'jake')[0]['id'])").strip().splitlines()[-1])
        # move points of every 3rd event in the corrected set, like a checker
        moved = json.loads(srv.py(f"""
import json
from nanotag.db import db, rows
with db() as con:
    ev = rows(con, "SELECT id, source_event_id FROM events WHERE set_id={cid} AND deleted=0 ORDER BY id")
    ids = [e["id"] for e in ev[::3]]
    for i in ids:
        con.execute("UPDATE events SET entry_peak_t=window_start+0.31, exit_peak_t=window_end-0.29, updated_by='jake' WHERE id=?", (i,))
print(json.dumps(ids))
""").strip().splitlines()[-1])
        out1 = tmp / "a.zip"
        o = cli(srv, "export-snippets", "QC_corrected_Tags", "--n", "0", "--out", str(out1))
        assert "SNIPPETS=" in o and "sudo cp" in o, o
        head, evs = snippets.load(out1)
        assert head["format"] == "nanotag-snippets 1" and head["set"]["qc_of"]["name"] == "Tags", head["set"]
        assert len(evs) == n and head["n_events_in_set"] == n, (len(evs), n)
        assert set(head["fix_params"]) >= {"SPIKE_S", "BASE_S"}
        byid = {e["id"]: e for e in evs}
        for i in moved:
            e = byid[i]
            assert set(e["moved"]) == {"entry_peak_t", "exit_peak_t"}, e["moved"]
            assert e["source"] and abs(e["times"]["entry_peak_t"] - e["window"][0] - 0.31) < 1e-6
            assert e["source"]["times"]["entry_peak_t"] != e["times"]["entry_peak_t"]
        assert all(not e["moved"] for e in evs if e["id"] not in moved)
        # the signal: same as the display store, averaged to 2 kHz
        e = evs[0]
        assert abs(e["fs"] - 2000) < 1e-6 and e["channels"][2]["units"]
        ref = json.loads(srv.py(f"""
import json, numpy as np
from nanotag import store
from nanotag.db import db, one
with db() as con:
    r = one(con, "SELECT * FROM recordings WHERE id={e['recording_id']}")
a = store.group_attrs(r["zarr_path"])
x, y, _ = store.read_window(r["zarr_path"], int(r["role_elec"]), {e['t0']} - 0.01, {e['t0']} + 0.5, float(r["display_fs"]),
                            int(r["display_n"]), a.get("levels", []), a.get("pyramid_factor", 10), budget=100000)
print(json.dumps([list(map(float, x)), list(map(float, y))]))
""").strip().splitlines()[-1])
        x, y = np.array(ref[0]), np.array(ref[1])
        for j in (10, 300, 900):
            tj = e["t"][j]
            m = np.abs(x - tj) <= 0.5 * (1 / 2000) + 1e-9
            assert abs(e["elec"][j] - y[m].mean()) <= 3 * e["scale"][2][1] + 1e-6 * abs(y[m].mean()), (j, e["elec"][j], y[m].mean())
        assert np.isfinite(e["opt"]).all() and np.isfinite(e["optref"]).all()
        # Fix rerun on the saved 2 kHz signal agrees with Fix's guesses on the full-rate signal
        worst = {}
        for e in evs:
            assert "times" in e["fix"], e["fix"]
            g = fixer.guess(e["t"], e["opt"], e["elec"], e["fs"], e["window"][0], e["window"][1], "all", {})["times"]
            for f in ("event_start", "event_end", "entry_peak_t", "exit_peak_t"):
                worst[f] = max(worst.get(f, 0), abs(g[f] - e["fix"]["times"][f]))
        assert all(v < 0.004 for v in worst.values()), worst
        print(f"  {len(evs)} events; Fix on the saved signal vs on the server, worst: " +
              ", ".join(f"{k} {1000 * v:.1f} ms" for k, v in worst.items()))
        # --modified-only, --n, by id, --no-fix; the default file name in <data>/exports
        o = cli(srv, "export-snippets", str(cid), "--modified-only", "--n", "5", "--no-fix")
        path = Path(o.split("SNIPPETS=")[1].split()[0])
        assert path.parent.name == "exports" and path.name.startswith(f"snippets-{cid}-QC_corrected_Tags"), path
        head2, evs2 = snippets.load(path)
        assert len(evs2) == 5 and all(e["moved"] for e in evs2) and all("fix" not in e for e in evs2)
        assert head2["modified_only"]
        # a name in two experiments asks for the id
        srv.py(f"""
from nanotag.db import db
with db() as con:
    x = con.execute("INSERT INTO experiments (name, created_by, created_at) VALUES ('Other', 'admin', 0)").lastrowid
    con.execute("INSERT INTO annotation_sets (experiment_id, name, kind, formula, created_by, created_at) "
                "VALUES (?, 'Tags', 'manual', 'tagger', 'admin', 0)", (x,))
""")
        try:
            cli(srv, "export-snippets", "Tags")
            raise AssertionError("an ambiguous name should be refused")
        except RuntimeError as ex:
            assert "2 sets are called 'Tags'" in str(ex) and "give the id" in str(ex), ex
        print("SNIPPETS TEST PASSED")
    finally:
        srv.stop()
        shutil.rmtree(srv.data, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
