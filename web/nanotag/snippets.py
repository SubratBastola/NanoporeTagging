"""export-snippets: the signal around each event of a set, with its landmarks, in one small file (0.1.32).

    sudo nanotag-admin export-snippets SET [--n 300] [--modified-only] [--fs 2000] [--no-fix] [--out FILE]

SET is a set's id or its exact name. Made to tune Fix (fixer.py) on hand-checked events away from the
server: for every event it keeps
  - the optical, opt-ref and electrical display signal (what the QC editor shows) over the stretch Fix reads
    (the window, a margin and the ranges its levels and spikes need), averaged down to --fs (default
    2000 Hz; the display signal is filtered at 100 Hz, so nothing is lost) and stored as int16 with a scale
    and offset per channel (steps of 1/65535 of the stretch's range);
  - the event's landmark times and values, window, QC state (reviewed, suppressed, marked, review
    required) and who changed it last;
  - for a QC_corrected_ set (or any copy), the times of the event it came from ("source": for a
    QC_corrected_ NN set, the NN's own guesses), and which points differ;
  - Fix all's guess on the full-rate signal (unless --no-fix) and Fix's settings.

The file is a .zip with events.json (one entry per event) and signals.npz (s<i>: int16 array, 3 x n, rows
optical, opt-ref, electrical; a missing channel is all -32768). Value = offset + scale x (q + 32767).
"""
import io
import json
import math
import random
import time
import zipfile
from pathlib import Path

import numpy as np

from . import fixer, store
from .db import EVENT_FIELDS, db, jload, one, rows

ROLES = ("opt", "optref", "elec")
MISSING = -32768
MAX_SNIP_S = 60.0
TIME_F = ("window_start", "window_end") + fixer.OPT_F + fixer.ELEC_F


def find_set(ref):
    """The set given by id or exact name (an error lists the matches when a name is in several experiments)."""
    with db() as con:
        if str(ref).strip().isdigit():
            s = one(con, "SELECT s.*, x.name AS exp_name FROM annotation_sets s JOIN experiments x "
                         "ON x.id = s.experiment_id WHERE s.id=?", (int(ref),))
            if s:
                return s
        hits = rows(con, "SELECT s.*, x.name AS exp_name FROM annotation_sets s JOIN experiments x "
                         "ON x.id = s.experiment_id WHERE s.name=?", (str(ref),))
    if not hits:
        raise ValueError(f"no annotation set {ref!r} (give its id or exact name; the 📚 Annotation sets page "
                         f"lists them, the id is in the address of its QC page: set=…)")
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} sets are called {ref!r}; give the id instead:\n" +
                         "\n".join(f"  {h['id']}  in {h['exp_name']}" for h in hits))
    return hits[0]


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _q(y):
    y = np.asarray(y, dtype=float)
    fin = np.isfinite(y)
    if not fin.any():
        return np.full(len(y), MISSING, np.int16), 0.0, 1.0
    lo, hi = float(y[fin].min()), float(y[fin].max())
    scale = (hi - lo) / 65534.0 or 1.0
    q = np.where(fin, np.round((y - lo) / scale) - 32767, MISSING)
    return np.clip(q, -32767, 32767).astype(np.int16), lo, scale


def export(ref, out, n=300, modified_only=False, fs_out=2000.0, with_fix=True, seed=1, log=print):
    s = find_set(ref)
    with db() as con:
        evs = rows(con, "SELECT * FROM events WHERE set_id=? AND deleted=0 ORDER BY recording_id, window_start",
                   (s["id"],))
        recs = {r["id"]: r for r in rows(con, "SELECT * FROM recordings WHERE experiment_id=? OR id IN "
                                              "(SELECT DISTINCT recording_id FROM events WHERE set_id=?)",
                                         (s["experiment_id"], s["id"]))}
        src_ids = [e["source_event_id"] for e in evs if e.get("source_event_id")]
        src = {}
        for i in range(0, len(src_ids), 500):
            part = src_ids[i:i + 500]
            for r in rows(con, f"SELECT * FROM events WHERE id IN ({','.join('?' * len(part))})", part):
                src[r["id"]] = r
        src_set = None
        if s.get("qc_of_set_id") and s["qc_of_set_id"] > 0:
            src_set = one(con, "SELECT id, name FROM annotation_sets WHERE id=?", (s["qc_of_set_id"],))

    def changed(e):
        o = src.get(e.get("source_event_id"))
        if not o:
            return []
        return [f for f in TIME_F if (_num(e.get(f)) is None) != (_num(o.get(f)) is None)
                or (_num(e.get(f)) is not None and abs(_num(e[f]) - _num(o[f])) > 5e-5)]

    pool = [e for e in evs if changed(e)] if modified_only else list(evs)
    total = len(pool)
    if n and len(pool) > n:
        pool = sorted(random.Random(seed).sample(pool, n), key=lambda e: (e["recording_id"], e["window_start"] or 0))
    log(f"Set {s['id']} {s['name']!r} in {s['exp_name']!r}: {len(evs)} events"
        + (f", {total} with points moved from {src_set['name']!r}" if src_set and modified_only else "")
        + f"; exporting {len(pool)}" + (" with Fix's guesses" if with_fix else ""))
    meta, arrays, skipped, t_start = [], {}, [], time.time()
    attrs_cache = {}
    for k, e in enumerate(pool):
        rec = recs.get(e["recording_id"])
        if not rec or rec["status"] != "ready" or not rec["zarr_path"]:
            skipped.append((e["id"], "recording not ready"))
            continue
        cur = {f: _num(e.get(f)) for f in TIME_F}
        try:
            a, b, t0, t1 = fixer.region(cur, float(rec["duration"]))
        except fixer.FixError as ex:
            skipped.append((e["id"], str(ex)))
            continue
        if t1 - t0 > MAX_SNIP_S:
            skipped.append((e["id"], f"longer than {MAX_SNIP_S:.0f} s"))
            continue
        g = rec["zarr_path"]
        if g not in attrs_cache:
            attrs_cache[g] = store.group_attrs(g)
        attrs = attrs_cache[g]
        fs, ntot = float(rec["display_fs"]), int(rec["display_n"])
        kblk = max(1, int(round(fs / fs_out)))
        chans = {int(x["index"]): x for x in (jload(rec["channels_json"], []) or attrs.get("channels", []))}
        qs, scales, names, x0 = [], [], [], None
        nmin = None
        raw = []
        for role in ROLES:
            ch = rec.get("role_" + role)
            if ch is None:
                raw.append(None)
                names.append(None)
                continue
            x, y, _ = store.read_window(g, int(ch), t0, t1, fs, ntot, attrs.get("levels", []),
                                        attrs.get("pyramid_factor", 10), budget=int((t1 - t0) * fs) + 10)
            x, y = np.asarray(x, float), np.asarray(y, float)
            m = len(y) // kblk * kblk
            if x0 is None and m:
                x0 = float(x[:kblk].mean())
            y = y[:m].reshape(-1, kblk).mean(1) if m else y[:0]
            raw.append(y)
            nmin = len(y) if nmin is None else min(nmin, len(y))
            c_ = chans.get(int(ch), {})
            names.append({"index": int(ch), "name": c_.get("name", f"ch{ch}"), "units": c_.get("units", "")})
        if not nmin:
            skipped.append((e["id"], "no signal"))
            continue
        for y in raw:
            if y is None:
                qs.append(np.full(nmin, MISSING, np.int16))
                scales.append([0.0, 1.0])
            else:
                q, lo, sc = _q(y[:nmin])
                qs.append(q)
                scales.append([lo + 32767 * sc, sc])     # value = offset + scale * q  (offset at q = 0)
        i = len(meta)
        arrays[f"s{i}"] = np.stack(qs)
        o = src.get(e.get("source_event_id"))
        item = {
            "i": i, "id": e["id"], "event_no": e.get("event_no"), "file": rec["file_name"],
            "condition": rec.get("condition"), "recording_id": rec["id"],
            "t0": x0, "fs": fs / kblk, "n": int(nmin), "display_fs": fs, "channels": names,
            "scale": [[lo_, sc] for lo_, sc in scales],
            "window": [a, b], "times": {f: cur[f] for f in TIME_F},
            "values": {f: _num(e.get(f)) for f in EVENT_FIELDS if f not in TIME_F and f != "event_no"
                       and _num(e.get(f)) is not None},
            "qc": {"reviewed": bool(e.get("reviewed_at")), "reviewed_by": e.get("reviewed_by"),
                   "suppressed": bool(e.get("suppressed")), "marked": bool(e.get("marked")),
                   "mark_note": e.get("mark_note"), "review_required": bool(e.get("review_required")),
                   "review_note": e.get("review_note")},
            "updated_by": e.get("updated_by"), "updated_at": e.get("updated_at"), "created_by": e.get("created_by"),
            "source": ({"id": o["id"], "times": {f: _num(o.get(f)) for f in TIME_F}} if o else None),
            "moved": changed(e),
        }
        if with_fix:
            try:
                r = fixer.fix(e, "all")
                item["fix"] = {"times": r["times"], "notes": r["notes"], "text": r["text"]}
            except fixer.FixError as ex:
                item["fix"] = {"error": str(ex)}
        meta.append(item)
        if (k + 1) % 100 == 0:
            log(f"  {k + 1} / {len(pool)} ({time.time() - t_start:.0f} s)")
    head = {"format": "nanotag-snippets 1", "made": time.strftime("%Y-%m-%d %H:%M:%S"),
            "set": {"id": s["id"], "name": s["name"], "experiment": s["exp_name"], "kind": s.get("kind"),
                    "formula": s.get("formula"), "algorithm": s.get("algorithm"),
                    "qc_of": src_set and {"id": src_set["id"], "name": src_set["name"]}},
            "n_events_in_set": len(evs), "modified_only": modified_only, "sample_seed": seed,
            "fix_params": fixer.params(), "skipped": skipped,
            "how": "value = scale[c][0] + scale[c][1] * q for q != -32768; time = t0 + i / fs; "
                   "rows: optical, opt-ref, electrical",
            "events": meta}
    from .config import cfg
    head["version"] = cfg().VERSION
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    tmp = out.with_suffix(out.suffix + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("events.json", json.dumps(head, indent=1))
        z.writestr("signals.npz", buf.getvalue())
    tmp.replace(out)
    try:
        out.chmod(0o644)
    except OSError:
        pass
    log(f"{len(meta)} events, {len(skipped)} skipped, {out.stat().st_size / 1e6:.1f} MB, {time.time() - t_start:.0f} s")
    return out, len(meta)


def load(path):
    """Read an export back: (head, [event dicts with 't' and 'opt', 'optref', 'elec' as float arrays])."""
    with zipfile.ZipFile(path) as z:
        head = json.loads(z.read("events.json"))
        npz = np.load(io.BytesIO(z.read("signals.npz")))
        out = []
        for m in head["events"]:
            q = npz[f"s{m['i']}"]
            d = dict(m)
            d["t"] = m["t0"] + np.arange(q.shape[1]) / m["fs"]
            for r, role in enumerate(ROLES):
                off, sc = m["scale"][r]
                y = off + sc * q[r].astype(float)
                y[q[r] == MISSING] = np.nan
                d[role] = y
            out.append(d)
    return head, out
