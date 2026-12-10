"""Quality control of an annotation set: flags, ordering, the signal around an event, saving moved points.

The QC page (web.py: /experiments/<id>/qc) lists every event of a set, suspicious ones first, and opens a
quick editor on one event. Everything here goes through annotations.py, the same as the Tagger: saving
moved points is annotations.update_event with the values read from the display store at the new times
(exactly what the Tagger's guide drags do), so conflict checks ("changed by X"), the edit history and
"editing un-suppresses" are shared.

Flags (QC_RULES):
  review   the algorithm that made the event (NN2) was unsure about it (review_required, 0.1.25); a save
           or Confirm in the QC editor clears it
  red      entry spike (E1/E2) in the second half of the event's window
           exit spike (E3/E4) in the first half of the window
  warning  landmarks out of order (O1 > O2 > O3 or E1 > E2 > E3 > E4)
           not fully tagged (window only, or some points missing)
(A landmark outside the window is not a flag: windows are often drawn tight.)
Modified in QC (0.1.24): saves made in the QC editor are recorded with action 'qc' (Tagger edits stay
'update'). An event is "modified" when one of its points or window edges differs from where it was before
its first QC edit; "modified by" names the last person who saved it in QC. Edits made before 0.1.24 can't
be told apart, so 'update' edits older than site_meta.qc_tracking_since count as QC edits too.
With a clustering run ("Send to QC" from a report) each event also gets its distance from its cluster's
median (the mean difference of its feature ranks from the cluster's median ranks, 0..1): after the red
and warning flags, the events farthest from their cluster median come first.
"""
import math

import numpy as np

from . import annotations as A
from . import legacy
from . import store
from .db import db, jload, one, rows

OPT = [("O1", "event_start"), ("O2", "event_plateau"), ("O3", "event_end")]
ELEC = [("E1", "entry_base_t"), ("E2", "entry_peak_t"), ("E3", "exit_peak_t"), ("E4", "exit_base_t")]
POINTS = OPT + ELEC
WINDOW = [("W0", "window_start"), ("W1", "window_end")]
# moving a point re-reads the values under it, like the Tagger's guide drags
OPT_VAL = {"event_start": ("optical_base", "opticalre_base"), "event_plateau": ("optical_rise", "opticalre_rise"),
           "event_end": ("optical_end", "opticalre_end")}
ELEC_VAL = {"entry_base_t": "entry_base", "entry_peak_t": "entry_peak", "exit_peak_t": "exit_peak",
            "exit_base_t": "exit_base"}
MOVABLE = [f for _, f in POINTS + WINDOW]
LABEL = {f: lab for lab, f in POINTS} | {"window_start": "window start", "window_end": "window end"}
QC_RULES = ("red: entry spike in the second half of the window; exit spike in the first half. "
            "review required: the algorithm (NN2) was unsure; Save or Confirm clears it. "
            "warning: landmarks out of order; not fully tagged.")


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def span(e):
    """The event's window (window_start..window_end), else the span of its landmarks."""
    a, b = _num(e.get("window_start")), _num(e.get("window_end"))
    if a is not None and b is not None and b > a:
        return a, b, True
    ts = [t for t in (_num(e.get(f)) for _, f in POINTS) if t is not None]
    return (min(ts), max(ts), False) if len(ts) >= 2 and max(ts) > min(ts) else (None, None, False)


def flags(e):
    """[(level, text)] for one event; level 'red', 'review' or 'warn'."""
    out = []
    if e.get("review_required"):
        note = (e.get("review_note") or "").strip()
        out.append(("review", "review required" + (f": {note}" if note and note != "review required" else "")))
    a, b, has_win = span(e)
    t = {lab: _num(e.get(f)) for lab, f in POINTS}
    if a is not None:
        mid = (a + b) / 2.0
        entry = [t[x] for x in ("E1", "E2") if t[x] is not None]
        exit_ = [t[x] for x in ("E3", "E4") if t[x] is not None]
        if entry and max(entry) > mid:
            out.append(("red", "entry spike in the second half of the window"))
        if exit_ and min(exit_) < mid:
            out.append(("red", "exit spike in the first half of the window"))
    for group in (OPT, ELEC):
        got = [(lab, t[lab]) for lab, _ in group if t[lab] is not None]
        bad = [f"{got[i + 1][0]} before {got[i][0]}" for i in range(len(got) - 1) if got[i + 1][1] < got[i][1]]
        if bad:
            out.append(("warn", "out of order: " + ", ".join(bad)))
    n = sum(1 for v in t.values() if v is not None)
    if n == 0:
        out.append(("warn", "not tagged (window only)"))
    elif n < len(POINTS):
        out.append(("warn", f"partly tagged ({n} of {len(POINTS)} points)"))
    return out


def run_suspicious(runs):
    """{run id: (events with a flag, events with a red flag)} among the events each run clustered, as they
    are now (deleted events left out). For the Reports page."""
    ids = [int(r["id"]) for r in runs]
    out = {i: (0, 0) for i in ids}
    if not ids:
        return out
    with db() as con:
        evs = rows(con, f"SELECT l.run_id AS _run, e.* FROM cluster_labels l JOIN events e ON e.id = l.event_id "
                        f"WHERE l.run_id IN ({','.join('?' * len(ids))}) AND e.deleted = 0", ids)
    for e in evs:
        fl = flags(e)
        if fl:
            n, red = out[e["_run"]]
            out[e["_run"]] = (n + 1, red + (1 if any(lv == "red" for lv, _ in fl) else 0))
    return out


def derived(e, formula):
    d = legacy.derived_for(e, formula)
    return {k: (None if _num(v) is None else float(v)) for k, v in d.items()}


# ------------------------------------------------------------------ modified in QC
def qc_since():
    """Edits ('update') older than this count as QC edits: before 0.1.24 the two weren't told apart."""
    try:
        with db() as con:
            r = one(con, "SELECT value FROM site_meta WHERE key='qc_tracking_since'")
        return float(r["value"]) if r else 0.0
    except Exception:       # noqa: BLE001  (a database from before schema v6)
        return 0.0


def _counted(h, since):
    return h["action"] == "qc" or (h["action"] == "update" and (h["at"] or 0) < since)


def _differs(a, b):
    a, b = _num(a), _num(b)
    if a is None or b is None:
        return (a is None) != (b is None)
    return abs(a - b) > 1e-9


def qc_mods(events, set_id=None):
    """{event id: what QC changed} for the events (dicts as stored) that were saved in the QC editor:
    modified (a point or window edge differs from before the first QC edit), by / at (the last QC save),
    editors [{user, at}] (everyone who saved it in QC, last save of each, oldest first), original
    {field: time before QC} and changes [{field, label, from, to, d_ms, by, at}] for the fields that differ.
    Events never saved in QC are left out."""
    evs = {int(e["id"]): e for e in events}
    if not evs:
        return {}
    since = qc_since()
    cols = "SELECT event_id, action, username, at, before_json, after_json FROM event_history"
    with db() as con:
        if set_id is not None:
            hs = rows(con, f"{cols} WHERE set_id=? AND action IN ('qc', 'update') ORDER BY id", (int(set_id),))
        else:
            ids = list(evs)
            hs = rows(con, f"{cols} WHERE event_id IN ({','.join('?' * len(ids))}) "
                           f"AND action IN ('qc', 'update') ORDER BY id", ids)
    by_ev = {}
    for h in hs:
        if h["event_id"] in evs:
            by_ev.setdefault(h["event_id"], []).append(h)
    out = {}
    for eid, hl in by_ev.items():
        first = next((i for i, h in enumerate(hl) if _counted(h, since)), None)
        if first is None:
            continue
        e = evs[eid]
        orig = {f: _num(e.get(f)) for f in MOVABLE}
        orig_all = {}                           # every field those edits touched (times and values)
        for h in reversed(hl[first:]):          # undo every edit since the first QC edit
            before = jload(h["before_json"], {}) or {}
            for f in MOVABLE:
                if f in before:
                    orig[f] = _num(before[f])
            orig_all.update(before)
        counted = [h for h in hl[first:] if _counted(h, since)]
        last = {}
        for h in counted:
            last[h["username"] or "?"] = h["at"]
        changes = []
        for f in MOVABLE:
            cur = _num(e.get(f))
            if not _differs(orig[f], cur):
                continue
            who = next((h for h in reversed(counted) if f in (jload(h["after_json"], {}) or {})), None)
            changes.append({"field": f, "label": LABEL[f], "from": orig[f], "to": cur,
                            "d_ms": None if orig[f] is None or cur is None else round((cur - orig[f]) * 1000.0, 3),
                            "by": who["username"] if who else None, "at": who["at"] if who else None})
        out[eid] = {"modified": bool(changes), "by": counted[-1]["username"], "at": counted[-1]["at"],
                    "editors": [{"user": u, "at": t} for u, t in sorted(last.items(), key=lambda x: x[1])],
                    "original": {c["field"]: c["from"] for c in changes}, "changes": changes,
                    "first_at": hl[first]["at"], "original_all": orig_all}
    return out


# ------------------------------------------------------------------ distance from the cluster median
def cluster_distances(run, k, set_id):
    """{db event id: (cluster, distance from its cluster's median ranks)} for the run's events of this set."""
    from . import report_views as RV
    import pandas as pd
    from pathlib import Path
    pooled = pd.read_csv(Path(run["out_dir"]) / "pooled_cluster_labels.csv")
    feats = [x for x in pooled.columns if x not in ("source_file", "source_row", "cluster")]
    ranks = RV.feature_ranks(pooled, feats)
    labels = RV.labels_at(run, k)
    pes = RV.pooled_events(run)
    out = {}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for c in range(int(k)):
            idx = np.flatnonzero(labels == c)
            if not len(idx):
                continue
            med = np.nanmedian(ranks[idx], axis=0)
            dist = np.nanmean(np.abs(ranks[idx] - med), axis=1)
            for i, d in zip(idx, dist):
                pe = pes[int(i)]
                if pe.get("db_event_id") and pe.get("set_id") == set_id:
                    out[int(pe["db_event_id"])] = (c, None if not np.isfinite(d) else round(float(d), 4))
    return out


# ------------------------------------------------------------------ the album
def event_list(set_id, run=None, k=None):
    """Every (not deleted) event of the set, in QC order, with what the album and editor show."""
    s = A.get_set(set_id)
    with db() as con:
        recs = {r["id"]: r for r in rows(con, "SELECT id, file_name, condition FROM recordings WHERE experiment_id=?",
                                         (s["experiment_id"],))}
    events = A.list_events(set_id)
    dist = {}
    if run is not None:
        ids = {int(x) for x in jload(run["set_ids_json"], [])}
        if int(set_id) in ids:
            dist = cluster_distances(run, k, set_id)
        else:       # a QC_corrected_ set, the run clustered its original: by the event each was copied from
            s = A.get_set(set_id)
            d0 = cluster_distances(run, k, int(s.get("qc_of_set_id") or 0))
            dist = {e["id"]: d0[e["source_event_id"]] for e in events if e.get("source_event_id") in d0}
    mods = qc_mods(events, set_id)
    out = []
    for e in events:
        fl = flags(e)
        c, dd = dist.get(e["id"], (None, None))
        md = mods.get(e["id"]) or {}
        out.append({
            "id": e["id"], "event_no": e["event_no"], "rec": e["recording_id"],
            "file": recs.get(e["recording_id"], {}).get("file_name", ""),
            "flags": [{"level": lv, "text": tx} for lv, tx in fl],
            "red": sum(1 for lv, _ in fl if lv == "red"), "warn": sum(1 for lv, _ in fl if lv == "warn"),
            "review": sum(1 for lv, _ in fl if lv == "review"),
            "suppressed": int(e.get("suppressed") or 0), "suppress_reason": e.get("suppress_reason"),
            "marked": int(e.get("marked") or 0), "mark_note": e.get("mark_note"),
            "reviewed": bool(e.get("reviewed_at")), "reviewed_by": e.get("reviewed_by"),
            "cluster": c, "dist": dd, "version": e["version"],
            "modified": bool(md.get("modified")), "modified_by": md.get("by") if md.get("modified") else None,
            "editors": md.get("editors") if md.get("modified") else None,
        })
    out.sort(key=lambda r: (-r["red"], -r["review"], -r["warn"], -(r["dist"] if r["dist"] is not None else -1.0),
                            r["file"], r["event_no"] if r["event_no"] is not None else 1e18, r["id"]))
    return out


# ------------------------------------------------------------------ one event
def _rec(rec_id):
    with db() as con:
        return one(con, "SELECT * FROM recordings WHERE id=?", (int(rec_id),))


def event_detail(e, formula):
    rec = _rec(e["recording_id"])
    return {"id": e["id"], "event_no": e["event_no"], "rec": e["recording_id"], "file": rec["file_name"] if rec else "",
            "version": e["version"], "times": {f: _num(e.get(f)) for f in MOVABLE},
            "values": {f: _num(e.get(f)) for f in ("optical_base", "optical_rise", "optical_end", "opticalre_base",
                                                     "opticalre_rise", "opticalre_end", "entry_base", "entry_peak",
                                                     "exit_peak", "exit_base")},
            "derived": derived(e, formula), "flags": [{"level": lv, "text": tx} for lv, tx in flags(e)],
            "suppressed": int(e.get("suppressed") or 0), "suppress_reason": e.get("suppress_reason"),
            "marked": int(e.get("marked") or 0), "mark_note": e.get("mark_note"),
            "reviewed": bool(e.get("reviewed_at")), "updated_by": e.get("updated_by"),
            "review_required": int(e.get("review_required") or 0), "review_note": e.get("review_note"),
            "qc": qc_mods([e]).get(e["id"])}


def trace(e, t0=None, t1=None, points=1600, compact=False):
    """The three channels between t0 and t1 (default: the event's window and half its length on each side)."""
    rec = _rec(e["recording_id"])
    if not rec or rec["status"] != "ready" or not rec["zarr_path"]:
        return None
    a, b, _ = span(e)
    if a is None:
        return None
    if t0 is None or t1 is None or not (t1 > t0):
        w = max(b - a, 0.01)
        t0, t1 = a - 0.5 * w, b + 0.5 * w
    t0, t1 = max(0.0, float(t0)), min(float(rec["duration"]), float(t1))
    attrs = store.group_attrs(rec["zarr_path"])
    fs, n = float(rec["display_fs"]), int(rec["display_n"])
    chans = {int(x["index"]): x for x in (jload(rec["channels_json"], []) or attrs.get("channels", []))}
    out = []
    for role, ch in (("opt", rec["role_opt"]), ("optref", rec["role_optref"]), ("elec", rec["role_elec"])):
        if ch is None:
            continue
        x, y, _ = store.read_window(rec["zarr_path"], int(ch), t0, t1, fs, n, attrs.get("levels", []),
                                    attrs.get("pyramid_factor", 10), budget=points)
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        c_ = chans.get(int(ch), {})
        tr = {"role": role, "name": c_.get("name", f"ch{ch}"), "units": c_.get("units", "")}
        fin = np.isfinite(y)
        if compact:
            lo_, hi_ = (float(y[fin].min()), float(y[fin].max())) if fin.any() else (0.0, 1.0)
            q = np.where(fin, np.round((y - lo_) / ((hi_ - lo_) or 1.0) * 999), -1).astype(int)
            tr.update(x0=float(x[0]) if len(x) else t0, x1=float(x[-1]) if len(x) else t1, lo=lo_, hi=hi_, q=q.tolist())
        else:
            tr.update(t=[round(float(v), 6) for v in x],          # 6 significant digits: half the bytes
                      y=[float(f"{v:.6g}") if f else None for v, f in zip(y, fin)])
        out.append(tr)
    return {"t0": t0, "t1": t1, "channels": out}


def values_for(e, times):
    """The fields to save when points move to `times` ({field: time}): the times and the values under them."""
    rec = _rec(e["recording_id"])
    fs, n = float(rec["display_fs"]), int(rec["display_n"])
    upd = {}
    for f, t in times.items():
        if f not in MOVABLE:
            continue
        t = _num(t)
        if t is None:
            continue
        t = min(max(t, 0.0), float(rec["duration"]))
        if _num(e.get(f)) is not None and abs(_num(e.get(f)) - t) < 1e-9:
            continue
        upd[f] = t
        if f in OPT_VAL:
            vo, vr = OPT_VAL[f]
            upd[vo] = float(store.values_at(rec["zarr_path"], int(rec["role_opt"]), [t], fs, n)[0])
            upd[vr] = float(store.values_at(rec["zarr_path"], int(rec["role_optref"]), [t], fs, n)[0])
        elif f in ELEC_VAL:
            upd[ELEC_VAL[f]] = float(store.values_at(rec["zarr_path"], int(rec["role_elec"]), [t], fs, n)[0])
    return upd


def preview(e, times, formula):
    """What the event would be with its points at `times` (nothing saved): values, measures and flags."""
    e2 = dict(e)
    e2.update(values_for(e, times))
    e2["derived_json"] = None
    e2.pop("derived", None)
    return {"derived": derived(e2, formula), "flags": [{"level": lv, "text": tx} for lv, tx in flags(e2)],
            "times": {f: _num(e2.get(f)) for f in MOVABLE}}


def save(e, times, version, user, formula):
    """Save moved points (a QC edit). A save, or a Save with nothing moved ("Confirm"), of an event the
    algorithm was unsure about clears review_required: a person has checked it."""
    upd = values_for(e, times)
    changed = False
    if upd:
        e = A.update_event(e["id"], upd, version, user, action="qc")
        changed = True
    elif e.get("review_required") and version is not None and int(e["version"]) != int(version):
        raise A.ConflictError(f"This event was changed by {e['updated_by']} — reloaded the latest version.")
    if e.get("review_required"):
        A.clear_review(e["id"], user)
        changed = True
    return event_detail(A.get_event(e["id"]), formula), changed
