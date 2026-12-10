"""QC corrections in their own set (0.1.28).

Every annotation set has at most one set of QC corrections, QC_corrected_<name>, which everyone who checks
the set in Quality control works on together. The set itself is never changed by QC: the first QC action
on it (moving a point, suppress, mark, delete, confirm, "reviewed") copies it to QC_corrected_<name> and
the action is applied there; from then on Quality control opens the corrected set. Its events remember
the event they came from (events.source_event_id) and the set remembers its original
(annotation_sets.qc_of_set_id; negative once the original is deleted). QC on a corrected set works on it
directly. A clone of a set (clone_set) is a set of its own and gets its own QC_corrected_ set.

split_existing() runs once, when the database is migrated to schema 8: NN sets that were checked in QC
before 0.1.28 (and so changed in place) are split. QC_corrected_<name> gets the set as it is (with the
edit history of those changes, so "modified by" still works there); the set goes back to how the algorithm
made it (every later change undone, events deleted since brought back, events added since removed,
QC state cleared), with a 'qc-split' entry in its history.
"""
import sqlite3
import time

from . import annotations as A
from .db import db, jdump, jload, now, one, rows, tx

PREFIX = "QC_corrected_"
CREATION = ("nn", "import", "create", "copy", "qc-copy", "clone")
STATE_COLS = ("suppressed", "suppress_reason", "marked", "mark_note", "reviewed_by", "reviewed_at",
              "review_required", "review_note", "algo_json")


def is_corrected(s):
    return bool(s) and s.get("qc_of_set_id") is not None


def corrected_of(set_id):
    with db() as con:
        return one(con, "SELECT * FROM annotation_sets WHERE qc_of_set_id=?", (int(set_id),))


def original_of(s):
    """The set a corrected set corrects (None if it isn't one, or the original was deleted)."""
    if not is_corrected(s) or s["qc_of_set_id"] <= 0:
        return None
    return A.get_set(int(s["qc_of_set_id"]))


def tree(sets):
    """The sets ordered so each set's QC corrections, then its clones, follow it; each gets 'depth' (0 for a
    set of its own) and 'parent' (the set id it corrects or was cloned from, when that is in the list)."""
    by_id = {s["id"]: s for s in sets}
    kids, roots = {}, []
    for s in sets:
        src = jload(s.get("source_json"), {}) or {}
        q = s.get("qc_of_set_id")
        par = q if q in by_id else (src.get("cloned_from") if q is None and src.get("cloned_from") in by_id else None)
        s["parent"] = par
        (kids.setdefault(par, []) if par else roots).append(s)
    out, seen = [], set()

    def walk(s, depth):
        if s["id"] in seen:
            return
        seen.add(s["id"])
        s["depth"] = depth
        out.append(s)
        for k in sorted(kids.get(s["id"], []), key=lambda x: (x.get("qc_of_set_id") is None, x["id"])):
            walk(k, depth + 1)
    for r in sorted(roots, key=lambda x: x["id"]):
        walk(r, 0)
    for s in sets:                          # (a loop of links can't happen, but never lose a set)
        if s["id"] not in seen:
            s["depth"] = 0
            out.append(s)
    return out


def mapped_event(corr_id, src_event_id):
    with db() as con:
        return one(con, "SELECT * FROM events WHERE set_id=? AND source_event_id=?", (int(corr_id), int(src_event_id)))


def _copy(set_id, new_name, user, kind, source, action, include_states, link_qc):
    """Copy the set's events (not deleted ones) into a new set; returns (new set id, {old id: new id})."""
    s = A.get_set(set_id)
    new_id = A.create_set(s["experiment_id"], A.unique_set_name(s["experiment_id"], new_name), user,
                          kind=kind, formula=s["formula"], source=source)
    evs = A.list_events(set_id)
    by_rec = {}
    for e in evs:
        by_rec.setdefault(e["recording_id"], []).append(e)
    pairs = {}
    for rec_id, lst in by_rec.items():
        ids = A.insert_events(new_id, rec_id, [
            {k: e.get(k) for k in list(A.EVENT_FIELDS) + list(A.EXTRA_FIELDS)} | {"derived": jload(e.get("derived_json"))}
            for e in lst], user, action=action)
        for e, nid in zip(lst, ids):
            pairs[e["id"]] = nid
    with db() as con, tx(con):
        for e in evs:
            nid = pairs[e["id"]]
            vals = {"source_event_id": e["id"]}
            if include_states:
                vals.update({k: e.get(k) for k in STATE_COLS if k in e})
            con.execute(f"UPDATE events SET {', '.join(f'{k}=?' for k in vals)} WHERE id=?", list(vals.values()) + [nid])
    if link_qc:
        # the claim: only one corrected set per set (unique index); a second one loses here and is removed
        try:
            with db() as con:
                con.execute("UPDATE annotation_sets SET qc_of_set_id=? WHERE id=?", (int(set_id), new_id))
        except sqlite3.IntegrityError:
            A.delete_set(new_id)
            raise
    return new_id, pairs


def make_corrected(set_id, user):
    """(QC_corrected_<name> of the set, created now?) - made by copying the set when it doesn't exist yet."""
    s = A.get_set(set_id)
    src = {k: v for k, v in (jload(s.get("source_json"), {}) or {}).items() if k not in ("cloned_from", "cloned_from_name")}
    name = PREFIX + s["name"]
    for i in range(120):
        ex = corrected_of(set_id)
        if ex:
            return ex, False
        with db() as con:
            busy = one(con, "SELECT id, source_json FROM annotation_sets WHERE experiment_id=? AND name=? AND qc_of_set_id IS NULL",
                       (s["experiment_id"], name))
        if busy and (jload(busy["source_json"], {}) or {}).get("qc_of") == s["id"] and i < 100:
            time.sleep(0.25)        # another request is copying this set right now: wait for it
            continue
        try:
            new_id, _p = _copy(set_id, PREFIX + s["name"], user, s["kind"],
                               src | {"qc_of": s["id"], "qc_of_name": s["name"]}, "qc-copy", True, True)
            return A.get_set(new_id), True
        except (sqlite3.IntegrityError, ValueError):
            # someone else is making it at the same moment (their copy holds the name, or claimed the set
            # first): theirs is the one, wait until it is claimed
            time.sleep(0.25)
    raise RuntimeError(f"QC_corrected_{s['name']} could not be made (another copy is still being made).")


def clone_set(set_id, name, user):
    """A copy of the set that is a set of its own (its own QC_corrected_ set later); same kind and formula,
    the algorithm it came from kept; each event remembers the event it was cloned from."""
    s = A.get_set(set_id)
    src = {k: v for k, v in (jload(s.get("source_json"), {}) or {}).items() if k not in ("qc_of", "qc_of_name")}
    new_id, _ = _copy(set_id, name, user, s["kind"], src | {"cloned_from": s["id"], "cloned_from_name": s["name"]},
                      "clone", False, False)
    return new_id


def target(e, s, user):
    """Where a QC action on event e (of set s) goes: (event, set, moved, conflict).
    moved: {set_id, event_id, created} when the action goes to the corrected set. conflict: the corrected
    set already existed, so the page is out of date (the action is not applied; the page reopens there)."""
    if is_corrected(s):
        return e, s, None, False
    corr = corrected_of(s["id"])
    if corr is not None:
        m = mapped_event(corr["id"], e["id"])
        return None, corr, {"set_id": corr["id"], "event_id": m["id"] if m else None, "created": False,
                            "name": corr["name"]}, True
    corr, created = make_corrected(s["id"], user)
    m = mapped_event(corr["id"], e["id"])
    if not created or m is None:
        return None, corr, {"set_id": corr["id"], "event_id": m["id"] if m else None, "created": False,
                            "name": corr["name"]}, True
    return m, corr, {"set_id": corr["id"], "event_id": m["id"], "created": True, "name": corr["name"]}, False


# ------------------------------------------------------------------ the one-time split (schema 8)
def _touched(set_id):
    with db() as con:
        h = one(con, f"SELECT COUNT(*) AS n FROM event_history WHERE set_id=? AND action NOT IN "
                     f"({','.join('?' * len(CREATION))})", (int(set_id),) + CREATION)
        c = one(con, "SELECT COUNT(*) AS n FROM event_history WHERE set_id=? AND action='create'", (int(set_id),))
        r = one(con, "SELECT COUNT(*) AS n FROM events WHERE set_id=? AND reviewed_at IS NOT NULL", (int(set_id),))
    return h["n"] + c["n"] + r["n"] > 0


def split_set(set_id, user="qc-split"):
    """Split one NN set changed in place: see the module docstring. Returns a report dict."""
    s = A.get_set(set_id)
    corr_id, pairs = _copy(set_id, PREFIX + s["name"], user, s["kind"],
                           (jload(s.get("source_json"), {}) or {}) | {"qc_of": s["id"], "qc_of_name": s["name"],
                                                                     "split_from_in_place_qc": True},
                           "qc-copy", True, True)
    t = now()
    n_restored = n_undeleted = n_removed = 0
    with db() as con, tx(con):
        evs = rows(con, "SELECT * FROM events WHERE set_id=?", (int(set_id),))
        hist = {}
        for h in rows(con, "SELECT * FROM event_history WHERE set_id=? ORDER BY id", (int(set_id),)):
            hist.setdefault(h["event_id"], []).append(h)
        cols = set(evs[0].keys()) if evs else set()
        for e in evs:
            hl = hist.get(e["id"], [])
            # the changes after the event was made, copied to the corrected event so "modified by" works there
            post = [h for h in hl if h["action"] not in CREATION]
            nid = pairs.get(e["id"])
            if nid is not None:
                for h in post:
                    con.execute("INSERT INTO event_history(event_id, set_id, action, username, at, before_json, after_json) "
                                "VALUES (?,?,?,?,?,?,?)", (nid, corr_id, h["action"], h["username"], h["at"],
                                                           h["before_json"], h["after_json"]))
            added = bool(hl) and hl[0]["action"] == "create"      # added after the algorithm ran
            vals = dict(e)
            for h in reversed(post):
                before = jload(h["before_json"], {}) or {}
                for k, v in before.items():
                    if k in cols:
                        vals[k] = v
                if h["action"] == "delete":
                    vals["deleted"] = 0
            vals["reviewed_by"] = vals["reviewed_at"] = None
            if added and not e["deleted"]:
                vals["deleted"] = 1
            ch = {k: vals[k] for k in vals if k in cols and vals[k] != e[k] and k not in ("id", "set_id", "version")}
            if not ch:
                continue
            if any(k in A.LANDMARK_FIELDS for k in ch):
                ch["derived_json"] = None           # recomputed from the restored values
            con.execute(f"UPDATE events SET {', '.join(f'{k}=?' for k in ch)}, version=version+1, updated_by=?, "
                        f"updated_at=? WHERE id=?", list(ch.values()) + [user, t, e["id"]])
            con.execute("INSERT INTO event_history(event_id, set_id, action, username, at, before_json, after_json) "
                        "VALUES (?,?,?,?,?,?,?)", (e["id"], set_id, "qc-split", user, t,
                                                   jdump({k: e[k] for k in ch}), jdump(ch)))
            if added and not e["deleted"]:
                n_removed += 1
            elif e["deleted"] and not vals.get("deleted"):
                n_undeleted += 1
            else:
                n_restored += 1
        con.execute("UPDATE annotation_sets SET revision=revision+1 WHERE id IN (?, ?)", (int(set_id), corr_id))
    corr = A.get_set(corr_id)
    return {"set": s["name"], "set_id": s["id"], "corrected": corr["name"], "corrected_id": corr_id,
            "events_restored": n_restored, "events_undeleted": n_undeleted, "events_removed": n_removed}


def split_existing(log=print):
    """Split every NN set that was checked in QC in place before 0.1.28 and has no corrected set yet."""
    with db() as con:
        sets = rows(con, "SELECT * FROM annotation_sets WHERE kind='nn' AND qc_of_set_id IS NULL ORDER BY id")
    out = []
    for s in sets:
        if corrected_of(s["id"]) is not None or not _touched(s["id"]):
            continue
        r = split_set(s["id"])
        out.append(r)
        log(f"QC corrections split: '{r['set']}' -> '{r['corrected']}' ({r['events_restored']} event(s) put back, "
            f"{r['events_undeleted']} undeleted, {r['events_removed']} added later removed from the original)")
    return out
