"""Compare outputs (0.1.26): annotation sets against a reference set, and two clustering runs.

Annotation sets. A "spec" names a set ("12") or a set as it was before its QC edits ("12:before": the
events with every point and value put back where they were before their first QC edit, and the events
deleted after QC started brought back). Events of a set are matched to the reference events of the same
ABF file (by file name, so sets in different experiments compare too) by the overlap of their windows, or
of O1..O3 when an event has no window: intersection over union of at least MIN_IOU, best pairs first, one
to one. For every compared set and landmark: how many reference events it found, the median and 90th
percentile of |difference|, the median difference (bias), the share within 5 / 10 / 20 ms, how many moved
at all (more than CHANGED_MS) and a histogram; for every feature the median difference. Events are listed
by how much the sets disagree.

Clustering runs. The two runs' events are paired (the same event when both clustered the same set,
otherwise matched as above); the cross table counts the paired events per cluster pair, with the events
only one run has. Agreement: the adjusted Rand index of the paired events, and the share of paired events
in corresponding clusters after pairing each cluster of one run with one of the other (Hungarian
assignment on the cross table).
"""
import math

import numpy as np

from . import annotations as A
from . import legacy
from . import qc as QC
from .db import db, jload, one, rows

LANDMARKS = [("O1", "event_start"), ("O2", "event_plateau"), ("O3", "event_end"),
             ("E1", "entry_base_t"), ("E2", "entry_peak_t"), ("E3", "exit_peak_t"), ("E4", "exit_base_t")]
FEATURES = [("duration", "duration (s)", 1000.0, "ms"), ("OSC", "OSC (%)", 1.0, "%"), ("RefOSC", "RefOSC (%)", 1.0, "%"),
            ("entry spike", "entry spike", 1.0, ""), ("exit spike", "exit spike", 1.0, "")]
VALUES = ["optical_base", "optical_rise", "optical_end", "opticalre_base", "opticalre_rise", "opticalre_end",
          "entry_base", "entry_peak", "exit_peak", "exit_base"]
MIN_IOU = 0.2
CHANGED_MS = 0.5
HIST_EDGES = [-50, -20, -10, -5, -2, -0.5, 0.5, 2, 5, 10, 20, 50]     # ms; outer bins are open-ended


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------ sets and specs
def parse_spec(spec):
    s = str(spec).strip()
    sid, _, mode = s.partition(":")
    return int(sid), mode == "before"


def spec_name(s, before):
    return s["name"] + (" (before QC edits)" if before else "")


def qc_sets(set_ids):
    """The sets (of these) that have QC edits, i.e. a "before QC edits" version that differs."""
    if not set_ids:
        return set()
    since = QC.qc_since()
    with db() as con:
        r = rows(con, f"SELECT DISTINCT set_id FROM event_history WHERE set_id IN ({','.join('?' * len(set_ids))}) "
                      f"AND (action='qc' OR (action='update' AND at < ?))", list(set_ids) + [since])
    return {x["set_id"] for x in r}


def load_events(spec):
    """(set row, before?, [event dicts with 'file_key' and 'file_name']) for a spec."""
    sid, before = parse_spec(spec)
    s = A.get_set(sid)
    evs = A.list_events(sid, include_deleted=before)
    if before:
        mods = QC.qc_mods([e for e in evs], sid)
        first = min([m["first_at"] for m in mods.values()], default=None)
        deleted_at = {}
        if first is not None:
            with db() as con:
                for h in rows(con, "SELECT event_id, at FROM event_history WHERE set_id=? AND action='delete'", (sid,)):
                    deleted_at[h["event_id"]] = h["at"]
        out = []
        for e in evs:
            if e["deleted"] and not (first is not None and deleted_at.get(e["id"], 0) >= first):
                continue                        # deleted before QC started: not part of the set then
            m = mods.get(e["id"])
            if m:
                e = dict(e)
                for k, v in (m.get("original_all") or {}).items():
                    if k in e:
                        e[k] = v
                e["derived_json"] = None        # recomputed from the original values
            out.append(e)
        evs = out
    with db() as con:
        recs = {r["id"]: r["file_name"] for r in rows(con, "SELECT id, file_name FROM recordings WHERE experiment_id=?",
                                                     (s["experiment_id"],))}
    for e in evs:
        e["file_name"] = recs.get(e["recording_id"], "")
        e["file_key"] = legacy.file_stem(e["file_name"]).lower()
    return s, before, evs


# ------------------------------------------------------------------ matching
def _span(e):
    a, b, _ = QC.span(e)
    return (a, b) if a is not None else None


def match(ref, other):
    """{ref event id: other event}: an event and its copy (a QC_corrected_ or cloned set, source_event_id)
    first, then events of the same file whose windows (or O1..O3) overlap enough."""
    out, used = {}, set()
    ref_ids = {e["id"] for e in ref}
    oth = {e["id"]: e for e in other}
    for e in other:                         # the other event was copied from the reference event
        src = e.get("source_event_id")
        if src in ref_ids and src not in out and e["id"] not in used:
            out[src] = e
            used.add(e["id"])
    for e in ref:                           # the reference event was copied from the other one
        src = e.get("source_event_id")
        if e["id"] not in out and src in oth and src not in used:
            out[e["id"]] = oth[src]
            used.add(src)
    ref = [e for e in ref if e["id"] not in out]
    other = [e for e in other if e["id"] not in used]
    by_file = {}
    for e in other:
        sp = _span(e)
        if sp:
            by_file.setdefault(e["file_key"], []).append((e, sp))
    ref_by_file = {}
    for e in ref:
        sp = _span(e)
        if sp:
            ref_by_file.setdefault(e["file_key"], []).append((e, sp))
    for fk, rl in ref_by_file.items():
        ol = by_file.get(fk)
        if not ol:
            continue
        ra = np.array([sp for _, sp in rl], dtype=float)
        oa = np.array([sp for _, sp in ol], dtype=float)
        inter = np.clip(np.minimum(ra[:, None, 1], oa[None, :, 1]) - np.maximum(ra[:, None, 0], oa[None, :, 0]), 0, None)
        union = np.maximum(ra[:, None, 1], oa[None, :, 1]) - np.minimum(ra[:, None, 0], oa[None, :, 0])
        iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0)
        ii, jj = np.nonzero(iou >= MIN_IOU)
        order = np.argsort(-iou[ii, jj], kind="stable")
        used_r, used_o = set(), set()   # noqa: F841  (one to one within the file)
        for k in order:
            i, j = int(ii[k]), int(jj[k])
            if i in used_r or j in used_o:
                continue
            used_r.add(i)
            used_o.add(j)
            out[rl[i][0]["id"]] = ol[j][0]
    return out


# ------------------------------------------------------------------ annotation sets
def _times(e):
    return {lab: _num(e.get(f)) for lab, f in LANDMARKS}


def _stats(diffs_ms):
    d = np.asarray(diffs_ms, dtype=float)
    if not len(d):
        return {"n": 0}
    a = np.abs(d)
    hist = np.histogram(np.clip(d, HIST_EDGES[0] - 1, HIST_EDGES[-1] + 1),
                        bins=[-1e9] + HIST_EDGES[1:-1] + [1e9])[0]
    return {"n": int(len(d)), "med_abs": round(float(np.median(a)), 3), "p90_abs": round(float(np.percentile(a, 90)), 3),
            "bias": round(float(np.median(d)), 3), "w5": round(100.0 * float(np.mean(a <= 5)), 1),
            "w10": round(100.0 * float(np.mean(a <= 10)), 1), "w20": round(100.0 * float(np.mean(a <= 20)), 1),
            "changed": int(np.sum(a > CHANGED_MS)), "hist": [int(x) for x in hist]}


def compare_sets(ref_spec, specs, only=None, with_times=False):
    """Everything the annotation comparison shows. `only`: reference event ids to keep (a clustering cell)."""
    rs, rbefore, ref = load_events(ref_spec)
    if only:
        ref = [e for e in ref if e["id"] in only]
    rformula = rs["formula"]
    others = []
    for sp in specs:
        s, before, evs = load_events(sp)
        others.append({"spec": sp, "set": s, "before": before, "events": evs, "m": match(ref, evs)})
    out_sets, row_cells = [], {e["id"]: [] for e in ref}
    rder = {e["id"]: QC.derived(e, rformula) for e in ref}
    for o in others:
        m = o["m"]
        lm = []
        for lab, f in LANDMARKS:
            n_ref = n_found = 0
            diffs = []
            for e in ref:
                t = _num(e.get(f))
                if t is None:
                    continue
                n_ref += 1
                x = m.get(e["id"])
                tx = _num(x.get(f)) if x else None
                if tx is None:
                    continue
                n_found += 1
                diffs.append((tx - t) * 1000.0)
            st = _stats(diffs)
            st.update({"lab": lab, "n_ref": n_ref, "found_pct": round(100.0 * n_found / n_ref, 1) if n_ref else None})
            lm.append(st)
        feats = []
        for key, lab, scale, unit in FEATURES:
            d = []
            for e in ref:
                x = m.get(e["id"])
                if not x:
                    continue
                a, b = _num(rder[e["id"]].get(key)), _num(QC.derived(x, o["set"]["formula"]).get(key))
                if a is not None and b is not None:
                    d.append((b - a) * scale)
            d = np.asarray(d, dtype=float)
            feats.append({"key": key, "lab": lab, "unit": unit, "n": int(len(d)),
                          "med_d": round(float(np.median(d)), 4) if len(d) else None,
                          "med_abs": round(float(np.median(np.abs(d))), 4) if len(d) else None})
        matched_ids = {x["id"] for x in m.values()}
        extra = [x for x in o["events"] if x["id"] not in matched_ids and not x.get("deleted")]
        for e in ref:
            x = m.get(e["id"])
            if x is None:
                row_cells[e["id"]].append(None)
                continue
            te, tx = _times(e), _times(x)
            worst, wlab, only = None, None, []
            for lab, _ in LANDMARKS:
                if te[lab] is not None and tx[lab] is not None:
                    dd = abs(tx[lab] - te[lab]) * 1000.0
                    if worst is None or dd > worst:
                        worst, wlab = dd, lab
                elif (te[lab] is None) != (tx[lab] is None):
                    only.append(lab)                            # a point only one side has
            row_cells[e["id"]].append({"id": x["id"], "max_ms": None if worst is None else round(worst, 3),
                                       "worst": wlab, "only_one": only}
                                      | ({"times": tx} if with_times else {}))
        out_sets.append({
            "spec": o["spec"], "name": spec_name(o["set"], o["before"]), "set_id": o["set"]["id"],
            "experiment_id": o["set"]["experiment_id"], "before": o["before"],
            "n": sum(1 for x in o["events"] if not x.get("deleted")), "matched": len(m),
            "missing": len(ref) - len(m), "extra": len(extra),
            "review": sum(1 for x in o["events"] if x.get("review_required") and not x.get("deleted")),
            "suppressed": sum(1 for x in o["events"] if x.get("suppressed") and not x.get("deleted")),
            "landmarks": lm, "features": feats,
            "extra_events": [{"id": x["id"], "file": x["file_name"], "event_no": x["event_no"]} for x in extra[:500]]})
    rows_out = []
    for e in ref:
        cells = row_cells[e["id"]]
        # not found first, then a point only one side has, then the largest difference
        score = (sum(1 for c in cells if c is None), sum(1 for c in cells if c and c["only_one"]),
                 max([c["max_ms"] or 0.0 for c in cells if c] or [0.0]))
        rows_out.append({"ref": {"id": e["id"], "file": e["file_name"], "event_no": e["event_no"],
                                 "rec": e["recording_id"], "deleted": bool(e.get("deleted"))}
                                | ({"times": _times(e)} if with_times else {}),
                         "cells": cells, "score": score})
    rows_out.sort(key=lambda r: (-r["score"][0], -r["score"][1], -r["score"][2], r["ref"]["file"], r["ref"]["event_no"] or 0))
    return {"ref": {"spec": ref_spec, "name": spec_name(rs, rbefore), "set_id": rs["id"], "experiment_id": rs["experiment_id"],
                    "n": len(ref), "before": rbefore,
                    "review": sum(1 for x in ref if x.get("review_required")),
                    "suppressed": sum(1 for x in ref if x.get("suppressed"))},
            "sets": out_sets, "rows": rows_out, "landmarks": [lab for lab, _ in LANDMARKS],
            "hist_edges": HIST_EDGES, "min_iou": MIN_IOU, "changed_ms": CHANGED_MS}


def event_view(pairs):
    """[(spec, event id or None)] -> what the event panel shows: each set's times and measures."""
    out = []
    for spec, eid in pairs:
        if eid is None:
            out.append(None)
            continue
        sid, before = parse_spec(spec)
        s = A.get_set(sid)
        e = A.get_event(int(eid))
        if e is None or e["set_id"] != sid:
            out.append(None)
            continue
        if before:
            m = QC.qc_mods([e]).get(e["id"])
            if m:
                e = dict(e)
                for k, v in (m.get("original_all") or {}).items():
                    if k in e:
                        e[k] = v
                e["derived_json"] = None
        out.append({"id": e["id"], "event_no": e["event_no"], "rec": e["recording_id"],
                    "times": {f: _num(e.get(f)) for f in QC.MOVABLE}, "derived": QC.derived(e, s["formula"]),
                    "review_required": int(e.get("review_required") or 0), "review_note": e.get("review_note"),
                    "suppressed": int(e.get("suppressed") or 0), "deleted": bool(e.get("deleted"))})
    return out


def csv_table(res):
    """(header, rows) for the CSV: one row per reference event with each set's time per landmark and its
    difference from the reference (ms). res comes from compare_sets(..., with_times=True)."""
    names = [res["ref"]["name"]] + [x["name"] for x in res["sets"]]
    head = ["file_name", "event_id"]
    for lab in res["landmarks"]:
        head.append(f"{lab} [{names[0]}] (s)")
        for n in names[1:]:
            head += [f"{lab} [{n}] (s)", f"{lab} [{n}] - ref (ms)"]
    head += [f"max |difference| (ms) [{n}]" for n in names[1:]] + [f"found [{n}]" for n in names[1:]]
    out = []
    for r in res["rows"]:
        rt = r["ref"]["times"]
        row = [r["ref"]["file"], r["ref"]["event_no"]]
        for lab in res["landmarks"]:
            row.append(rt[lab])
            for c in r["cells"]:
                t = c["times"][lab] if c else None
                row += [t, None if t is None or rt[lab] is None else round((t - rt[lab]) * 1000.0, 3)]
        row += [c["max_ms"] if c else None for c in r["cells"]] + ["yes" if c else "no" for c in r["cells"]]
        out.append(row)
    return head, out


# ------------------------------------------------------------------ clustering runs
def compare_runs(run_a, run_b, ka, kb):
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score
    from . import cluster_view as CV
    from . import report_views as RV
    la, lb = CV.event_clusters(run_a, ka), CV.event_clusters(run_b, kb)
    pairs = pair_events(list(la), list(lb))
    tab = np.zeros((int(ka), int(kb)), dtype=int)
    for a, b in pairs.items():
        tab[la[a], lb[b]] += 1
    only_a = np.bincount([la[a] for a in la if a not in pairs], minlength=int(ka)).tolist()
    paired_b = set(pairs.values())
    only_b = np.bincount([lb[b] for b in lb if b not in paired_b], minlength=int(kb)).tolist()
    n = int(tab.sum())
    ari = None
    agree = None
    assign = []
    if n:
        xs = [la[a] for a in pairs]
        ys = [lb[pairs[a]] for a in pairs]
        ari = round(float(adjusted_rand_score(xs, ys)), 4) if n > 1 else None
        r, c = linear_sum_assignment(-tab)
        agree = round(100.0 * float(tab[r, c].sum()) / n, 1)
        assign = [[int(i), int(j)] for i, j in zip(r, c)]

    def side(run, k, labels):
        inf = CV.info(run["id"], k) or {}
        try:
            med = RV.cluster_medians(run, k)
        except Exception as ex:     # noqa: BLE001
            med = {"error": str(ex)}
        return {"id": run["id"], "name": run["name"], "k": int(k), "final_k": run["final_k"],
                "experiment_id": run["experiment_id"], "set_ids": jload(run["set_ids_json"], []),
                "n": len(labels), "colors": inf.get("colors"), "display": inf.get("display"),
                "report": inf.get("report"), "ks": RV.sweep_ks(run),
                "medians": None if "error" in med else {
                    "features": med["features"], "labels": med["feature_labels"],
                    "clusters": [{"c": x["c"], "n": x["n"], "pct": x["pct"], "value": x["value"]} for x in med["clusters"]]}}
    return {"a": side(run_a, ka, la), "b": side(run_b, kb, lb), "table": tab.tolist(), "only_a": only_a,
            "only_b": only_b, "paired": n, "ari": ari, "agree": agree, "assign": assign,
            "same_events": bool(pairs) and all(a == b for a, b in pairs.items())}


def pair_events(ids_a, ids_b):
    """{event id of A: event id of B}: the same event when both have it, else matched by file and window."""
    sb = set(ids_b)
    out = {a: a for a in ids_a if a in sb}
    rest_a = [a for a in ids_a if a not in out]
    rest_b = [b for b in ids_b if b not in out.values()]
    if rest_a and rest_b:
        ea, eb = _events_by_id(rest_a), _events_by_id(rest_b)
        for rid, x in match(ea, eb).items():
            out[rid] = x["id"]
    return out


def _events_by_id(ids):
    out = []
    with db() as con:
        for k in range(0, len(ids), 900):
            part = ids[k:k + 900]
            out += rows(con, f"""SELECT e.*, r.file_name FROM events e JOIN recordings r ON r.id=e.recording_id
                                 WHERE e.id IN ({','.join('?' * len(part))})""", part)
    for e in out:
        e["file_key"] = legacy.file_stem(e["file_name"]).lower()
    return out


def cell_events(run_a, run_b, ka, kb, ca, cb):
    """The paired events in cluster ca of A and cb of B (ca or cb None: the events only that run has)."""
    from . import cluster_view as CV
    la, lb = CV.event_clusters(run_a, ka), CV.event_clusters(run_b, kb)
    pairs = pair_events(list(la), list(lb))
    if cb is None:
        sel = [(a, None) for a in la if la[a] == ca and a not in pairs]
    elif ca is None:
        pb = set(pairs.values())
        sel = [(None, b) for b in lb if lb[b] == cb and b not in pb]
    else:
        sel = [(a, b) for a, b in pairs.items() if la[a] == ca and lb[b] == cb]
    ids = [x for p in sel for x in p if x is not None]
    evs = {e["id"]: e for e in _events_by_id(ids)} if ids else {}
    out = []
    for a, b in sel:
        e = evs.get(a) or evs.get(b) or {}
        out.append({"a": a, "b": b, "set_a": evs[a]["set_id"] if a in evs else None,
                    "set_b": evs[b]["set_id"] if b in evs else None,
                    "file": e.get("file_name"), "event_no": e.get("event_no")})
    out.sort(key=lambda r: (r["file"] or "", r["event_no"] or 0))
    return out
