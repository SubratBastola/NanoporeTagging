"""Cluster view: the Tagger, read-only, with the events colored by the cluster they got in a clustering run.

Opened from a clustering report ("View in Tagger"): /cluster-view/?run=<run id>&k=<K>&ev=<event id>&vk=<report K>.
The page itself is tagger.py's own Tagger page built with viewer=True (same navigation, thumbwheels,
channels, table), so this module only supplies the cluster side:

  * which cluster each event of the run got at K (the recommended K from the database, any other K from
    the run's clusters at every K, matched to the events as for the report's labels CSV);
  * the cluster names and colors (the same as in the report, report_views);
  * where to open (the event's own recording and annotation set) and the link back to the report.
"""
import logging
import threading

from flask_login import current_user

from . import auth
from . import report_views as RV
from .db import db, one, rows

log = logging.getLogger("nanotag.cluster_view")

NOT_CLUSTERED = "#9CA3AF"
_cache = {}
_lock = threading.Lock()


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def get_run(run_id):
    """The run, if it is done and the user may see its experiment."""
    with db() as con:
        run = one(con, "SELECT * FROM cluster_runs WHERE id=?", (run_id,))
        exp = one(con, "SELECT * FROM experiments WHERE id=?", (run["experiment_id"],)) if run else None
    if run is None or run["status"] != "done" or exp is None or not auth.can_view_experiment(current_user, exp):
        return None
    return run


def event_clusters(run, k):
    """{event id: cluster number} of the run's events at K = k."""
    k = int(k)
    key = (int(run["id"]), k, run.get("created_at"), run.get("out_dir"))
    with _lock:
        if key in _cache:
            return _cache[key]
    if k == int(run["final_k"] or 0):
        with db() as con:
            out = {r["event_id"]: int(r["cluster"]) for r in rows(
                con, "SELECT event_id, cluster FROM cluster_labels WHERE run_id=?", (run["id"],))}
    else:
        df = RV.chosen_labels_frame(run, RV.load_sweep(run), k)
        out = {int(r.db_event_id): int(str(r.cluster)[1:]) for r in df.itertuples() if r.db_event_id is not None
               and str(r.db_event_id) != "<NA>"}
    with _lock:
        _cache[key] = out
        while len(_cache) > 16:
            _cache.pop(next(iter(_cache)))
    return out


def colors_at(run, k):
    """Cluster colors at K, exactly as the report draws them."""
    from . import vendor
    try:
        base = list(vendor.clustering().PALETTE)
    except Exception:   # noqa: BLE001
        base = ["#E31A1C", "#1F4FE0", "#158000", "#8E24AA", "#000000", "#FF7F00", "#E619D6", "#8B4513",
                "#D4A600", "#39B300"]
    pal = RV.palette_from(base, RV.run_colors(run["id"]).get(str(int(k))))
    return [pal[c % len(pal)] for c in range(int(k))]


def info(run_id, k, vk=None):
    """What the cluster view needs, or None if the run cannot be shown (missing, not done, no access)."""
    run = get_run(run_id)
    if run is None:
        return None
    k = int(k or run["final_k"] or 1)
    try:
        labels = event_clusters(run, k)
    except Exception as e:      # noqa: BLE001
        log.warning("run %s K=%s: clusters unavailable: %s", run_id, k, e)
        return {"error": f"The clusters of this run at K = {k} are not available ({e})."}
    names = RV.run_names(run["id"]).get(str(k), {})
    cols = colors_at(run, k)
    vk = int(vk) if vk else int(run["final_k"] or k)
    report = f"/cluster/{run['id']}/report" + ("" if vk == int(run["final_k"] or 0) else f"/k/{vk}")
    if k != vk:
        report += f"#explore-K{k}"
    return {
        "run": run["id"], "run_name": run["name"], "k": k, "vk": vk, "final_k": run["final_k"],
        "labels": {str(e): c for e, c in labels.items()},
        "colors": cols,
        "display": [RV.display_name(c, names.get(str(c), "")) for c in range(k)],
        "report": report,
    }


def target(run, ev_id):
    """(recording id, set id) to open: the event's own, else the first recording of the run's first set."""
    with db() as con:
        if ev_id:
            e = one(con, "SELECT recording_id, set_id FROM events WHERE id=? AND deleted=0", (int(ev_id),))
            if e:
                return e["recording_id"], e["set_id"]
        from .db import jload
        sids = jload(run.get("set_ids_json"), []) or []
        for sid in sids:
            s = one(con, "SELECT experiment_id FROM annotation_sets WHERE id=?", (sid,))
            if not s:
                continue
            r = one(con, "SELECT id FROM recordings WHERE experiment_id=? AND status='ready' ORDER BY file_name LIMIT 1",
                    (s["experiment_id"],))
            if r:
                return r["id"], sid
    return 0, 0


def short(name, n=40):
    one_line = " / ".join(x for x in str(name).split("\n") if x)
    return one_line if len(one_line) <= n else one_line[:n - 1] + "…"
