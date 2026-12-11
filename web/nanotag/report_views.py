"""A clustering run's results at ANY K of its GMM sweep, for the report pages.

clustering.py fits a GMM at every K = 1 .. max K (the "sweep") and keeps the clusters of every K, but a
run only saves to disk the clusters of the recommended Final K. This module gets the clusters of every K
back without clustering again, and uses them for:

  * the "Explore other K" tab: X/Y/Z axis choices and point details for any K (explore_payload);
  * the Sankey plot drawn again in custom cluster colors (report_figs);
  * a full report, with its downloads, at a K the user chooses (build_chosen).

Where the clusters of every K come from ("the sweep"):
  * runs made by NanoTag 0.1.16 or later save them when they run (nanotag_sweep.npz, written by
    jobs.job_cluster from the run's own results);
  * for older runs, the sweep is fitted again exactly as clustering.py did it (same preprocessing,
    same seeds) from the events the run saved (pooled_cluster_labels.csv). The result is accepted only
    if it reproduces the run's own clusters event by event at the Final K and the cluster sizes at every
    K (k_breakdown.csv); then it is saved to nanotag_sweep.npz so this happens once per run.

Nothing here changes the run's own files, its labels in the database or clustering.py.
Cluster colors: clustering.py draws every figure from its module-level PALETTE (cluster c = PALETTE[c]),
so a figure is drawn in custom colors by swapping that list while the figure is drawn (vendor_palette),
under LOCK.
"""
import fcntl
import json
import logging
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from .config import cfg
from .db import db, jload, one, rows

log = logging.getLogger("nanotag.report_views")

SWEEP_FILE = "nanotag_sweep.npz"
CHOSEN_PREFIX = "chosen_K"
REFIT_MAX_EVENTS = 100000        # above this the sweep of an old run is not fitted again inside a web request
LOCK = threading.RLock()        # clustering.py module state (PALETTE, patched figure functions) is shared
MAX_LINES, MAX_LINE = 4, 60     # cluster names: lines (\n) and characters per line
COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_sweeps = {}                    # (run id, out_dir, pooled stamp, sweep stamp) -> Sweep


class SweepUnavailable(Exception):
    """The clusters of every K cannot be recovered for this run (the reason is the message)."""


# ------------------------------------------------------------------ names and colors
def clean_name(raw):
    """A cluster name as stored: up to MAX_LINES lines (a typed \\n starts a new line), each line's
    spaces collapsed and cut to MAX_LINE characters, trailing empty lines dropped. The first line may
    be empty when only a second line is given."""
    s = str(raw or "").replace("\r\n", "\n").replace("\r", "\n").replace("\\n", "\n")
    lines = [" ".join(x.split())[:MAX_LINE] for x in s.split("\n")][:MAX_LINES]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def display_name(c, name):
    """'C0' + name -> 'C0 (Full)\\nNarrow' (first line in brackets, further lines below)."""
    lines = str(name or "").split("\n")
    head = f"C{int(c)}" + (f" ({lines[0]})" if lines[0] else "")
    return "\n".join([head] + [x for x in lines[1:] if x])


def clean_color(raw):
    s = str(raw or "").strip()
    return s.upper() if COLOR_RE.match(s) else None


def palette(CL, colors_k):
    """clustering.py's PALETTE with cluster c drawn in colors_k[c]. Every other position keeps its default
    color, unless a cluster was given that color: then it takes the first default color no cluster uses
    (so two clusters never share a color by accident). report_names.js works the colors out the same way."""
    return palette_from(list(CL.PALETTE), colors_k)


def palette_from(base, colors_k):
    custom = {int(c): clean_color(v) for c, v in (colors_k or {}).items() if clean_color(v)}
    if not custom:
        return list(base)
    n = len(base)
    pal = [None] * n
    for i, v in custom.items():
        if 0 <= i < n:
            pal[i] = v
    taken = {v.upper() for v in pal if v}
    for i in range(n):
        if pal[i] is None and base[i].upper() not in taken:
            pal[i] = base[i]
            taken.add(base[i].upper())
    spare = [b for b in base if b.upper() not in taken]
    for i in range(n):
        if pal[i] is None:
            pal[i] = spare.pop(0) if spare else base[i]
    return pal


@contextmanager
def vendor_palette(CL, pal):
    """Draw clustering.py figures with `pal` as its PALETTE (restored afterwards)."""
    with LOCK:
        old = CL.PALETTE
        CL.PALETTE = list(pal) if pal else old
        try:
            yield
        finally:
            CL.PALETTE = old


def run_names(run_id):
    """{"<K>": {"<cluster>": "name"}}"""
    out = {}
    with db() as con:
        for r in rows(con, "SELECT k, cluster, name FROM cluster_names WHERE run_id=? ORDER BY k, cluster", (run_id,)):
            out.setdefault(str(r["k"]), {})[str(r["cluster"])] = r["name"]
    return out


def run_colors(run_id):
    """{"<K>": {"<cluster>": "#RRGGBB"}}"""
    out = {}
    with db() as con:
        for r in rows(con, "SELECT k, cluster, color FROM cluster_colors WHERE run_id=? ORDER BY k, cluster",
                      (run_id,)):
            out.setdefault(str(r["k"]), {})[str(r["cluster"])] = r["color"]
    return out


# ------------------------------------------------------------------ the sweep
class Sweep:
    """Events, features and the clusters of every K of one run."""

    def __init__(self, run, pooled, features, ks, labels_by_k, bic, aic, k_bic, final_k):
        self.run = run
        self.out_dir = Path(run["out_dir"])
        self.pooled = pooled
        self.features = list(features)
        self.X_raw = pooled[self.features].astype(float).reset_index(drop=True)
        self.ks = list(ks)
        self.labels_by_k = labels_by_k
        self.bic, self.aic = bic, aic
        self.k_bic, self.final_k = int(k_bic), int(final_k)

    def counts(self, k):
        return np.bincount(self.labels_by_k[k], minlength=k).tolist()


def save_sweep(out_dir, R):
    """Called by the clustering job: keep the clusters of every K (and the BIC / AIC curves)."""
    ks = sorted(int(k) for k in R["labels_by_k"])
    labels = np.vstack([np.asarray(R["labels_by_k"][k], dtype=np.int16) for k in ks])
    _write_npz(Path(out_dir) / SWEEP_FILE, ks=np.asarray(ks, dtype=np.int16), labels=labels,
               bic=np.asarray([float(R["bic"][k]) for k in ks]), aic=np.asarray([float(R["aic"][k]) for k in ks]),
               k_bic=np.int16(R["k_bic"]), final_k=np.int16(R["K"]), source=np.str_("run"))


def _write_npz(path, **arrays):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def _stamp(p):
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def load_sweep(run, allow_refit=True):
    """The run's Sweep. Raises SweepUnavailable with a plain reason when it cannot be had."""
    out_dir = Path(run.get("out_dir") or "")
    pooled_p, kb_p, sw_p = out_dir / "pooled_cluster_labels.csv", out_dir / "k_breakdown.csv", out_dir / SWEEP_FILE
    if not (pooled_p.exists() and kb_p.exists()):
        raise SweepUnavailable("the run's saved results (pooled_cluster_labels.csv, k_breakdown.csv) are missing")
    key = (int(run["id"]), str(out_dir), _stamp(pooled_p), _stamp(sw_p))
    with LOCK:
        if key in _sweeps:
            return _sweeps[key]
        pooled = pd.read_csv(pooled_p)
        features = [c for c in pooled.columns if c not in ("source_file", "source_row", "cluster")]
        kb = pd.read_csv(kb_p)
        counts = {int(k): [int(n) for n in g.sort_values("_c")["N"]]
                  for k, g in kb.assign(_c=kb["Cluster"].astype(str).str[1:].astype(int)).groupby("K")}
        final = pooled["cluster"].to_numpy(dtype=int)
        final_k = int(run.get("final_k") or (final.max() + 1))
        k_bic = int(run.get("k_bic") or final_k)
        sw = None
        if sw_p.exists():
            try:
                z = np.load(sw_p)
                ks = [int(k) for k in z["ks"]]
                lab = {k: z["labels"][i].astype(int) for i, k in enumerate(ks)}
                sw = Sweep(run, pooled, features, ks, lab, dict(zip(ks, map(float, z["bic"]))),
                           dict(zip(ks, map(float, z["aic"]))), int(z["k_bic"]), int(z["final_k"]))
                _check(sw, final, counts)
            except SweepUnavailable as e:
                log.warning("run %s: saved sweep does not match the run (%s); fitting it again", run["id"], e)
                sw = None
            except Exception as e:      # noqa: BLE001
                log.warning("run %s: saved sweep unreadable (%s); fitting it again", run["id"], e)
                sw = None
        if sw is None:
            if not allow_refit:
                raise SweepUnavailable("the clusters at the other K values have not been recovered yet")
            sw = _refit(run, pooled, features, counts, final, final_k, k_bic)
            try:
                _write_npz(sw_p, ks=np.asarray(sw.ks, dtype=np.int16),
                           labels=np.vstack([sw.labels_by_k[k].astype(np.int16) for k in sw.ks]),
                           bic=np.asarray([sw.bic[k] for k in sw.ks]), aic=np.asarray([sw.aic[k] for k in sw.ks]),
                           k_bic=np.int16(sw.k_bic), final_k=np.int16(sw.final_k), source=np.str_("refit"))
                key = (int(run["id"]), str(out_dir), _stamp(pooled_p), _stamp(sw_p))
            except OSError as e:
                log.warning("run %s: could not save the sweep: %s", run["id"], e)
        _sweeps[key] = sw
        while len(_sweeps) > 8:
            _sweeps.pop(next(iter(_sweeps)))
        return sw


def _check(sw, final, counts):
    if len(final) != len(sw.X_raw) or any(len(v) != len(final) for v in sw.labels_by_k.values()):
        raise SweepUnavailable("number of events differs")
    if sorted(counts) != sw.ks:
        raise SweepUnavailable(f"K values differ ({sorted(counts)} vs {sw.ks})")
    if sw.final_k not in sw.labels_by_k or not np.array_equal(sw.labels_by_k[sw.final_k], final):
        raise SweepUnavailable("the Final K clusters differ")
    for k in sw.ks:
        if sw.counts(k) != counts[k]:
            raise SweepUnavailable(f"cluster sizes at K={k} differ")


def _refit(run, pooled, features, counts, final, final_k, k_bic):
    """Fit the sweep again exactly as clustering.py's _run_clustering_once does (preprocessing, seeds,
    n_init, size-ordered cluster numbers) and accept it only if it reproduces the run."""
    from . import vendor
    CL = vendor.clustering()
    if len(pooled) > REFIT_MAX_EVENTS:
        raise SweepUnavailable(f"the run has {len(pooled)} events; recovering the other K values is limited to "
                               f"{REFIT_MAX_EVENTS} events")
    combined = pooled[["source_file", "source_row"] + features].copy()
    combined["_file_order"] = 0
    _, _, Xs, feats = CL.preprocess_combined(combined, list(features), True, None)
    if list(feats) != list(features) or len(Xs) != len(pooled):
        raise SweepUnavailable("the run's saved events cannot be prepared the way clustering.py did")
    ks = sorted(counts)
    bic, aic, lab = {}, {}, {}
    t0 = time.time()
    for k in ks:
        g = CL.fit_gmm(Xs, k, 42 + k, 15)
        bic[k], aic[k] = float(g.bic(Xs)), float(g.aic(Xs))
        raw = g.predict(Xs)
        order = sorted(np.unique(raw), key=lambda c: -(raw == c).sum())
        remap = {old: new for new, old in enumerate(order)}
        lab[k] = np.array([remap[x] for x in raw], dtype=int)
    sw = Sweep(run, pooled, features, ks, lab, bic, aic, k_bic, final_k)
    _check(sw, final, counts)
    if min(bic, key=bic.get) != k_bic:
        raise SweepUnavailable("the BIC curve does not reproduce the run's lowest-BIC K")
    log.info("run %s: sweep K=%s..%s recovered in %.1f s", run["id"], ks[0], ks[-1], time.time() - t0)
    return sw


# ------------------------------------------------------------------ results at one K
def r_at_k(sw, k, file_info=None):
    """clustering.py's result dict R as if `k` were the final K (same fields as _run_clustering_once)."""
    from . import vendor
    CL = vendor.clustering()
    k = int(k)
    labels = sw.labels_by_k[k]
    X_raw, features = sw.X_raw, sw.features
    labeled = sw.pooled[["source_file", "source_row"]].copy()
    for f in features:
        labeled[f] = X_raw[f].values
    labeled["cluster"] = labels
    srows = []
    for c in range(k):
        m = labels == c
        row = {"Cluster": c, "N": int(m.sum()), "Pct": round(100.0 * float(m.mean()), 2)}
        for f in features:
            v = X_raw.loc[m, f].to_numpy(dtype=float)
            row[f + "_mean"] = float(np.mean(v)) if len(v) else float("nan")
            row[f + "_std"] = float(np.std(v, ddof=0)) if len(v) else float("nan")
            row[f + "_median"] = float(np.median(v)) if len(v) else float("nan")
        srows.append(row)
    per_file = labeled.groupby(["source_file", "cluster"], dropna=False).size().rename("N").reset_index()
    totals = labeled.groupby("source_file").size().rename("file_total")
    per_file = per_file.join(totals, on="source_file")
    per_file["Pct_in_file"] = 100.0 * per_file["N"] / per_file["file_total"]
    lrt_p = sw.out_dir / "bootstrap_lrt.csv"
    try:
        lrt = pd.read_csv(lrt_p)
    except Exception:           # noqa: BLE001 (empty when the sweep stopped at K=1)
        lrt = pd.DataFrame([])
    if file_info is None:
        file_info = [{"path": str(f)} for f in pd.unique(sw.pooled["source_file"].astype(str))]
    return {
        "X_raw": X_raw, "features": features, "labels": labels, "labels_by_k": sw.labels_by_k,
        "labeled": labeled, "bic": sw.bic, "aic": sw.aic, "k_bic": sw.k_bic, "K": k, "max_k": max(sw.ks),
        "summary": pd.DataFrame(srows), "per_file": per_file, "lrt": lrt, "file_info": file_info,
        "k_breakdown": CL.build_k_breakdown(sw.labels_by_k, sw.k_bic, k),
    }


# ------------------------------------------------------------------ chosen-K wording in figures
def patch_kselection(fig, k, final_k):
    """K Selection figure of a report at a chosen K: say 'Chosen K' and which K the LRT recommended."""
    try:
        if getattr(fig, "_suptitle", None) is not None:
            fig._suptitle.set_text(f"Chosen K = {k}  ·  the sequential bootstrap LRT recommended K = {final_k}")
            fig._suptitle.set_color("#111827")
        for ax in fig.axes:
            leg = ax.get_legend()
            if leg is not None:
                for t in leg.get_texts():
                    if t.get_text() == f"Final K = {k}":
                        t.set_text(f"Chosen K = {k}")
    except Exception as e:      # noqa: BLE001 (wording only; never stop a figure over it)
        log.warning("K Selection wording for chosen K failed: %s", e)
    return fig


def patch_sankey(fig, k, final_k):
    try:
        for ax in fig.axes:
            for t in ax.texts:
                s = t.get_text()
                if s == f"K={k}  (final)":
                    t.set_text(f"K={k}  (chosen)")
                elif s == f"K={final_k}":
                    t.set_text(f"K={final_k}  (recommended)")
    except Exception as e:      # noqa: BLE001
        log.warning("Sankey wording for chosen K failed: %s", e)
    return fig


# ------------------------------------------------------------------ report at a chosen K
def chosen_dir(run, k):
    return Path(run["out_dir"]) / f"{CHOSEN_PREFIX}{int(k)}"


def chosen_ready(run, k):
    d = chosen_dir(run, k)
    return (d / "cluster_report.html").exists() and (d / "nanotag_chosen.json").exists()


def chosen_list(run):
    """K values with a ready report at a chosen K."""
    d = Path(run.get("out_dir") or "")
    if not d.is_dir():
        return []
    out = []
    for p in d.glob(f"{CHOSEN_PREFIX}*"):
        m = re.fullmatch(rf"{CHOSEN_PREFIX}(\d+)", p.name)
        if m and (p / "cluster_report.html").exists() and (p / "nanotag_chosen.json").exists():
            out.append(int(m.group(1)))
    return sorted(out)


@contextmanager
def _file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def build_chosen(run, k):
    """Write the report and the result files of the run at K = k (k must be a K of the sweep and not the
    Final K) into <run>/chosen_K<k>/, unless they are already there. Returns that folder."""
    k = int(k)
    d = chosen_dir(run, k)
    with _file_lock(Path(run["out_dir"]) / ".chosen.lock"):
        if chosen_ready(run, k):
            return d
        sw = load_sweep(run)
        if k not in sw.labels_by_k:
            raise SweepUnavailable(f"K={k} was not part of this run's sweep (K = {sw.ks[0]} .. {sw.ks[-1]})")
        tmp = d.with_name(d.name + f".building{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            _write_chosen(run, sw, k, tmp)
            shutil.rmtree(d, ignore_errors=True)
            os.replace(tmp, d)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
    return d


def _write_chosen(run, sw, k, out):
    from . import vendor
    CL = vendor.clustering()
    R = r_at_k(sw, k)
    fk = sw.final_k
    # the same result files as the run itself (jobs.job_cluster), at K = k
    R["labeled"].to_csv(out / "pooled_cluster_labels.csv", index=False)
    R["summary"].to_csv(out / "cluster_summary.csv", index=False)
    R["per_file"].to_csv(out / "cluster_counts_by_file.csv", index=False)
    R["lrt"].to_csv(out / "bootstrap_lrt.csv", index=False)
    R["k_breakdown"].to_csv(out / "k_breakdown.csv", index=False)
    for source, sub in R["labeled"].groupby("source_file"):
        stem = os.path.splitext(os.path.basename(str(source)))[0]
        sub.to_csv(out / f"{stem}_clustered.csv", index=False)
    try:
        with pd.ExcelWriter(out / "clustering_results.xlsx", engine="openpyxl") as xw:
            R["labeled"].to_excel(xw, sheet_name="labels", index=False)
            R["summary"].to_excel(xw, sheet_name="cluster_summary", index=False)
            R["per_file"].to_excel(xw, sheet_name="per_file", index=False)
            R["lrt"].to_excel(xw, sheet_name="LRT", index=False)
            R["k_breakdown"].to_excel(xw, sheet_name="k_breakdown", index=False)
    except Exception as e:      # noqa: BLE001
        log.warning("run %s K=%s: xlsx not written: %s", run["id"], k, e)
    p = jload(run.get("params_json"), {}) or {}
    feats = sw.features
    xyz = (p.get("x") or (feats[0] if len(feats) > 0 else None),
           p.get("y") or (feats[1] if len(feats) > 1 else None),
           p.get("z") or (feats[2] if len(feats) > 2 else None))
    with LOCK:
        f_ksel, f_sankey = CL.fig_kselection, CL.fig_cluster_sankey
        CL.fig_kselection = lambda R_, names=None: patch_kselection(f_ksel(R_, names=names), k, fk)
        CL.fig_cluster_sankey = lambda R_, *a, **kw: patch_sankey(f_sankey(R_, *a, **kw), k, fk)
        try:
            CL.build_html_report(R, *xyz, {}, str(out / "cluster_report.html"),
                                 run_meta={"sample_name": run["name"]}, names={})
        finally:
            CL.fig_kselection, CL.fig_cluster_sankey = f_ksel, f_sankey
    html_p = out / "cluster_report.html"
    html_p.write_text(chosen_wording(html_p.read_text(encoding="utf-8"), k, fk, sw.k_bic), encoding="utf-8")
    (out / "nanotag_chosen.json").write_text(json.dumps({
        "run_id": run["id"], "k": k, "recommended_k": fk, "k_bic": sw.k_bic, "built_at": time.time(),
        "nanotag_version": cfg().VERSION}))


def chosen_wording(doc, k, fk, k_bic):
    """The text of clustering.py's report says 'Final K' / 'recommended' for the K the report is drawn
    at; in a report at a chosen K that K is the user's choice, so say so (and name the recommended K)."""
    rep = [
        (f"Final K = {k} (BIC-best K = {k_bic})",
         f"Chosen K = {k} (the sequential bootstrap LRT recommended K = {fk}; BIC-best K = {k_bic})"),
        ("<h1>Real Data Cluster Viewer — Report</h1>",
         f"<h1>Real Data Cluster Viewer — Report at chosen K = {k}</h1>"),
        (f"Recommended final K = {k} — statistically significant (sequential bootstrap LRT)",
         f"Chosen K = {k} (the sequential bootstrap LRT recommended K = {fk})"),
        (f"<th class='final'>K={k} (recommended)</th>", f"<th class='final'>K={k} (chosen)</th>"),
        (f"<option value=\"{k}\" selected>{k} (recommended)</option>",
         f"<option value=\"{k}\" selected>{k} (chosen)</option>"),
        (f"<option value=\"{fk}\">{fk}</option>", f"<option value=\"{fk}\">{fk} (recommended)</option>"),
        (f"The Report tab above always reflects the recommended Final K = {k}",
         f"The Report tab above reflects your chosen K = {k} (the recommended Final K is {fk}"),
        ("(chosen by the sequential\n        bootstrap LRT) — that does not change here.",
         "by the sequential\n        bootstrap LRT) — that does not change here."),
    ]
    for a, b in rep:
        if a in doc:
            doc = doc.replace(a, b, 1)
        else:
            log.info("chosen-K wording: text not found: %r", a[:60])
    # K Breakdown header of the recommended K
    doc = re.sub(rf"<th class='(bic|)'>K={fk}( \(lowest BIC\))?</th>",
                 lambda m: f"<th class='{m.group(1)}'>K={fk} (recommended{', lowest BIC' if m.group(2) else ''})</th>",
                 doc, count=1)
    return doc


_pooled_cache = {}


def pooled_events(run):
    """For every event the run clustered (pooled_cluster_labels.csv, in its order): its annotation set,
    recording file, event number and database event id, matched through the input files the run was made
    from. Cached per run."""
    out_dir = Path(run["out_dir"])
    pooled_p = out_dir / "pooled_cluster_labels.csv"
    key = (int(run["id"]), _stamp(pooled_p))
    with LOCK:
        if key in _pooled_cache:
            return _pooled_cache[key]
    pooled = pd.read_csv(pooled_p, usecols=["source_file", "source_row"])
    in_dir = out_dir / "inputs"
    set_ids = jload(run.get("set_ids_json"), []) or []
    with db() as con:
        sets = {s["id"]: s for s in rows(con, f"SELECT id, name, experiment_id FROM annotation_sets WHERE id IN "
                                              f"({','.join('?' * len(set_ids)) or 'NULL'})", tuple(set_ids))}
        exp = one(con, "SELECT name FROM experiments WHERE id=?", (run["experiment_id"],)) or {"name": ""}
        known = {(r["set_id"], r["file_name"], int(r["event_no"])): r["id"] for r in rows(con, """
            SELECT e.id, e.set_id, e.event_no, r.file_name FROM cluster_labels l
            JOIN events e ON e.id=l.event_id JOIN recordings r ON r.id=e.recording_id WHERE l.run_id=?""",
            (run["id"],)) if r["event_no"] is not None}
    from .jobs import _slug
    prefixes = [(f"{_slug(exp['name'])}__{_slug(sets[s]['name'])}__", s) for s in set_ids if s in sets]
    inputs, out = {}, []
    for r in pooled.itertuples(index=False):
        fname = os.path.basename(str(r.source_file))
        if fname not in inputs:
            try:
                inputs[fname] = pd.read_csv(in_dir / fname, usecols=["event_id", "file_name"])
            except Exception:   # noqa: BLE001
                inputs[fname] = None
        df = inputs[fname]
        sid = next((s for p, s in prefixes if fname.startswith(p)), set_ids[0] if len(set_ids) == 1 else None)
        ev_no, file_name = None, None
        j = int(r.source_row) - 2
        if df is not None and 0 <= j < len(df):
            ev_no = df.iloc[j]["event_id"]
            file_name = df.iloc[j]["file_name"]
        ev_no = int(ev_no) if ev_no is not None and pd.notna(ev_no) else None
        out.append({"set_id": sid, "annotation_set": sets[sid]["name"] if sid in sets else "",
                    "file_name": file_name, "event_id": ev_no, "db_event_id": known.get((sid, file_name, ev_no)),
                    "source_file": fname, "source_row": int(r.source_row)})
    with LOCK:
        _pooled_cache[key] = out
        while len(_pooled_cache) > 8:
            _pooled_cache.pop(next(iter(_pooled_cache)))
    return out


def chosen_labels_frame(run, sw, k):
    """labels.csv at K = k: the same columns as the run's labels.csv (annotation_set, file_name, event_id,
    db_event_id, cluster), matched to the events through the input files the run was made from."""
    lab = sw.labels_by_k[int(k)]
    out = [{"annotation_set": e["annotation_set"], "file_name": e["file_name"], "event_id": e["event_id"],
            "db_event_id": e["db_event_id"], "cluster": f"C{int(lab[i])}"} for i, e in enumerate(pooled_events(run))]
    df = pd.DataFrame(out, columns=["annotation_set", "file_name", "event_id", "db_event_id", "cluster"])
    df["event_id"] = df["event_id"].astype("Int64")
    df["db_event_id"] = df["db_event_id"].astype("Int64")
    return df.sort_values(["annotation_set", "file_name", "event_id"], kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------ one point of a 3D plot: its event and trace
def labels_at(run, k):
    """Cluster of every clustered event at K (the recommended K from the run's own file, others from the sweep)."""
    k = int(k)
    if k == int(run.get("final_k") or 0):
        p = Path(run["out_dir"]) / "pooled_cluster_labels.csv"
        return pd.read_csv(p, usecols=["cluster"])["cluster"].to_numpy(dtype=int)
    return load_sweep(run).labels_by_k[k]


def point_index(run, k, c, j):
    """Row of pooled_cluster_labels.csv shown as point j of cluster c's trace at K (traces list a cluster's
    events in file order, as clustering.py builds them)."""
    idx = np.flatnonzero(labels_at(run, k) == int(c))
    if not 0 <= int(j) < len(idx):
        raise IndexError("no such point")
    return int(idx[int(j)]), len(idx)


def feature_ranks(pooled, feats):
    """Every event's rank on every feature among all events of the run: 0 = lowest value, 1 = highest
    (ties share their middle rank; None where the value is missing). Rows = events, columns = feats."""
    out = np.full((len(pooled), len(feats)), np.nan)
    for j, f in enumerate(feats):
        v = pooled[f].to_numpy(dtype=float)
        ok = np.isfinite(v)
        n = int(ok.sum())
        if n == 0:
            continue
        srt = np.sort(v[ok])
        lo = np.searchsorted(srt, v, side="left")
        hi = np.searchsorted(srt, v, side="right")
        mid = (lo + hi - 1) / 2.0                     # 0-based rank; ties share their middle rank
        out[:, j] = np.where(ok, mid / (n - 1) if n > 1 else 0.5, np.nan)
    return out


def _labels_of(feats):
    from . import vendor
    try:
        lab_of = vendor.clustering()._feature_label
    except Exception:   # noqa: BLE001
        lab_of = str
    return [lab_of(f) for f in feats]


def radar(run, pooled, feats, k, c, i):
    """Where the event stands on every feature of the run, as a rank among all events the run clustered
    (0 = lowest value, 1 = highest), with the median rank of its cluster's events for comparison. Ranks
    put features with different units and skewed spreads on one scale."""
    ranks = feature_ranks(pooled, feats)
    in_c = labels_at(run, k) == int(c)

    def r4(x):
        return None if not np.isfinite(x) else round(float(x), 4)
    med = [r4(np.nanmedian(ranks[in_c, j])) if np.isfinite(ranks[in_c, j]).any() else None
           for j in range(len(feats))]
    return {"features": feats, "labels": _labels_of(feats), "event": [r4(x) for x in ranks[i]],
            "cluster_median": med}


def run_read_at(run):
    """When the run read its events (its job started); an event saved after that changed after the run."""
    with db() as con:
        j = one(con, "SELECT started_at FROM jobs WHERE id=?", (run["job_id"],)) if run.get("job_id") else None
    return float((j and j["started_at"]) or run.get("created_at") or 0)


TRACE_MARGIN = 0.5          # signal shown around an event: half its length on each side
TRACE_POINTS = 700          # points per channel for one point (min/max envelope beyond that)
PREVIEW_POINTS = 200        # points per channel in the cached previews (report_views.preview_part)
PREVIEW_PART = 100          # events per cached preview file
_MARKS = {"opt": [("O1", "event_start", "optical_base"), ("O2", "event_plateau", "optical_rise"),
                  ("O3", "event_end", "optical_end")],
          "optref": [("R1", "event_start", "opticalre_base"), ("R2", "event_plateau", "opticalre_rise"),
                     ("R3", "event_end", "opticalre_end")],
          "elec": [("E1", "entry_base_t", "entry_base"), ("E2", "entry_peak_t", "entry_peak"),
                   ("E3", "exit_peak_t", "exit_peak"), ("E4", "exit_base_t", "exit_base")]}


def _sig(v):
    return None if v is None or not np.isfinite(v) else float(f"{float(v):.5g}")


def event_trace(e, rec, points, compact=False):
    """The signal around an event on its three channels (optical, optical ref, electrical) with its
    landmarks, read from the display store like the Tagger. compact: y only, the samples evenly spread
    from t0 to t1 of each channel (for the cached previews)."""
    from . import store
    if not rec or rec["status"] != "ready" or not rec["zarr_path"]:
        return None
    times = [e[t] for t in ("window_start", "window_end", "event_start", "event_plateau", "event_end",
                            "entry_base_t", "entry_peak_t", "exit_peak_t", "exit_base_t") if e[t] is not None]
    if e["window_start"] is not None and e["window_end"] is not None:
        a, b = e["window_start"], e["window_end"]
    elif times:
        a, b = min(times), max(times)
    else:
        return None
    span = max(b - a, 0.01)
    t0, t1 = max(0.0, a - TRACE_MARGIN * span), min(float(rec["duration"]), b + TRACE_MARGIN * span)
    try:
        attrs = store.group_attrs(rec["zarr_path"])
    except Exception:   # noqa: BLE001
        return None
    fs, n = float(rec["display_fs"]), int(rec["display_n"])
    chans = {int(x["index"]): x for x in (jload(rec["channels_json"], []) or attrs.get("channels", []))}
    traces = []
    for role, ch in (("opt", rec["role_opt"]), ("optref", rec["role_optref"]), ("elec", rec["role_elec"])):
        if ch is None:
            continue
        try:
            x, y, _ = store.read_window(rec["zarr_path"], int(ch), t0, t1, fs, n, attrs.get("levels", []),
                                        attrs.get("pyramid_factor", 10), budget=points)
        except Exception:   # noqa: BLE001
            continue
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        lm = []
        for lab, tk, vk in _MARKS[role]:
            if e[tk] is None:
                continue
            v = e[vk]
            if v is None:
                v = float(store.values_at(rec["zarr_path"], int(ch), [e[tk]], fs, n)[0])
            lm.append({"label": lab, "t": round(float(e[tk]), 6), "v": _sig(v)})
        c_ = chans.get(int(ch), {})
        tr = {"role": role, "name": c_.get("name", f"ch{ch}"), "units": c_.get("units", ""), "marks": lm}
        if compact:
            # samples as levels 0..999 between the channel's lowest and highest value (-1 = missing):
            # plenty for a small graph and a fraction of the size
            fin = np.isfinite(y)
            lo_, hi_ = (float(y[fin].min()), float(y[fin].max())) if fin.any() else (0.0, 1.0)
            q = np.where(fin, np.round((y - lo_) / ((hi_ - lo_) or 1.0) * 999), -1).astype(int)
            tr.update(x0=round(float(x[0]), 6) if len(x) else t0, x1=round(float(x[-1]), 6) if len(x) else t1,
                      lo=_sig(lo_), hi=_sig(hi_), q=q.tolist())
        else:
            tr.update(t=[round(float(v), 6) for v in x], y=[None if not np.isfinite(v) else float(v) for v in y])
        traces.append(tr)
    return {"t0": t0, "t1": t1, "a": a, "b": b, "channels": traces}


def _event_state(eid, read_at):
    """(event row, recording row, status) of a clustered event now: ok / changed / deleted / missing."""
    if eid is None:
        return None, None, "missing"
    with db() as con:
        e = one(con, "SELECT * FROM events WHERE id=?", (int(eid),))
        rec = one(con, "SELECT * FROM recordings WHERE id=?", (e["recording_id"],)) if e else None
    if e is None:
        return None, None, "missing"
    if e["deleted"]:
        return e, rec, "deleted"
    return e, rec, ("changed" if (e["updated_at"] or 0) > read_at else "ok")


def _event_ref(e, rec, pe):
    return {"id": e["id"], "event_no": e["event_no"], "set_id": e["set_id"], "recording_id": e["recording_id"],
            "file_name": rec["file_name"] if rec else pe["file_name"]}


def point_info(run, k, c, j):
    """Everything the report's event panel shows for one point: the event, the run's feature values,
    whether the event changed after the run, and the signal around it (three channels, landmarks)."""
    i, n_c = point_index(run, k, c, j)
    pooled = pd.read_csv(Path(run["out_dir"]) / "pooled_cluster_labels.csv")
    feats = [f for f in pooled.columns if f not in ("source_file", "source_row", "cluster")]
    row = pooled.iloc[i]
    pe = pooled_events(run)[i]
    out = {"k": int(k), "cluster": int(c), "j": int(j), "n_in_cluster": n_c,
           "file": pe["source_file"], "row": pe["source_row"], "set": pe["annotation_set"],
           "features": {f: (None if pd.isna(row[f]) else float(row[f])) for f in feats},
           "event": None, "status": "missing", "trace": None}
    out["radar"] = radar(run, pooled, feats, int(k), int(c), i)
    e, rec, out["status"] = _event_state(pe["db_event_id"], run_read_at(run))
    if e is None:
        return out
    out["event"] = _event_ref(e, rec, pe)
    if out["status"] != "deleted":
        out["trace"] = event_trace(e, rec, TRACE_POINTS)
    return out


# ------------------------------------------------------------------ cached previews of every event
# The report page downloads the previews of all of a run's events in the background (when "Show graph" is
# on), so hovering is instant. They are made once per state of the run's events and kept on disk; their
# address carries that state (the "stamp"), so the browser can keep them too. An edit or a deletion of one
# of the run's events gives a new stamp, and the previews are made again.
def preview_stamp(run):
    import hashlib
    with db() as con:
        r = one(con, """SELECT COUNT(*) AS n, MAX(e.updated_at) AS u, SUM(e.deleted) AS d
                        FROM cluster_labels l JOIN events e ON e.id=l.event_id WHERE l.run_id=?""", (run["id"],))
    key = f"{cfg().VERSION}|{run['id']}|{run.get('out_dir')}|{r['n']}|{r['u']}|{r['d']}|{PREVIEW_POINTS}"
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def preview_manifest(run, vk):
    """What the page needs besides the previews: the clusters at the report's K (to find a point's event),
    every event's feature ranks (for the radar) and values (for the histograms, 0.1.35) and how the
    previews are split into files."""
    pooled = pd.read_csv(Path(run["out_dir"]) / "pooled_cluster_labels.csv")
    feats = [f for f in pooled.columns if f not in ("source_file", "source_row", "cluster")]
    ranks = feature_ranks(pooled, feats)
    n = len(pooled)
    return {"stamp": preview_stamp(run), "n": n, "part_size": PREVIEW_PART,
            "parts": (n + PREVIEW_PART - 1) // PREVIEW_PART, "vk": int(vk),
            "labels_vk": labels_at(run, vk).tolist(), "features": feats, "feature_labels": _labels_of(feats),
            "ranks": [[None if not np.isfinite(x) else round(float(x), 4) for x in row] for row in ranks],
            "values": [[None if not np.isfinite(x) else float(f"{x:.6g}") for x in row]
                       for row in pooled[feats].to_numpy(dtype=float)]}


def preview_part(run, part, stamp):
    """Gzipped JSON of the previews of events part*PREVIEW_PART .. (part+1)*PREVIEW_PART-1 (pooled order),
    from <run>/nanotag_previews/<stamp>/, made on first request. None if the stamp is not current."""
    import gzip
    if stamp != preview_stamp(run):
        return None
    d = Path(run["out_dir"]) / "nanotag_previews" / stamp
    f = d / f"p{int(part)}.json.gz"
    if f.exists():
        return f.read_bytes()
    pooled = pd.read_csv(Path(run["out_dir"]) / "pooled_cluster_labels.csv")
    feats = [x for x in pooled.columns if x not in ("source_file", "source_row", "cluster")]
    lo, hi = int(part) * PREVIEW_PART, min(len(pooled), (int(part) + 1) * PREVIEW_PART)
    if lo >= hi:
        return None
    pes = pooled_events(run)
    read_at = run_read_at(run)
    items = []
    for i in range(lo, hi):
        row, pe = pooled.iloc[i], pes[i]
        it = {"i": i, "file": pe["source_file"], "row": pe["source_row"], "set": pe["annotation_set"],
              "features": {x: (None if pd.isna(row[x]) else float(row[x])) for x in feats},
              "event": None, "status": "missing", "trace": None}
        e, rec, it["status"] = _event_state(pe["db_event_id"], read_at)
        if e is not None:
            it["event"] = _event_ref(e, rec, pe)
            if it["status"] != "deleted":
                try:
                    it["trace"] = event_trace(e, rec, PREVIEW_POINTS, compact=True)
                except Exception as ex:     # noqa: BLE001 (one bad event never stops the others)
                    log.warning("run %s event %s: preview failed: %s", run["id"], e["id"], ex)
        items.append(it)
    data = gzip.compress(json.dumps({"part": int(part), "items": items}, separators=(",", ":")).encode(), 6)
    try:
        d.mkdir(parents=True, exist_ok=True)
        for old in d.parent.iterdir():          # previews of earlier states of the events are not needed
            if old.is_dir() and old.name != stamp:
                shutil.rmtree(old, ignore_errors=True)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        tmp.write_bytes(data)
        os.replace(tmp, f)
    except OSError as ex:
        log.warning("run %s: preview cache not written: %s", run["id"], ex)
    return data


# ------------------------------------------------------------------ Explore other K: data for the 3D plot
def explore_payload(sw):
    """What the report page needs to redraw the Explore-other-K 3D plot on any X/Y/Z feature and to show
    each point's source file/row: the features of every event and its cluster at every K."""
    from . import vendor
    CL = vendor.clustering()
    src = sw.pooled["source_file"].astype(str).map(os.path.basename)
    files = list(pd.unique(src))
    idx = {f: i for i, f in enumerate(files)}
    return {
        "features": sw.features,
        "feature_labels": {f: CL._feature_label(f) for f in sw.features},
        "X": {f: [None if not np.isfinite(v) else round(float(v), 6) for v in sw.X_raw[f].to_numpy(dtype=float)]
              for f in sw.features},
        "labels": {str(k): sw.labels_by_k[k].tolist() for k in sw.ks},
        "files": files,
        "file_of": [idx[f] for f in src],
        "row": sw.pooled["source_row"].astype(int).tolist(),
        "duration_range": ([0, float(sw.X_raw["duration"].max()) + 5.0] if "duration" in sw.features else None),
    }


# ------------------------------------------------------------------ cluster median properties (0.1.20)
MEDIAN_TRACE_POINTS = 400   # points per channel of each cluster's example event


def cluster_medians(run, k):
    """Every cluster at K: its size, the median rank and the median value of each feature, and its most
    typical event (the one whose ranks are closest to the cluster's median ranks; events edited or deleted
    after the run are passed over) with the signal around it. Cached with the previews (same stamp)."""
    stamp = preview_stamp(run)
    d = Path(run["out_dir"]) / "nanotag_previews" / stamp
    f = d / f"medians2_K{int(k)}.json"
    if f.exists():
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):
            pass
    pooled = pd.read_csv(Path(run["out_dir"]) / "pooled_cluster_labels.csv")
    feats = [x for x in pooled.columns if x not in ("source_file", "source_row", "cluster")]
    ranks = feature_ranks(pooled, feats)
    vals = pooled[feats].to_numpy(dtype=float)
    labels = labels_at(run, k)
    pes = pooled_events(run)
    read_at = run_read_at(run)
    n_all = len(labels)
    out = {"k": int(k), "n": n_all, "features": feats, "feature_labels": _labels_of(feats), "clusters": []}
    import warnings
    for c in range(int(k)):
        idx = np.flatnonzero(labels == c)
        item = {"c": c, "n": int(len(idx)), "pct": round(100.0 * len(idx) / max(n_all, 1), 1),
                "rank": [None] * len(feats), "value": [None] * len(feats), "example": None,
                "members": [int(i) for i in idx]}          # rows of pooled_cluster_labels.csv ("Show all events")
        if len(idx):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN features
                mr = np.nanmedian(ranks[idx], axis=0)
                mv = np.nanmedian(vals[idx], axis=0)
                dist = np.nanmean(np.abs(ranks[idx] - mr), axis=1)
            item["rank"] = [None if not np.isfinite(x) else round(float(x), 4) for x in mr]
            item["value"] = [None if not np.isfinite(x) else _sig(float(x)) for x in mv]
            order = idx[np.argsort(np.where(np.isfinite(dist), dist, np.inf), kind="stable")]
            for i in order[:200]:
                pe = pes[int(i)]
                e, rec, status = _event_state(pe["db_event_id"], read_at)
                if status != "ok":
                    continue
                try:
                    tr = event_trace(e, rec, MEDIAN_TRACE_POINTS, compact=True)
                except Exception as ex:     # noqa: BLE001
                    log.warning("run %s event %s: example trace failed: %s", run["id"], e["id"], ex)
                    tr = None
                if not tr:
                    continue
                item["example"] = {"i": int(i), "file": pe["source_file"], "row": pe["source_row"],
                                   "event": {"event_no": e["event_no"], "file_name": rec["file_name"]},
                                   "rank": [None if not np.isfinite(x) else round(float(x), 4) for x in ranks[int(i)]],
                                   "trace": tr}
                break
        out["clusters"].append(item)
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(out, separators=(",", ":")))
        os.replace(tmp, f)
    except OSError as ex:
        log.warning("run %s: medians not cached: %s", run["id"], ex)
    return out


def run_source(run):
    """Where a run's events came from (0.1.30): its experiment, the annotation sets (with what made them:
    algorithm and checkpoint, QC corrections of / clone of) and the ABF files, each with the number of the
    run's events, and the conditions the run was limited to. From the events the run clustered (its labels),
    so the numbers are those of the report."""
    with db() as con:
        ids = [r["event_id"] for r in rows(con, "SELECT event_id FROM cluster_labels WHERE run_id=?", (run["id"],))]
        exp = one(con, "SELECT id, name FROM experiments WHERE id=?", (run["experiment_id"],))
        per = []
        for k in range(0, len(ids), 900):
            part = ids[k:k + 900]
            per += rows(con, f"""SELECT e.set_id, r.file_name, r.condition, r.experiment_id, COUNT(*) AS n
                                 FROM events e JOIN recordings r ON r.id=e.recording_id
                                 WHERE e.id IN ({','.join('?' * len(part))}) GROUP BY e.set_id, r.id""", part)
        set_ids = [int(x) for x in jload(run["set_ids_json"], [])]
        sets = {r["id"]: r for r in rows(con, f"SELECT * FROM annotation_sets WHERE id IN "
                                              f"({','.join('?' * len(set_ids)) or 'NULL'})", set_ids)}
        exps = {r["id"]: r["name"] for r in rows(con, "SELECT id, name FROM experiments")}
    n_set = {}
    files = {}
    for r in per:
        n_set[r["set_id"]] = n_set.get(r["set_id"], 0) + r["n"]
        f = files.setdefault(r["file_name"], {"file": r["file_name"], "condition": r["condition"], "n": 0, "sets": []})
        f["n"] += r["n"]
        if r["set_id"] not in f["sets"]:
            f["sets"].append(r["set_id"])
    out_sets = []
    for sid in set_ids:
        s = sets.get(sid)
        src = jload(s.get("source_json"), {}) if s else {}
        src = src or {}
        about = []
        if s and s["kind"] == "nn":
            from .algorithms import describe
            about.append(describe(src, "nn")[0])
        elif s:
            about.append({"import": "imported", "manual": "tagged by hand"}.get(s["kind"], s["kind"]))
        if s and s.get("qc_of_set_id") is not None:
            o = sets.get(s["qc_of_set_id"])
            about.append("QC corrections of " + (o["name"] if o else (src.get("qc_of_name") or "a deleted set")))
        if src.get("cloned_from_name") and not (s and s.get("qc_of_set_id") is not None):
            about.append("clone of " + src["cloned_from_name"])
        out_sets.append({"id": sid, "name": s["name"] if s else f"set {sid} (deleted)", "about": "; ".join(about),
                         "experiment": exps.get(s["experiment_id"]) if s else None, "n": n_set.get(sid, 0)})
    p = jload(run.get("params_json"), {}) or {}
    fl = sorted(files.values(), key=lambda f: f["file"].lower())
    other = sorted({exps.get(r["experiment_id"]) for r in per if r["experiment_id"] != run["experiment_id"]} - {None})
    return {"experiment": exp["name"] if exp else None, "other_experiments": other, "sets": out_sets,
            "files": [{"file": f["file"], "condition": f["condition"], "n": f["n"],
                       "sets": [x["name"] for x in out_sets if x["id"] in f["sets"]]} for f in fl],
            "n": len(ids), "conditions": sorted(p.get("conditions") or [])}


def sweep_ks(run):
    """The K values whose clusters are known for this run (every K of its sweep, else the recommended K)."""
    try:
        return [int(x) for x in load_sweep(run).ks]
    except SweepUnavailable:
        return [int(run["final_k"])]
