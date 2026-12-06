"""Friendly cluster names and custom cluster colors in the pictures of a clustering HTML report.

The report's figures are PNG pictures made when the clustering ran, so a name given later
("C0 (Full)") or a color chosen later cannot be written into them. This module draws the affected
figures again with clustering.py's own figure functions, from the files the run saved
(pooled_cluster_labels.csv, k_breakdown.csv and, where needed, the clusters of every K - see
report_views.py), and hands them to the report page as it is served. Nothing on disk changes and the
clustering is not run again.

Which figures are drawn again, for the K the report is drawn at (the recommended Final K, or a K the
user chose):
  * K Selection (its pie carries the names and colors) and Feature Relationships - when that K has
    names or colors;
  * the Sankey plot - when that K has colors (it shows no names). Its colors start at that K and
    follow each cluster's lineage to the other K values, as clustering.py draws it;
  * the per-K pies of the "Explore other K" tab - for every K that has names or colors.
A name can have several lines; the first is shown in brackets after "C0", the others below it.

The K Selection figure has two halves: the BIC curve, which older runs did not save as a file, and the
cluster-proportions pie, which carries the names. So that the pie always gets its names, the figure
is put together from the report's own picture (the BIC half and the heading, pixel for pixel) and
a freshly drawn pie (clustering.py's fig_kselection, right half only). The geometry is checked
against the original picture first. Only if that check fails (e.g. a report made with an older
plotting library) is the whole figure redrawn, with the BIC curve taken from the run's saved sweep,
its job log or, if neither is there, from fitting the GMM sweep again with the same seeds.
"""
import base64
import io
import logging
import re
from collections import OrderedDict
from pathlib import Path

from . import report_views as RV

log = logging.getLogger("nanotag.report_figs")

_lock = RV.LOCK                 # shared with report_views: clustering.py's PALETTE is swapped while drawing
_cache = OrderedDict()          # (run id, report file stamp, figure, names, colors) -> value
_CACHE_MAX = 160
REFIT_MAX_EVENTS = 60000        # above this the BIC sweep is not refitted inside a web request


def _remember(key, make):
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    val = make()
    _cache[key] = val
    while len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)
    return val


def _b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)     # same as clustering.py's report
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _display(names_k):
    """{"0": "Full\\nNarrow"} -> {0: "C0 (Full)\\nNarrow"}"""
    out = {}
    for c, n in (names_k or {}).items():
        if str(n).strip():
            out[int(c)] = RV.display_name(int(c), n)
    return out


def _bic_from_log(job_log, ks):
    """BIC per K from the last 'GMM sweep' table in the job log, or None."""
    if not job_log:
        return None
    parts = re.split(r"\[3\] GMM sweep K = 1 \.\. \d+", job_log)
    if len(parts) < 2:
        return None
    bic = {}
    for line in parts[-1].splitlines()[1:]:
        m = re.match(r"^(?:\[\d\d:\d\d:\d\d\])?\s+(\d+)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$", line)
        if m:
            bic[int(m.group(1))] = float(m.group(2))
        elif bic:
            break
    return bic if sorted(bic) == list(ks) else None


def _bic_refit(CL, pooled, features, ks, final_k, final_counts):
    """Fit the GMM sweep again exactly as clustering.py did (same preprocessing and seeds)."""
    import numpy as np
    if len(pooled) > REFIT_MAX_EVENTS:
        return None
    combined = pooled[["source_file", "source_row"] + features].copy()
    combined["_file_order"] = 0
    _, _, Xs, feats = CL.preprocess_combined(combined, list(features), True, None)
    if list(feats) != list(features) or len(Xs) != len(pooled):
        return None
    bic = {}
    for k in ks:
        g = CL.fit_gmm(Xs, k, 42 + k, 15)
        bic[k] = float(g.bic(Xs))
        if k == final_k:                      # the refit must reproduce the run's clusters
            sizes = sorted(np.bincount(g.predict(Xs), minlength=k).tolist(), reverse=True)
            if sizes != sorted(final_counts, reverse=True):
                return None
    return bic


def _wrap_lines(full, width):
    import textwrap
    if width is None:
        return full
    return "\n".join(textwrap.fill(line, width) if line else line for line in full.split("\n"))


def _fit_pie_labels(fig, disp):
    """Wrap long names on the K Selection pie onto several lines so that a label on the pie's left
    side stays clear of the BIC panel (clustering.py writes each label as given)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    if fig.canvas is None or not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    rend = fig.canvas.get_renderer()
    limit = fig.axes[0].get_window_extent(rend).x1 + 0.08 * fig.dpi
    texts = [(t, t.get_text()) for t in fig.axes[1].texts if t.get_text() in set(disp.values())]
    for t, full in texts:                       # only a label that reaches the BIC panel is wrapped
        for width in (None, 28, 22, 18, 15, 12, 10, 8):
            t.set_text(_wrap_lines(full, width))
            if t.get_window_extent(rend).x0 >= limit:
                break


def _kselection(CL, R, disp, pal, chosen=None):
    """clustering.py's K Selection figure with names and colors (and the chosen-K wording)."""
    with RV.vendor_palette(CL, pal):
        fig = CL.fig_kselection(R, names=disp)
    if chosen:
        RV.patch_kselection(fig, R["K"], chosen)
    if disp:
        _fit_pie_labels(fig, disp)
    return fig


def _ksel_composite(CL, R, disp, pal, ks, orig_b64):
    """K Selection figure = the original picture's BIC half and heading + the pie drawn with names/colors.

    Returns PNG base64, or None when the original picture does not line up with what
    clustering.py draws today (then the caller redraws the whole figure instead).
    """
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.transforms import Bbox
    from PIL import Image
    DPI = 110
    O = np.asarray(Image.open(io.BytesIO(base64.b64decode(orig_b64))).convert("RGB"))
    h0, w0 = O.shape[:2]
    Rd = dict(R, bic={k: 0.0 for k in ks}, k_bic=ks[0])       # the BIC half drawn here is thrown away

    def draw(names, p):
        with RV.vendor_palette(CL, p):
            fig = CL.fig_kselection(Rd, names=names)
        FigureCanvasAgg(fig)
        fig.dpi = DPI
        if names:
            _fit_pie_labels(fig, names)
        return fig, fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.1)

    def render(fig, box):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=DPI, bbox_inches=box)
        return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))

    figA, tA = draw({}, None)
    fw, fh = figA.get_size_inches()
    split = figA.axes[0].get_position().x1 * fw + 0.06        # just right of the BIC panel (inches)
    band = 0.90 * fh                                          # above this: only the figure heading
    # The original picture shares its right, top and bottom edges with figure A (only the width of
    # the BIC tick labels differs), so its left edge follows from its width.
    xO0 = tA.x1 - w0 / DPI
    if xO0 > split - 0.5:
        return None
    A = render(figA, Bbox.from_extents(xO0, tA.y0, tA.x1, tA.y1))
    if A.shape != O.shape:
        return None
    xs = int(round((split - xO0) * DPI))
    diff = np.abs(A[:, xs:].astype(int) - O[:, xs:].astype(int)).max(axis=2)
    if (diff > 96).mean() > 0.004:                            # pie half must be the same picture
        return None

    figB, tB = draw(disp, pal)
    U = Bbox.from_extents(xO0, min(tA.y0, tB.y0), max(tA.x1, tB.x1), max(tA.y1, tB.y1))
    out = render(figB, U).copy()
    oy = int(round((U.y1 - tA.y1) * DPI))                     # where the original sits in the new canvas
    yb = oy + int(round((tA.y1 - band) * DPI))
    out[:, :xs] = 255
    out[:yb, :] = 255
    hh = min(h0, out.shape[0] - oy)
    out[oy:oy + hh, :xs] = O[:hh, :xs]                        # BIC half, exactly as in the report
    ww = min(w0, out.shape[1])
    out[oy:yb, :ww] = O[:yb - oy, :ww]                        # heading, exactly as in the report
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def default_view(run):
    """The run's own report, drawn at the recommended Final K."""
    return {"k": int(run.get("final_k") or 0), "report": Path(run.get("out_dir") or "") / "cluster_report.html",
            "chosen": False}


def figures(run, names, colors=None, view=None, job_log=None):
    """Figures of one report redrawn with friendly names and custom colors.

    names: {"<K>": {"<cluster>": "name"}}; colors: {"<K>": {"<cluster>": "#RRGGBB"}};
    view: which report (default_view(run), or a report at a chosen K - see web.cluster_report_k).
    Returns {} when there are no names or colors, otherwise {"ksel": png_b64, "pairs": png_b64,
    "sankey": png_b64, "pies": {"<K>": png_b64}, "skipped": [..]} holding only the figures that changed.
    """
    names = {str(k): v for k, v in (names or {}).items() if _display(v)}
    colors = {str(k): {str(c): x for c, x in v.items() if RV.clean_color(x)} for k, v in (colors or {}).items()}
    colors = {k: v for k, v in colors.items() if v}
    if not names and not colors:
        return {}
    view = view or default_view(run)
    out_dir = Path(run.get("out_dir") or "")
    rep, pooled_p, kb_p = Path(view["report"]), out_dir / "pooled_cluster_labels.csv", out_dir / "k_breakdown.csv"
    if not (rep.exists() and pooled_p.exists() and kb_p.exists()):
        return {"skipped": ["ksel", "pairs", "pies", "sankey"]}
    st = rep.stat()
    stamp = (int(run["id"]), str(rep), st.st_mtime_ns, st.st_size)
    out = {"pies": {}, "skipped": []}
    with _lock:
        import numpy as np
        import pandas as pd
        from . import vendor
        CL = vendor.clustering()

        def data():
            pooled = pd.read_csv(pooled_p)
            feats = [c for c in pooled.columns if c not in ("source_file", "source_row", "cluster")]
            kb = pd.read_csv(kb_p)
            counts = {int(k): [int(n) for n in g.sort_values("_c")["N"]]
                      for k, g in kb.assign(_c=kb["Cluster"].astype(str).str[1:].astype(int)).groupby("K")}
            m = re.search(r'<h2>K Selection</h2>\s*<div class="card">\s*<img class="report-fig" '
                          r'src="data:image/png;base64,([^"]+)"', rep.read_text(encoding="utf-8", errors="replace"))
            return pooled, feats, counts, (m.group(1) if m else None)
        pooled, feats, counts, ksel_orig = _remember(stamp + ("data",), data)
        ks = sorted(counts)
        final_k = int(run.get("final_k") or (pooled["cluster"].max() + 1))
        K = int(view.get("k") or final_k)
        chosen = final_k if view.get("chosen") else None

        def sweep():
            return RV.load_sweep(run)

        # ---- per-K pies of the "Explore other K" tab (clustering.py's pie, relabelled / recolored)
        for k_s in sorted(set(names) | set(colors), key=int):
            k = int(k_s)
            if k not in counts:
                continue
            disp = _display(names.get(k_s))
            pal = RV.palette(CL, colors.get(k_s))

            def pie(k=k, disp=disp, pal=pal):
                with RV.vendor_palette(CL, pal):
                    fig = CL._fig_k_pie(np.repeat(np.arange(k), counts[k]), k)
                for t in fig.axes[0].texts:
                    m = re.fullmatch(r"C(\d+)", t.get_text())
                    if m and int(m.group(1)) in disp:
                        t.set_text(disp[int(m.group(1))])
                return _b64(fig)
            out["pies"][k_s] = _remember(stamp + ("pie", k, tuple(sorted(disp.items())), tuple(pal)), pie)

        # ---- figures of the report's K: Feature Relationships, K Selection, Sankey
        disp = _display(names.get(str(K)))
        cK = colors.get(str(K))
        if not (disp or cK):
            return out
        pal = RV.palette(CL, cK)
        key = (tuple(sorted(disp.items())), tuple(pal))
        if K == final_k:
            labels = pooled["cluster"].to_numpy(dtype=int)
        else:
            try:
                labels = sweep().labels_by_k[K]
            except Exception as e:      # noqa: BLE001
                log.warning("run %s: clusters at K=%s unavailable: %s", run["id"], K, e)
                out["skipped"] += ["ksel", "pairs", "sankey"]
                return out
        R = {"features": feats, "X_raw": pooled[feats].astype(float), "labels": labels, "K": K}

        def pairs():
            with RV.vendor_palette(CL, pal):
                return _b64(CL.fig_report_pairs(R, names=disp))
        out["pairs"] = _remember(stamp + ("pairs", K) + key, pairs)

        if cK:
            def sankey():
                try:
                    sw = sweep()
                except Exception as e:  # noqa: BLE001
                    log.warning("run %s: Sankey in custom colors unavailable: %s", run["id"], e)
                    return None
                with RV.vendor_palette(CL, pal):
                    fig = CL.fig_cluster_sankey({"labels_by_k": sw.labels_by_k, "K": K})
                if chosen:
                    RV.patch_sankey(fig, K, chosen)
                return _b64(fig)
            sk = _remember(stamp + ("sankey", K, tuple(pal)), sankey)
            if sk:
                out["sankey"] = sk
            else:
                out["skipped"].append("sankey")

        if not chosen:
            def composite():
                if not ksel_orig:
                    return None
                try:
                    return _ksel_composite(CL, R, disp, pal, ks, ksel_orig)
                except Exception as e:          # noqa: BLE001
                    log.warning("run %s: K Selection composite failed: %s", run["id"], e)
                    return None
            ksel = _remember(stamp + ("ksel-composite",) + key, composite)
            if ksel:
                out["ksel"] = ksel
                return out

        def bic():
            k_bic = int(run.get("k_bic") or 0)
            try:                                # the run's saved sweep (or a report at a chosen K: always there)
                sw = RV.load_sweep(run, allow_refit=bool(chosen))
                return dict(sw.bic)
            except Exception:                   # noqa: BLE001
                pass
            for how, b in (("job log", lambda: _bic_from_log(job_log, ks)),
                           ("refit", lambda: _bic_refit(CL, pooled, feats, ks, final_k, counts.get(final_k, [])))):
                try:
                    v = b()
                except Exception as e:      # noqa: BLE001 - never break the report over a picture
                    log.warning("run %s: BIC curve from %s failed: %s", run["id"], how, e)
                    v = None
                if v and min(v, key=v.get) == k_bic:
                    return v
            return None
        b = _remember(stamp + ("bic",), bic)
        if b:
            Rk = dict(R, bic=b, k_bic=int(run["k_bic"]))
            out["ksel"] = _remember(stamp + ("ksel", K) + key, lambda: _b64(_kselection(CL, Rk, disp, pal, chosen)))
        else:
            out["skipped"].append("ksel")
    return out
