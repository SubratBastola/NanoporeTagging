"""A clustering report as ONE self-contained HTML file, to send to people without a NanoTag account.

The report page on the server loads plotly.js, the Explore data and the event previews from the server, so a
copy saved by the browser opens blank. The exported file carries everything inside it:

  * the report as clustering.py wrote it (its own copy of plotly.js included), at the K being viewed;
  * the cluster names and colors, and the figures redrawn with them;
  * the Explore-other-K data (every K of the run's sweep), so its K choice and axis choices work;
  * the preview (three channels and landmarks) and radar of every event, gzipped inside the page;
  * the Cluster median properties at every K (unless left out).

Left out: everything that needs the server or is for the lab only (renaming, Reassign colors, View in
Tagger, links to other reports and downloads) and anything that names a user. ABF file names and event
numbers stay. The file is cached next to the run's previews (nanotag_previews/<stamp>/) until the events,
names or colors change.
"""
import base64
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path

from . import report_views as RV
from .config import cfg

log = logging.getLogger("nanotag.report_export")

MAX_PREVIEW_BYTES = 30_000_000     # gzipped previews above this are left out (the file stays small enough to mail)
EVENT_KEYS = ("event_no", "file_name")


def _previews(run, man):
    """Every event's preview item (pooled order), without database ids."""
    items = []
    for p in range(man["parts"]):
        data = RV.preview_part(run, p, man["stamp"])
        if data is None:
            raise RuntimeError("the events changed while the report was exported; please try again")
        for it in json.loads(gzip.decompress(data))["items"]:
            ev = it.get("event")
            it["event"] = {k: ev[k] for k in EVENT_KEYS if k in ev} if ev else None
            items.append(it)
    return items


def _pack(items):
    raw = json.dumps(items, separators=(",", ":")).encode()
    return base64.b64encode(gzip.compress(raw, 9)).decode("ascii")


def _medians(run, k, ks):
    out = {}
    for kk in sorted(set(ks) | {k}):
        try:
            out[str(kk)] = RV.cluster_medians(run, kk)
        except (RV.SweepUnavailable, KeyError, OSError, ValueError) as e:
            log.warning("run %s: export without the medians at K = %s: %s", run["id"], kk, e)
    return out


def build(run, view, boot, script, medians=True, source=True, hists=True):
    """The exported HTML (str). `boot` is the report page's own NANOTAG_REPORT (names, colors, figures,
    palette, Ks); `script` is report_names.js; medians=False leaves out Cluster median properties;
    source=False leaves out the Data source section (annotation sets and files; the experiment name stays);
    hists=False leaves out the Feature histograms section."""
    doc = Path(view["report"]).read_text(encoding="utf-8", errors="replace")
    k = int(view["k"])
    data = {"explore": None, "manifest": None, "previews": None, "previews_note": "", "medians": None}
    if medians:
        data["medians"] = _medians(run, k, RV.sweep_ks(run))
    try:
        data["explore"] = RV.explore_payload(RV.load_sweep(run))
    except RV.SweepUnavailable as e:
        log.info("run %s: export without Explore data: %s", run["id"], e)
    try:
        man = RV.preview_manifest(run, k)
        items = _previews(run, man)
        packed = _pack(items)
        if len(packed) > MAX_PREVIEW_BYTES:
            for it in items:
                it["trace"] = None
            packed = _pack(items)
            data["previews_note"] = ("The signal previews were left out of this copy of the report to keep the "
                                     "file small.")
        data["manifest"] = {x: man[x] for x in ("n", "vk", "labels_vk", "features", "feature_labels", "ranks",
                                                    "values")}
        data["manifest"].update(part_size=max(1, man["n"]), parts=1, stamp="export")
        data["previews"] = packed
    except (RV.SweepUnavailable, KeyError, OSError, ValueError, RuntimeError) as e:
        log.warning("run %s: export without event previews: %s", run["id"], e)
        data["previews_note"] = "The event previews are not available in this copy of the report."
    out = {"export": True, "run_id": None, "final_k": k, "recommended_k": boot.get("recommended_k"),
           "chosen": bool(view["chosen"]), "k_bic": boot.get("k_bic"), "names": boot.get("names") or {},
           "colors": boot.get("colors") or {}, "palette": boot.get("palette") or [], "figs": boot.get("figs") or {},
           "chosen_ks": [], "max_lines": boot.get("max_lines"), "max_line": boot.get("max_line"), "urls": {},
           "data": data, "experiment": (boot.get("source") or {}).get("experiment"),
           "source": boot.get("source") if source else None, "hists": bool(hists)}
    js = json.dumps(out, separators=(",", ":")).replace("</", "<\\/")
    code = script.replace("</script", "<\\/script")
    extra = f"<script>window.NANOTAG_REPORT = {js};</script>\n<script>\n{code}\n</script>\n"
    i = doc.rfind("</body>")
    return doc[:i] + extra + doc[i:] if i >= 0 else doc + extra


def cached(run, view, boot, script, medians=True, source=True, hists=True):
    """build(), kept as nanotag_previews/<stamp>/export_K<k>_<hash>.html while nothing it shows changes."""
    stamp = RV.preview_stamp(run)
    key = json.dumps([cfg().VERSION, stamp, int(view["k"]), str(view["report"]), boot.get("names"),
                      boot.get("colors"), hashlib.sha1(script.encode()).hexdigest(), bool(medians),
                      bool(source), boot.get("source"), bool(hists)],
                     sort_keys=True, default=str)
    h = hashlib.sha1(key.encode()).hexdigest()[:12]
    d = Path(run["out_dir"]) / "nanotag_previews" / stamp
    tag = ('' if medians else 'm0') + ('' if source else 's0') + ('' if hists else 'h0')
    f = d / f"export_K{int(view['k'])}{tag}_{h}.html"
    if f.exists():
        return f.read_text(encoding="utf-8")
    doc = build(run, view, boot, script, medians, source, hists)
    try:
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob(f"export_K{int(view['k'])}{tag}_*.html"):
            old.unlink(missing_ok=True)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        tmp.write_text(doc, encoding="utf-8")
        os.replace(tmp, f)
    except OSError as e:
        log.warning("run %s: export not cached: %s", run["id"], e)
    return doc
