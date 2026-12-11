"""Flask web application (pages, REST endpoints, uploads, exports) + the Dash Tagger."""
import html as _html
import io
import json
import math
import os
import re
import shutil
import socket
import threading
import time
import uuid
import zipfile
from functools import wraps
from pathlib import Path

from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template, request,
                   send_file, session, stream_with_context, url_for)
from flask_login import LoginManager, current_user, login_required, login_user, logout_user

from . import annotations as A
from . import auth, deletion, folder_import, jobs, legacy, naming, store
from . import qc as QC
from .config import cfg
from .db import EVENT_FIELDS, db, jdump, jload, migrate, now, one, rows, tx

CHUNK_SIZE = 16 * 1024 * 1024
ABF_EXTS = (".abf",)
SESSION_MAX_AGE = 12 * 3600          # sign in again after 12 h


def create_app():
    c = cfg()
    c.ensure_dirs()
    migrate()
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"),
                static_folder=str(Path(__file__).parent / "static"), static_url_path="/static")
    app.config.update(
        SECRET_KEY=c.SECRET_KEY,
        MAX_CONTENT_LENGTH=64 * 1024 * 1024,   # forms/CSV; big files use the chunked uploader
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_PERMANENT=False,            # session cookie ends when the browser closes
        SEND_FILE_MAX_AGE_DEFAULT=None,
    )
    # gzip text responses (pages, JSON, the Tagger's data, plotly.js) so the site stays usable over a slow,
    # high-latency VPN. Binary files (ABF, NPZ, ZIP, Zarr chunks) are left alone: their types are not listed.
    app.config.update(COMPRESS_ALGORITHM=["gzip"], COMPRESS_ALGORITHM_STREAMING=["gzip"], COMPRESS_LEVEL=4)
    try:
        from flask_compress import Compress
        Compress(app)
    except ImportError:                     # an install without flask-compress still works, uncompressed
        app.logger.warning("flask-compress is not installed: responses are sent uncompressed")
    lm = LoginManager(app)
    lm.login_view = "login"

    @lm.user_loader
    def _load(uid):
        u = auth.get_user_by_id(uid)
        return u if u and u.is_active else None

    @app.before_request
    def _require_login():
        p = request.path
        if p.startswith("/static/") or p in ("/login", "/healthz"):
            return None
        if current_user.is_authenticated:
            # Sessions from an older release, or older than SESSION_MAX_AGE, start over at the login page.
            if session.get("epoch") != c.VERSION or now() - float(session.get("login_at") or 0) > SESSION_MAX_AGE:
                logout_user()
                session.clear()
                flash("Please sign in again (the server was updated or your session expired).", "warn")
        if not current_user.is_authenticated:
            if p.startswith("/api/") or "/_dash-" in p:
                return jsonify({"error": "login required"}), 401
            return redirect(url_for("login"))
        # A page opened from a typed address, a bookmark or a restored browser tab (no link from this
        # site) never drops you into the middle of an analysis: it starts at the Experiments home.
        if (request.method == "GET" and p not in ("/", "/experiments", "/logout")
                and "text/html" in (request.headers.get("Accept") or "")
                and not p.startswith("/api/") and "/_dash-" not in p and not _came_from_this_site()):
            return redirect(url_for("experiments"))
        return None

    @app.after_request
    def _no_stale(resp):
        """Pages and data are never cached; static files are versioned (?v=<release>) instead."""
        p = request.path
        is_asset = p.startswith("/static/") or "/_dash-component-suites/" in p
        if p.startswith("/report-assets/") and resp.status_code == 200:   # file names carry their version
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif p.startswith("/api/cluster/") and "/previews/" in p and resp.status_code == 200:
            resp.headers["Cache-Control"] = "private, max-age=31536000, immutable"     # address carries a stamp
        elif is_asset and request.args.get("v") == c.VERSION:
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif is_asset:
            resp.headers["Cache-Control"] = "no-cache"
        else:
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            resp.headers["Pragma"] = "no-cache"
            resp.headers["Expires"] = "0"
        return resp

    @app.context_processor
    def _inject():
        return {
            "version": c.VERSION,
            "asset": lambda f: url_for("static", filename=f, v=c.VERSION),
            "default_admin_pw": (current_user.is_authenticated and current_user.is_admin
                                 and auth.default_admin_password_in_use()),
            "fmt_ts": fmt_ts, "fmt_bytes": fmt_bytes, "fmt_dur": fmt_dur,
        }

    _register_routes(app)
    from .tagger import init_tagger
    init_tagger(app)
    init_tagger(app, viewer=True)       # the read-only cluster view (/cluster-view/), opened from a cluster report
    return app


# ----------------------------------------------------------------- helpers
def _came_from_this_site():
    from urllib.parse import urlparse
    ref = request.headers.get("Referer") or ""
    return bool(ref) and urlparse(ref).netloc == request.host


def fmt_ts(t):
    if not t:
        return ""
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(t)))


def fmt_bytes(n):
    if not n:
        return ""
    n = float(n)
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


def fmt_dur(s):
    if s is None:
        return ""
    s = float(s)
    return f"{int(s // 60)}:{s % 60:06.3f}" if s >= 60 else f"{s:.3f} s"


def admin_required(f):
    @wraps(f)
    def w(*a, **kw):
        if not current_user.is_admin:
            abort(403)
        return f(*a, **kw)
    return w


def get_exp_or_404(exp_id):
    with db() as con:
        exp = one(con, "SELECT * FROM experiments WHERE id=?", (exp_id,))
    if exp is None or not auth.can_view_experiment(current_user, exp):
        abort(404)
    return exp


def get_set_or_404(set_id, edit=False):
    s = A.get_set(set_id)
    if s is None:
        abort(404)
    get_exp_or_404(s["experiment_id"])
    if edit and not auth.can_edit_set(current_user, s):
        abort(403)
    return s


def get_rec_or_404(rec_id):
    with db() as con:
        r = one(con, "SELECT * FROM recordings WHERE id=?", (rec_id,))
    if r is None:
        abort(404)
    get_exp_or_404(r["experiment_id"])
    return r


def recordings_of(exp_id):
    with db() as con:
        return rows(con, "SELECT * FROM recordings WHERE experiment_id=? ORDER BY file_name", (exp_id,))


def back(default="/experiments"):
    nxt = request.form.get("next") or ""
    if nxt.startswith("/") and not nxt.startswith("//"):
        return redirect(nxt)
    return redirect(request.referrer or default)


def _download_name(s):
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", s).strip() or "export"


def browse_roots():
    """Folders shown in the file browser: the import folders plus the NanoTag ABF store."""
    c = cfg()
    out = [{"path": str(r), "label": r.name or str(r), "writable": _is_writable_root(r)} for r in c.IMPORT_ROOTS]
    out.append({"path": str(c.ABF_DIR), "label": "NanoTag ABF store (per experiment)", "writable": False})
    return out


def _is_writable_root(r: Path):
    return r.resolve() == cfg().INCOMING_DIR.resolve()


def _within(p: Path, roots):
    try:
        p = p.resolve()
    except OSError:
        return False
    for r in roots:
        try:
            p.relative_to(Path(r).resolve())
            return True
        except ValueError:
            continue
    return False


def _within_roots(p: Path, include_store=True):
    roots = list(cfg().IMPORT_ROOTS) + ([cfg().ABF_DIR] if include_store else [])
    return _within(p, roots)


def _writable(p: Path):
    return _within(p, [cfg().INCOMING_DIR])


# ----------------------------------------------------------------- zip streaming
class _ZipSink(io.RawIOBase):
    def __init__(self):
        self.parts = []

    def writable(self):
        return True

    def write(self, b):
        self.parts.append(bytes(b))
        return len(b)

    def take(self):
        out = b"".join(self.parts)
        self.parts = []
        return out


def stream_zip(entries):
    """entries: iterable of (arcname, bytes | path). Yields a zip file progressively (no temp file)."""
    sink = _ZipSink()
    with zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for arcname, content in entries:
            if isinstance(content, (bytes, bytearray)):
                zf.writestr(arcname, content)
            else:
                zi = zipfile.ZipInfo.from_file(str(content), arcname)
                zi.compress_type = zipfile.ZIP_STORED
                with open(content, "rb") as src, zf.open(zi, "w", force_zip64=True) as dst:
                    while True:
                        b = src.read(8 << 20)
                        if not b:
                            break
                        dst.write(b)
                        data = sink.take()
                        if data:
                            yield data
            data = sink.take()
            if data:
                yield data
    yield sink.take()


# ----------------------------------------------------------------- exports shared
def set_export_frame(s, layout="legacy", audit=False, recording_id=None):
    evs = A.list_events(s["id"], recording_id)
    recs = recordings_of(s["experiment_id"])
    fnames = {r["id"]: r["file_name"] for r in recs}
    if layout == "nn":
        return legacy.nn_frame(evs, fnames)
    return legacy.legacy_frame(evs, fnames, s["formula"], audit=audit)


def history_frame(s):
    import pandas as pd
    recs = {r["id"]: r["file_name"] for r in recordings_of(s["experiment_id"])}
    out = []
    for h in A.history(s["id"]):
        out.append({"when": fmt_ts(h["at"]), "user": h["username"], "action": h["action"],
                    "db_event_id": h["event_id"], "event_id": h["event_no"],
                    "file_name": recs.get(h["recording_id"], ""),
                    "before": h["before_json"] or "", "after": h["after_json"] or ""})
    return pd.DataFrame(out, columns=["when", "user", "action", "db_event_id", "event_id", "file_name",
                                      "before", "after"])


# ================================================================= routes
def _register_routes(app):
    c = cfg()

    def _auto_experiment(file_name):
        name = naming.guess_experiment_name(file_name)
        exp_id, _ = naming.get_or_create_experiment(name, current_user.username)
        with db() as con:
            exp = one(con, "SELECT * FROM experiments WHERE id=?", (exp_id,))
        if not auth.can_view_experiment(current_user, exp):
            raise ValueError(f"Experiment '{name}' exists but is restricted; ask an admin for access.")
        return exp_id

    @app.get("/api/guess-experiment")
    def api_guess_experiment():
        out = []
        with db() as con:
            for n in request.args.getlist("name"):
                g = naming.guess_experiment_name(n)
                ex = one(con, "SELECT id FROM experiments WHERE name=?", (g,))
                out.append({"file": n, "experiment": g, "exists": bool(ex), "experiment_id": ex["id"] if ex else None})
        return jsonify(out)

    @app.post("/api/client-log")
    def api_client_log():
        """Browser errors from the Tagger page, written to the server log for diagnosis."""
        d = request.get_json(force=True, silent=True) or {}
        app.logger.warning("browser %s [%s] %s (dpr %s, %sx%s, %s): %s",
                           str(d.get("kind"))[:20], current_user.username, str(d.get("page"))[:200],
                           str(d.get("dpr"))[:8], str(d.get("w"))[:6], str(d.get("h"))[:6],
                           str(d.get("ua"))[:160], str(d.get("msg"))[:2000])
        return "", 204

    @app.get("/healthz")
    def healthz():
        with db() as con:
            con.execute("SELECT 1")
        return jsonify({"ok": True, "version": c.VERSION})

    # ------------------------------------------------------------- auth
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            u = auth.authenticate(request.form.get("username", "").strip(), request.form.get("password", ""))
            if u:
                session.clear()
                login_user(u, remember=False)
                session["epoch"] = c.VERSION
                session["login_at"] = now()
                return redirect(url_for("experiments"))   # always start at the home page
            flash("Invalid username or password.", "error")
        return render_template("login.html")

    @app.get("/logout")
    def logout():
        logout_user()
        session.clear()
        return redirect(url_for("login"))

    @app.route("/account", methods=["GET", "POST"])
    def account():
        if request.method == "POST":
            if not auth.authenticate(current_user.username, request.form.get("current", "")):
                flash("Current password is incorrect.", "error")
            elif request.form.get("new1") != request.form.get("new2"):
                flash("New passwords do not match.", "error")
            else:
                try:
                    auth.set_password(current_user.username, request.form.get("new1", ""))
                    flash("Password changed.", "ok")
                except ValueError as e:
                    flash(str(e), "error")
        return render_template("account.html")

    # ------------------------------------------------------------- experiments
    @app.get("/")
    def index():
        """The server's front door is always the login page."""
        if current_user.is_authenticated:
            logout_user()
        session.clear()
        return redirect(url_for("login"))

    @app.get("/experiments")
    def experiments():
        exps = auth.visible_experiments(current_user)
        with db() as con:
            stats = {r["experiment_id"]: r for r in rows(con, """SELECT experiment_id, COUNT(*) AS n,
                     SUM(COALESCE(size_bytes,0)) AS bytes, SUM(status='ready') AS ready
                     FROM recordings GROUP BY experiment_id""")}
            n_sets = {r["experiment_id"]: r["n"] for r in rows(con, """SELECT experiment_id, COUNT(*) AS n
                      FROM annotation_sets GROUP BY experiment_id""")}
            n_reports = {r["experiment_id"]: r["n"] for r in rows(con, """SELECT experiment_id, COUNT(*) AS n
                         FROM cluster_runs WHERE status='done' GROUP BY experiment_id""")}
        deletable = {e["id"] for e in exps if auth.can_delete_experiment(current_user, e)}
        return render_template("experiments.html", exps=exps, stats=stats, deletable=deletable,
                               n_sets=n_sets, n_reports=n_reports,
                               roots=[str(r) for r in c.IMPORT_ROOTS])

    @app.get("/reports")
    def reports_page():
        """Every finished clustering run (= one HTML report) of the experiments this user may see."""
        exps = {e["id"]: e for e in auth.visible_experiments(current_user)}
        with db() as con:
            runs = [r for r in rows(con, "SELECT * FROM cluster_runs WHERE status='done' ORDER BY created_at DESC, id DESC")
                    if r["experiment_id"] in exps]
        sus = QC.run_suspicious(runs)
        with db() as con:
            set_names = {x["id"]: x["name"] for x in rows(con, "SELECT id, name FROM annotation_sets")}
        for r in runs:
            r["experiment"] = exps[r["experiment_id"]]["name"]
            r["set_names"] = [set_names.get(int(x), f"set {x} (deleted)") for x in jload(r["set_ids_json"], [])]
            r["suspicious"], r["suspicious_red"] = sus.get(r["id"], (0, 0))
            sets = jload(r["set_ids_json"], []) or [None]
            r["qc_url"] = (url_for("qc_page", exp_id=r["experiment_id"], set=sets[0], run=r["id"], k=r["final_k"],
                                   show="flagged") if sets[0] else None)
        return render_template("reports.html", runs=runs)

    @app.post("/experiments/new")
    def experiment_new():
        name = request.form.get("name", "").strip()
        if not name:
            flash("Experiment name is required.", "error")
            return redirect(url_for("experiments"))
        try:
            with db() as con:
                cur = con.execute("""INSERT INTO experiments(name, description, sensor, analytes, solution,
                                     created_by, created_at) VALUES (?,?,?,?,?,?,?)""",
                                  (name, request.form.get("description", ""), request.form.get("sensor", ""),
                                   request.form.get("analytes", ""), request.form.get("solution", ""),
                                   current_user.username, now()))
                exp_id = cur.lastrowid
        except Exception:
            flash(f"An experiment named '{name}' already exists.", "error")
            return redirect(url_for("experiments"))
        A.create_set(exp_id, "Manual tags", current_user.username)
        flash(f"Experiment '{name}' created — now add ABF files.", "ok")
        return redirect(url_for("experiment", exp_id=exp_id) + "#recordings")

    def _describe_sets(sets):
        """Labels for a list of sets (one experiment's): QC corrections and clones (0.1.28), the algorithm and
        checkpoint of NN sets; ordered so each set's QC corrections and clones follow it ('depth', 'parent')."""
        from . import algorithms as AL
        from . import corrections as CO
        by_id = {s_["id"]: s_ for s_ in sets}
        for s_ in sets:                     # QC corrections and clones (0.1.28)
            src = jload(s_.get("source_json"), {}) or {}
            s_["qc_of_name"] = s_["corrected_name"] = s_["cloned_from_name"] = None
            if s_.get("qc_of_set_id") is not None:
                o = by_id.get(s_["qc_of_set_id"])
                s_["qc_of_name"] = o["name"] if o else (src.get("qc_of_name") or "a deleted set") + (" (deleted)" if not o else "")
            elif src.get("cloned_from_name"):
                s_["cloned_from_name"] = by_id[src["cloned_from"]]["name"] if src.get("cloned_from") in by_id else src["cloned_from_name"]
        for s_ in sets:
            if s_.get("qc_of_set_id") in by_id:
                by_id[s_["qc_of_set_id"]]["corrected_name"] = s_["name"]
        for s_ in sets:                     # which algorithm (and checkpoint) made an NN or Fix set
            src = jload(s_.get("source_json"), {}) or {}
            s_["algo"], s_["algo_title"] = AL.describe(src, s_["kind"])
        return CO.tree(sets)

    # ---------------------------------------------------------------- all annotation sets (0.1.29)
    @app.get("/sets")
    def sets_page():
        """Every set the user can see, by experiment, each set's QC corrections and clones under it, with the
        actions that start from a set. The QC counts (red flags, modified) come from /api/sets/qc-counts."""
        exps = auth.visible_experiments(current_user)
        groups = []
        for e in exps:
            sets = A.list_sets(e["id"])
            if not sets:
                continue
            with db() as con:
                agg = {r["set_id"]: r for r in rows(con, """SELECT set_id, SUM(review_required) AS review,
                           SUM(suppressed) AS suppressed, SUM(marked) AS marked, MAX(updated_at) AS last_at
                           FROM events WHERE deleted=0 AND set_id IN (SELECT id FROM annotation_sets WHERE experiment_id=?)
                           GROUP BY set_id""", (e["id"],))}
                last_by = {r["set_id"]: r["updated_by"] for r in rows(con, """SELECT e.set_id, e.updated_by FROM events e
                           JOIN (SELECT set_id, MAX(updated_at) AS m FROM events WHERE set_id IN
                                 (SELECT id FROM annotation_sets WHERE experiment_id=?) GROUP BY set_id) x
                           ON x.set_id=e.set_id AND x.m=e.updated_at""", (e["id"],))}
                ready = one(con, "SELECT id FROM recordings WHERE experiment_id=? AND status='ready' ORDER BY id LIMIT 1",
                            (e["id"],))
            sets = _describe_sets(sets)
            ids = {x["id"] for x in sets}
            corr = {x["qc_of_set_id"]: x["id"] for x in sets if x.get("qc_of_set_id") in ids}
            for x in sets:
                a = agg.get(x["id"]) or {}
                x["review"] = int(a.get("review") or 0)
                x["suppressed"] = int(a.get("suppressed") or 0)
                x["marked"] = int(a.get("marked") or 0)
                x["last_at"] = a.get("last_at") or x["created_at"]
                x["last_by"] = last_by.get(x["id"]) or x["created_by"]
                x["corrected_id"] = corr.get(x["id"])
                if x["corrected_id"]:
                    x["compare"] = url_for("compare_page", mode="sets", ref=x["id"], sets=x["corrected_id"])
                elif x.get("qc_of_set_id") in ids:
                    x["compare"] = url_for("compare_page", mode="sets", ref=x["qc_of_set_id"], sets=x["id"])
                else:
                    x["compare"] = url_for("compare_page", exp=e["id"], ref=x["id"])
            groups.append({"exp": e, "sets": sets, "ready_rec": ready["id"] if ready else None})
        return render_template("sets.html", groups=groups, want_exp=request.args.get("exp", type=int))

    @app.get("/api/sets/qc-counts")
    def api_sets_qc_counts():
        """{set id: {red, warn, modified}} for the sets asked for (the flags of Quality control)."""
        out = {}
        for sid in [int(x) for x in (request.args.get("ids") or "").split(",") if x.strip().isdigit()][:300]:
            s_ = A.get_set(sid)
            if s_ is None:
                continue
            with db() as con:
                e_ = one(con, "SELECT * FROM experiments WHERE id=?", (s_["experiment_id"],))
            if not auth.can_view_experiment(current_user, e_):
                continue
            evs = A.list_events(sid)
            fl = [QC.flags(e) for e in evs]
            mods = QC.qc_mods(evs, sid)
            out[sid] = {"red": sum(1 for f in fl if any(lv == "red" for lv, _ in f)),
                        "warn": sum(1 for f in fl if f and not any(lv in ("red", "review") for lv, _ in f)),
                        "modified": sum(1 for m in mods.values() if m.get("modified"))}
        return jsonify(out)

    @app.get("/experiments/<int:exp_id>")
    def experiment(exp_id):
        exp = get_exp_or_404(exp_id)
        recs = recordings_of(exp_id)
        for r in recs:
            r["channels"] = jload(r["channels_json"], [])
        sets = A.list_sets(exp_id)
        with db() as con:
            runs = rows(con, "SELECT * FROM cluster_runs WHERE experiment_id=? ORDER BY id DESC", (exp_id,))
            models = rows(con, "SELECT * FROM models ORDER BY algorithm, is_default DESC, name")
            access = [r["username"] for r in rows(con, "SELECT username FROM experiment_access WHERE experiment_id=?",
                                                  (exp_id,))]
        all_sets = []
        for e in auth.visible_experiments(current_user):
            for s in A.list_sets(e["id"]):
                all_sets.append({"id": s["id"], "label": f"{e['name']} / {s['name']} ({s['n_events']})",
                                 "exp_id": e["id"]})
        from .report_views import chosen_list
        for r in runs:
            r["chosen_ks"] = chosen_list(r) if r["status"] == "done" else []
        for r in runs:
            r["set_names"] = ", ".join(next((x["label"] for x in all_sets if x["id"] == sid), str(sid))
                                       for sid in jload(r["set_ids_json"], []))
        users = auth.list_users() if current_user.is_admin else []
        for s_ in sets:
            s_["can_delete"] = auth.can_delete_set(current_user, s_, exp)
        for r in runs:
            r["can_delete"] = auth.can_delete_run(current_user, r, exp)
        with db() as con:
            per = rows(con, """SELECT e.set_id, e.recording_id, COUNT(*) AS n FROM events e
                               JOIN annotation_sets s ON s.id=e.set_id
                               WHERE s.experiment_id=? AND e.deleted=0 GROUP BY e.set_id, e.recording_id""", (exp_id,))
        set_name = {s_["id"]: s_["name"] for s_ in sets}
        from . import algorithms as AL
        sets = _describe_sets(sets)
        for s_ in sets:
            s_["per_rec"] = {p["recording_id"]: p["n"] for p in per if p["set_id"] == s_["id"]}
        for r in recs:
            r["owned"] = deletion.owned_abf(r["abf_path"])
            r["set_counts"] = [(set_name[p["set_id"]], p["n"]) for p in per if p["recording_id"] == r["id"]]
        conditions = sorted({(r["condition"] or "other") for r in recs},
                            key=lambda x: ["DC", "AC", "AOM", "AC-AOM", "baseline", "other"].index(x)
                            if x in ["DC", "AC", "AOM", "AC-AOM", "baseline", "other"] else 99)
        return render_template("experiment.html", exp=exp, recs=recs, sets=sets, runs=runs, models=models,
                               algorithms=AL.ALGORITHMS, default_algorithm=AL.DEFAULT_ALGORITHM, fix_parts=AL.FIX_PARTS,
                               can_delete_exp=auth.can_delete_experiment(current_user, exp),
                               can_delete_recs=auth.can_delete_experiment(current_user, exp),
                               conditions=conditions,
                               all_sets=all_sets, access=access, users=users,
                               jobs_list=jobs.list_jobs(exp_id, 30), roots=[str(r) for r in c.IMPORT_ROOTS],
                               features=["duration", "OSC", "RefOSC", "entry_peak", "exit_peak",
                                         "entry_spike", "exit_spike"],
                               default_features=["duration", "OSC", "RefOSC", "entry_spike", "exit_spike"])

    @app.get("/api/experiments")
    def api_experiments():
        return jsonify([{k: e[k] for k in ("id", "name", "description", "sensor", "analytes", "solution",
                                           "restricted", "created_by", "created_at")}
                        for e in auth.visible_experiments(current_user)])

    @app.get("/api/experiments/<int:exp_id>")
    def api_experiment(exp_id):
        exp = get_exp_or_404(exp_id)
        recs = [{k: r[k] for k in ("id", "file_name", "status", "error", "fs", "duration", "size_bytes",
                                   "role_elec", "role_opt", "role_optref", "condition", "abf_path", "source_path")} | {"channels": jload(r["channels_json"], [])}
                for r in recordings_of(exp_id)]
        sets = [{k: s[k] for k in ("id", "name", "kind", "formula", "locked", "n_events", "created_by", "created_at")}
                for s in A.list_sets(exp_id)]
        with db() as con:
            runs = rows(con, "SELECT id, name, status, final_k, k_bic, n_events, created_by, created_at, job_id "
                             "FROM cluster_runs WHERE experiment_id=? ORDER BY id", (exp_id,))
            models = rows(con, "SELECT id, name, is_default, algorithm FROM models ORDER BY id")
        return jsonify({"experiment": exp, "recordings": recs, "sets": sets, "cluster_runs": runs, "models": models})

    @app.post("/experiments/<int:exp_id>/edit")
    def experiment_edit(exp_id):
        get_exp_or_404(exp_id)
        with db() as con:
            con.execute("UPDATE experiments SET name=?, description=?, sensor=?, analytes=?, solution=? WHERE id=?",
                        (request.form["name"].strip(), request.form.get("description", ""),
                         request.form.get("sensor", ""), request.form.get("analytes", ""),
                         request.form.get("solution", ""), exp_id))
        flash("Experiment updated.", "ok")
        return back()

    @app.post("/experiments/<int:exp_id>/access")
    @admin_required
    def experiment_access(exp_id):
        restricted = 1 if request.form.get("restricted") else 0
        names = [u.strip() for u in request.form.getlist("users") if u.strip()]
        with db() as con, tx(con):
            con.execute("UPDATE experiments SET restricted=? WHERE id=?", (restricted, exp_id))
            con.execute("DELETE FROM experiment_access WHERE experiment_id=?", (exp_id,))
            for n in names:
                con.execute("INSERT OR IGNORE INTO experiment_access(experiment_id, username) VALUES (?,?)",
                            (exp_id, n))
        flash("Access updated.", "ok")
        return back()

    def _deletable_experiments(ids):
        out, refused = [], []
        for i in ids:
            with db() as con:
                exp = one(con, "SELECT * FROM experiments WHERE id=?", (i,))
            if exp is None or not auth.can_view_experiment(current_user, exp):
                continue
            (out if auth.can_delete_experiment(current_user, exp) else refused).append(exp)
        return out, refused

    @app.get("/experiments/delete")
    def experiments_delete_confirm():
        ids = [int(x) for x in request.args.getlist("ids") if str(x).isdigit()]
        exps, refused = _deletable_experiments(ids)
        if not exps and not refused:
            flash("Tick one or more experiments to delete.", "warn")
            return redirect(url_for("experiments"))
        summaries = [deletion.experiment_summary(e["id"]) for e in exps]
        return render_template("delete_confirm.html", summaries=summaries, refused=refused,
                               total_bytes=sum(x["owned_bytes"] for x in summaries))

    @app.post("/experiments/delete")
    def experiments_delete():
        ids = [int(x) for x in request.form.getlist("ids") if str(x).isdigit()]
        exps, refused = _deletable_experiments(ids)
        if refused:
            abort(403)
        freed = 0
        for e in exps:
            freed += deletion.delete_experiment(e["id"], delete_abf=bool(request.form.get("delete_abf")))
        names = ", ".join(e["name"] for e in exps)
        flash(f"Deleted {len(exps)} experiment(s): {names}" + (f" — freed {fmt_bytes(freed)} of ABF copies." if freed
                                                                else "."), "ok")
        return redirect(url_for("experiments"))

    @app.post("/experiments/<int:exp_id>/delete")
    def experiment_delete(exp_id):
        exp = get_exp_or_404(exp_id)
        if not auth.can_delete_experiment(current_user, exp):
            abort(403)
        freed = deletion.delete_experiment(exp_id, delete_abf=bool(request.form.get("delete_abf")))
        flash(f"Experiment '{exp['name']}' deleted" + (f" — freed {fmt_bytes(freed)}." if freed else "."), "ok")
        return redirect(url_for("experiments"))

    # ------------------------------------------------------------- chunked uploads
    def _up_paths(uid):
        if not re.fullmatch(r"[0-9a-f]{32}", uid or ""):
            abort(400)
        return c.UPLOAD_DIR / f"{uid}.json", c.UPLOAD_DIR / f"{uid}.part"

    @app.post("/api/uploads/init")
    def upload_init():
        d = request.get_json(force=True)
        purpose = d.get("purpose")
        name = jobs.safe_name(d.get("filename", ""))
        size = int(d.get("size", 0))
        if purpose == "abf":
            if str(d.get("experiment_id")) != "auto":
                get_exp_or_404(int(d["experiment_id"]))
            if not name.lower().endswith(ABF_EXTS) and not (c.ALLOW_FAKE_ABF and name.endswith(".fakeabf.npz")):
                return jsonify({"error": "Only .abf files can be uploaded as recordings."}), 400
        elif purpose == "bundle":
            if not name.lower().endswith(".zip"):
                return jsonify({"error": "Bundles must be .zip files."}), 400
        elif purpose == "model":           # everyone may add checkpoints (0.1.25: to compare algorithms)
            if not name.lower().endswith((".pt", ".pth")):
                return jsonify({"error": "Models must be .pt files."}), 400
        elif purpose == "file":
            target = Path(d.get("dir") or "")
            if not target.is_dir() or not _writable(target):
                return jsonify({"error": "You can only upload into the incoming folder (or its sub-folders)."}), 403
            if (target / name).exists() and not d.get("replace"):
                return jsonify({"error": f"{name} already exists in that folder."}), 409
        else:
            return jsonify({"error": "bad purpose"}), 400
        free = shutil.disk_usage(c.UPLOAD_DIR).free
        if size * 1.1 > free:
            return jsonify({"error": f"Not enough disk space ({fmt_bytes(free)} free)."}), 507
        # resume: same user, file, size, purpose, experiment and not yet completed
        for mf in c.UPLOAD_DIR.glob("*.json"):
            try:
                m = json.loads(mf.read_text())
            except Exception:
                continue
            if (m.get("user") == current_user.username and m.get("filename") == name and m.get("size") == size
                    and m.get("purpose") == purpose and m.get("experiment_id") == d.get("experiment_id")
                    and m.get("dir") == d.get("dir")):
                return jsonify({"upload_id": m["id"], "chunk_size": m["chunk_size"], "received": m["received"]})
        uid = uuid.uuid4().hex
        meta = {"id": uid, "user": current_user.username, "filename": name, "size": size, "purpose": purpose,
                "experiment_id": d.get("experiment_id"), "chunk_size": CHUNK_SIZE, "received": [],
                "created": now(), "replace": bool(d.get("replace")), "dir": d.get("dir")}
        mp, pp = _up_paths(uid)
        with open(pp, "wb") as f:
            f.truncate(size)
        mp.write_text(json.dumps(meta))
        return jsonify({"upload_id": uid, "chunk_size": CHUNK_SIZE, "received": []})

    @app.put("/api/uploads/<uid>/chunk")
    def upload_chunk(uid):
        mp, pp = _up_paths(uid)
        if not mp.exists():
            abort(404)
        meta = json.loads(mp.read_text())
        if meta["user"] != current_user.username:
            abort(403)
        idx = int(request.args["index"])
        off = idx * meta["chunk_size"]
        expected = min(meta["chunk_size"], meta["size"] - off)
        if expected <= 0:
            abort(400)
        with open(pp, "r+b") as f:
            f.seek(off)
            got = 0
            while True:
                b = request.stream.read(1 << 20)
                if not b:
                    break
                f.write(b)
                got += len(b)
        if got != expected:
            return jsonify({"error": f"chunk {idx}: got {got} bytes, expected {expected}"}), 400
        if idx not in meta["received"]:
            meta["received"].append(idx)
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta))
        os.replace(tmp, mp)
        return jsonify({"ok": True, "received": len(meta["received"])})

    @app.post("/api/uploads/<uid>/complete")
    def upload_complete(uid):
        mp, pp = _up_paths(uid)
        if not mp.exists():
            abort(404)
        meta = json.loads(mp.read_text())
        if meta["user"] != current_user.username:
            abort(403)
        n_chunks = max(1, math.ceil(meta["size"] / meta["chunk_size"]))
        missing = sorted(set(range(n_chunks)) - set(meta["received"]))
        if missing and meta["size"] > 0:
            return jsonify({"error": "incomplete", "missing": missing[:20]}), 409
        purpose = meta["purpose"]
        try:
            if purpose == "abf":
                if str(meta["experiment_id"]) == "auto":
                    exp_id = _auto_experiment(meta["filename"])
                else:
                    exp_id = int(meta["experiment_id"])
                dest = jobs.abf_dest(exp_id, meta["filename"])
                if dest.exists() and not meta.get("replace"):
                    return jsonify({"error": f"{meta['filename']} already exists in this experiment."}), 409
                rec_id, _ = jobs.register_recording(exp_id, meta["filename"], dest, current_user.username,
                                                    replace=meta.get("replace", False))
                os.replace(pp, dest)
                jid = jobs.enqueue("ingest", {"recording_id": rec_id}, current_user.username, exp_id)
                result = {"recording_id": rec_id, "job_id": jid, "experiment_id": exp_id}
            elif purpose == "bundle":
                dest = c.UPLOAD_DIR / f"{uid}.zip"
                os.replace(pp, dest)
                jid = jobs.enqueue("import_bundle", {"zip_path": str(dest)}, current_user.username)
                result = {"job_id": jid}
            elif purpose == "file":
                target = Path(meta["dir"])
                if not _writable(target):
                    abort(403)
                dest = target / meta["filename"]
                if dest.exists() and not meta.get("replace"):
                    return jsonify({"error": f"{meta['filename']} already exists in that folder."}), 409
                shutil.move(str(pp), dest)
                try:
                    os.chmod(dest, 0o664)
                except OSError:
                    pass
                result = {"path": str(dest)}
            else:  # model
                try:
                    result = _register_model(pp, meta["filename"])
                except ValueError:
                    mp.unlink(missing_ok=True)      # a rejected checkpoint is not kept
                    pp.unlink(missing_ok=True)
                    raise
        except ValueError as e:
            return jsonify({"error": str(e)}), 409
        mp.unlink(missing_ok=True)
        pp.unlink(missing_ok=True)
        return jsonify({"ok": True, **result})

    def _register_model(path, filename):
        import hashlib
        from .algorithms import WRONG_CHECKPOINT, detect_checkpoint
        algo = detect_checkpoint(path)
        if algo is None:
            raise ValueError(WRONG_CHECKPOINT)
        h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        name = Path(filename).stem
        with db() as con:
            ex = one(con, "SELECT name FROM models WHERE sha256=?", (h,))
        if ex:
            raise ValueError(f"This checkpoint is already registered as '{ex['name']}'.")
        dest = c.MODELS_DIR / f"{name}_{h[:8]}.pt"
        shutil.move(str(path), dest)
        with db() as con:
            base, i = name, 2
            while one(con, "SELECT id FROM models WHERE name=?", (name,)):
                name = f"{base}_{i}"
                i += 1
            first = one(con, "SELECT COUNT(*) AS n FROM models WHERE algorithm=?", (algo,))["n"] == 0
            cur = con.execute("INSERT INTO models(name, path, sha256, is_default, uploaded_by, created_at, algorithm, "
                              "filename) VALUES (?,?,?,?,?,?,?,?)", (name, str(dest), h, 1 if first else 0,
                                                                     current_user.username, now(), algo, filename))
        return {"model_id": cur.lastrowid, "name": name, "algorithm": algo}

    # ------------------------------------------------------------- server-folder import
    @app.get("/api/browse")
    def browse():
        p = request.args.get("path") or ""
        if not p:
            return jsonify({"path": "", "dirs": [str(r) for r in c.IMPORT_ROOTS if r.exists()] + [str(c.ABF_DIR)],
                            "files": []})
        path = Path(p)
        if not path.exists() or not _within_roots(path):
            return jsonify({"error": "Path is outside the allowed import folders."}), 403
        dirs, files = [], []
        try:
            for e in sorted(path.iterdir(), key=lambda x: x.name.lower()):
                if e.name.startswith("."):
                    continue
                if e.is_dir():
                    dirs.append(str(e))
                elif e.suffix.lower() in ABF_EXTS or (c.ALLOW_FAKE_ABF and e.name.endswith(".fakeabf.npz")):
                    files.append({"path": str(e), "name": e.name, "size": e.stat().st_size})
        except PermissionError:
            return jsonify({"error": "Permission denied (the nanotag service user cannot read this folder)."}), 403
        parent = str(path.parent) if _within_roots(path.parent) else ""
        return jsonify({"path": str(path), "parent": parent, "dirs": dirs, "files": files})

    @app.post("/experiments/<int:exp_id>/import-folder")
    def import_folder(exp_id):
        get_exp_or_404(exp_id)
        files = request.form.getlist("files")
        bad = [f for f in files if not _within_roots(Path(f))]
        if not files or bad:
            flash("Select at least one ABF inside an allowed import folder.", "error")
            return back()
        jid = jobs.enqueue("import_files", {"experiment_id": exp_id, "files": files,
                                            "mode": request.form.get("mode", "copy"),
                                            "replace": bool(request.form.get("replace"))},
                           current_user.username, exp_id)
        flash(f"Import job #{jid} queued for {len(files)} file(s).", "ok")
        return back()

    # ------------------------------------------------------------- recordings
    @app.post("/recordings/<int:rec_id>/roles")
    def recording_roles(rec_id):
        r = get_rec_or_404(rec_id)
        vals = [int(request.form[k]) for k in ("role_elec", "role_opt", "role_optref")]
        n = len(jload(r["channels_json"], [])) or 6
        if any(v < 0 or v >= n for v in vals):
            flash("Channel index out of range.", "error")
            return back()
        with db() as con:
            con.execute("UPDATE recordings SET role_elec=?, role_opt=?, role_optref=? WHERE id=?", (*vals, rec_id))
        flash(f"Channel roles saved for {r['file_name']}.", "ok")
        return back()

    @app.post("/experiments/<int:exp_id>/roles-all")
    def recording_roles_all(exp_id):
        get_exp_or_404(exp_id)
        vals = [int(request.form[k]) for k in ("role_elec", "role_opt", "role_optref")]
        with db() as con:
            con.execute("UPDATE recordings SET role_elec=?, role_opt=?, role_optref=? WHERE experiment_id=?",
                        (*vals, exp_id))
        flash("Channel roles applied to all recordings.", "ok")
        return back()

    @app.post("/recordings/<int:rec_id>/reingest")
    def recording_reingest(rec_id):
        r = get_rec_or_404(rec_id)
        jid = jobs.enqueue("ingest", {"recording_id": rec_id}, current_user.username, r["experiment_id"])
        flash(f"Re-ingest job #{jid} queued.", "ok")
        return back()

    @app.post("/recordings/<int:rec_id>/delete")
    def recording_delete(rec_id):
        r = get_rec_or_404(rec_id)
        if not auth.can_delete_experiment(current_user, get_exp_or_404(r["experiment_id"])):
            abort(403)
        deletion.delete_recording(r, delete_abf=bool(request.form.get("delete_abf")))
        flash(f"Recording {r['file_name']} removed.", "ok")
        return back()

    @app.post("/experiments/<int:exp_id>/recordings/delete")
    def recordings_delete(exp_id):
        exp = get_exp_or_404(exp_id)
        if not auth.can_delete_experiment(current_user, exp):
            abort(403)
        ids = {int(x) for x in request.form.getlist("rec_ids") if str(x).isdigit()}
        n = 0
        for r in recordings_of(exp_id):
            if r["id"] in ids:
                deletion.delete_recording(r, delete_abf=bool(request.form.get("delete_abf")))
                n += 1
        flash(f"Removed {n} recording(s) and their events.", "ok" if n else "warn")
        return back()

    @app.get("/recordings/<int:rec_id>/abf")
    def recording_abf(rec_id):
        r = get_rec_or_404(rec_id)
        if not r["abf_path"] or not os.path.exists(r["abf_path"]):
            abort(404)
        return send_file(r["abf_path"], as_attachment=True, download_name=r["file_name"], conditional=True)

    # ------------------------------------------------------------- annotation sets
    @app.post("/experiments/<int:exp_id>/sets/new")
    def set_new(exp_id):
        get_exp_or_404(exp_id)
        name = request.form.get("name", "").strip()
        try:
            src = request.form.get("copy_from")
            if src:
                get_set_or_404(int(src))
                A.copy_set(int(src), name, current_user.username)
            else:
                A.create_set(exp_id, name, current_user.username)
            flash(f"Annotation set '{name}' created.", "ok")
        except ValueError as e:
            flash(str(e), "error")
        return back()

    @app.post("/sets/<int:set_id>/clone")
    def set_clone(set_id):
        """A copy that is a set of its own, with its own QC corrections later (corrections.clone_set)."""
        from . import corrections as CO
        s_ = get_set_or_404(set_id)
        name = (request.form.get("name") or "").strip() or f"{s_['name']} clone"
        try:
            new_id = CO.clone_set(set_id, A.unique_set_name(s_["experiment_id"], name), current_user.username)
            flash(f"Cloned '{s_['name']}' as '{A.get_set(new_id)['name']}'. It gets its own QC corrections.", "ok")
        except ValueError as e:
            flash(str(e), "error")
        return back()

    @app.post("/sets/<int:set_id>/lock")
    @admin_required
    def set_lock(set_id):
        get_set_or_404(set_id)
        A.set_locked(set_id, request.form.get("locked") == "1")
        return back()

    @app.post("/sets/<int:set_id>/rename")
    def set_rename(set_id):
        get_set_or_404(set_id, edit=True)
        try:
            A.rename_set(set_id, request.form["name"])
        except Exception:
            flash("A set with that name already exists.", "error")
        return back()

    def _delete_sets(sets_):
        used = []
        for s_ in sets_:
            u = deletion.runs_using_set(s_["id"])
            if u:
                used.append(f"{s_['name']} (used by clustering run(s) {', '.join(u)}; their outputs are kept)")
            deletion.delete_set(s_["id"])
        return used

    @app.post("/sets/<int:set_id>/delete")
    def set_delete(set_id):
        s_ = get_set_or_404(set_id)
        exp = get_exp_or_404(s_["experiment_id"])
        if not auth.can_delete_set(current_user, s_, exp):
            abort(403)
        used = _delete_sets([s_])
        flash(f"Annotation set '{s_['name']}' deleted." + (" Note: " + "; ".join(used) if used else ""), "ok")
        return back()

    @app.post("/experiments/<int:exp_id>/sets/delete")
    def sets_delete(exp_id):
        exp = get_exp_or_404(exp_id)
        ids = {int(x) for x in request.form.getlist("set_ids") if str(x).isdigit()}
        chosen = [x for x in A.list_sets(exp_id) if x["id"] in ids]
        if not chosen:
            flash("Tick one or more annotation sets to delete.", "warn")
            return back()
        if any(not auth.can_delete_set(current_user, x, exp) for x in chosen):
            flash("You can delete only sets you (or this experiment's creator) made, and not locked ones — "
                  "ask an admin.", "error")
            return back()
        used = _delete_sets(chosen)
        flash(f"Deleted {len(chosen)} annotation set(s): {', '.join(x['name'] for x in chosen)}."
              + (" Note: " + "; ".join(used) if used else ""), "ok")
        return back()

    def _import_tables(exp_id, tables, form):
        """tables: list of (filename, bytes). Returns (set_id or None, message, category)."""
        target = form.get("target_set") or ""
        user = current_user.username
        if target:
            s_ = get_set_or_404(int(target), edit=True)
            if s_["experiment_id"] != exp_id:
                abort(400)
            set_id = s_["id"]
        else:
            name = (form.get("new_name") or "").strip() or A.unique_set_name(
                exp_id, "Imported " + time.strftime("%Y-%m-%d %H:%M"))
            try:
                set_id = A.create_set(exp_id, name, user, kind="import", formula=form.get("formula") or "tagger",
                                      source={"files": [n for n, _ in tables]})
            except ValueError as e:
                return None, str(e), "error"
        recs = {legacy.norm_name(r["file_name"]): r for r in recordings_of(exp_id)}
        default_rec = form.get("default_recording")
        n_ok, unmatched, errors = 0, {}, []
        for fname, data in tables:
            try:
                df = legacy.read_table_bytes(data, fname)
            except Exception as e:
                errors.append(f"{fname}: {e}")
                continue
            frame = legacy.load_legacy_frame(df)
            items = legacy.frame_to_event_dicts(frame)
            keys = [legacy.norm_name(v) for v in frame["file_name"]]
            by_rec = {}
            for (stem, ev), key in zip(items, keys):
                r = recs.get(key)
                if r is None and default_rec:
                    r = next((x for x in recs.values() if str(x["id"]) == str(default_rec)), None)
                if r is None:
                    key = stem or "(blank file_name)"
                    unmatched[key] = unmatched.get(key, 0) + 1
                    continue
                by_rec.setdefault(r["id"], []).append(ev)
            for rid, lst in by_rec.items():
                A.insert_events(set_id, rid, lst, user, action="import")
                n_ok += len(lst)
        msg = f"Imported {n_ok} event(s) into set #{set_id}."
        if unmatched:
            msg += " Unmatched rows (no recording with that file_name in this experiment): " + \
                   "; ".join(f"{k}: {v}" for k, v in unmatched.items())
        if errors:
            msg += " Errors: " + "; ".join(errors)
        return set_id, msg, ("ok" if not unmatched and not errors else "warn")

    @app.post("/experiments/<int:exp_id>/import-events")
    def import_events(exp_id):
        get_exp_or_404(exp_id)
        files = [f for f in request.files.getlist("files") if f and f.filename]
        if not files:
            flash("Choose one or more CSV/XLSX files.", "error")
            return back()
        _, msg, cat = _import_tables(exp_id, [(f.filename, f.read()) for f in files], request.form)
        flash(msg, cat)
        return back()

    @app.get("/sets/<int:set_id>/export")
    def set_export(set_id):
        s = get_set_or_404(set_id)
        layout = request.args.get("layout", "legacy")
        fmt = request.args.get("fmt", "csv")
        audit = request.args.get("audit") == "1"
        base = _download_name(f"{s['name']}")
        if layout == "zip":
            recs = [r for r in recordings_of(s["experiment_id"])]

            def entries():
                for r in recs:
                    df = set_export_frame(s, "legacy", audit, r["id"])
                    if len(df):
                        yield f"{Path(r['file_name']).stem}_event.csv", legacy.frame_to_bytes(df, "csv")
                yield "edit_history.csv", legacy.frame_to_bytes(history_frame(s), "csv")
            return Response(stream_with_context(stream_zip(entries())), mimetype="application/zip",
                            headers={"Content-Disposition": f'attachment; filename="{base}_per_recording.zip"'})
        df = set_export_frame(s, layout, audit, int(request.args["rec"]) if request.args.get("rec") else None)
        suffix = "__predicted" if layout == "nn" else ""
        data = legacy.frame_to_bytes(df, "xlsx" if fmt == "xlsx" else "csv")
        return send_file(io.BytesIO(data), as_attachment=True, download_name=f"{base}{suffix}.{fmt}",
                         mimetype="text/csv" if fmt == "csv" else
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    @app.get("/sets/<int:set_id>/history.csv")
    def set_history(set_id):
        s = get_set_or_404(set_id)
        data = legacy.frame_to_bytes(history_frame(s), "csv")
        return send_file(io.BytesIO(data), as_attachment=True,
                         download_name=f"{_download_name(s['name'])}_history.csv", mimetype="text/csv")

    # ------------------------------------------------------------- NN + clustering
    @app.post("/experiments/<int:exp_id>/nn")
    def run_nn(exp_id):
        get_exp_or_404(exp_id)
        s = get_set_or_404(int(request.form["source_set_id"]))
        from . import algorithms as AL
        algo = request.form.get("algorithm") or AL.DEFAULT_ALGORITHM
        with db() as con:
            m = one(con, "SELECT * FROM models WHERE id=?", (int(request.form.get("model_id") or 0),))
        if algo not in AL.ALGORITHMS or m is None or m.get("algorithm") != algo:
            flash(f"Pick a checkpoint that belongs to {algo} (Models page).", "error")
            return back()
        jid = jobs.enqueue("nn", {"source_set_id": s["id"], "model_id": m["id"], "algorithm": algo,
                                  "out_name": request.form.get("out_name", "").strip() or None},
                           current_user.username, exp_id)
        flash(f"NN job #{jid} queued. Results appear as a new annotation set when it finishes.", "ok")
        return back()

    @app.post("/experiments/<int:exp_id>/fix")
    def run_fix(exp_id):
        """Guess traps without NN (mode=guess) or Fix traps (mode=fix, part=...) on a whole set -> a new set (0.1.33)."""
        from . import algorithms as AL
        get_exp_or_404(exp_id)
        mode = request.form.get("mode") or "fix"
        if mode == "windows":           # 0.1.40: no set needed
            jid = jobs.enqueue("fix", {"mode": "windows", "experiment_id": exp_id,
                                       "points": request.form.get("points") == "1",
                                       "out_name": request.form.get("out_name", "").strip() or None},
                               current_user.username, exp_id)
            flash(f"Guess windows job #{jid} queued. The windows appear as a new annotation set when it finishes "
                  f"(Jobs tab).", "ok")
            return back()
        sid = request.form.get("source_set_id", "")
        if not sid.isdigit():
            flash("Pick a set with events first. A set of windows only (no events yet) can be made with Guess windows.",
                  "error")
            return back()
        s = get_set_or_404(int(sid))
        if s["experiment_id"] != exp_id:
            abort(404)
        part = request.form.get("part") or "o2"
        if mode not in ("guess", "fix") or part not in AL.FIX_PARTS:
            flash("Unknown Fix option.", "error")
            return back()
        if not A.list_events(s["id"]):
            flash(f"Set '{s['name']}' has no events.", "error")
            return back()
        jid = jobs.enqueue("fix", {"source_set_id": s["id"], "mode": mode, "part": part,
                                   "out_name": request.form.get("out_name", "").strip() or None},
                           current_user.username, exp_id)
        what = "Guess traps without NN" if mode == "guess" else "Fix traps"
        flash(f"{what} job #{jid} queued on '{s['name']}' (set {s['id']}). The result appears as a new annotation "
              f"set when it finishes (Jobs tab).", "ok")
        return back()

    @app.post("/experiments/<int:exp_id>/cluster")
    def run_cluster(exp_id):
        get_exp_or_404(exp_id)
        set_ids = [int(x) for x in request.form.getlist("set_ids")]
        if not set_ids:
            flash("Select at least one annotation set to cluster.", "error")
            return back()
        for sid in set_ids:
            get_set_or_404(sid)

        def fnum(k, d):
            try:
                return float(request.form.get(k, d))
            except ValueError:
                return d
        params = {"alpha": fnum("alpha", 0.05), "max_k": int(fnum("max_k", 8)),
                  "duration_min": fnum("duration_min", 0.0), "duration_max": fnum("duration_max", 0.0),
                  "n_boot": int(fnum("n_boot", 25)), "min_cluster_pct": fnum("min_cluster_pct", 0.0),
                  "impute": bool(request.form.get("impute")),
                  "include_review": bool(request.form.get("include_review")),
                  "features": request.form.getlist("features") or None}
        name = request.form.get("name", "").strip() or f"Clustering {time.strftime('%Y-%m-%d %H:%M')}"
        conds = [x for x in request.form.getlist("conditions") if x]
        if conds and request.form.get("split"):
            plan = [(f"{name} · {cnd}", [cnd]) for cnd in conds]
        else:
            plan = [(name + (f" · {'+'.join(conds)}" if conds else ""), conds)]
        queued = []
        for run_name, cl in plan:
            p = dict(params, conditions=cl)
            with db() as con:
                cur = con.execute("""INSERT INTO cluster_runs(experiment_id, name, set_ids_json, params_json, status,
                                     created_by, created_at) VALUES (?,?,?,?, 'queued', ?, ?)""",
                                  (exp_id, run_name, jdump(set_ids), jdump(p), current_user.username, now()))
                run_id = cur.lastrowid
            jid = jobs.enqueue("cluster", {"run_id": run_id}, current_user.username, exp_id)
            with db() as con:
                con.execute("UPDATE cluster_runs SET job_id=? WHERE id=?", (jid, run_id))
            queued.append(f"'{run_name}' (job #{jid})")
        flash(f"Clustering queued: {', '.join(queued)}.", "ok")
        return back()

    # ---------------------------------------------------------------- compare outputs (compare.py)
    def _spec_or_404(spec):
        from . import compare as CMP
        try:
            sid, before = CMP.parse_spec(spec)
        except ValueError:
            abort(400)
        get_set_or_404(sid)
        return f"{sid}:before" if before else str(sid)

    def _cmp_specs():
        ref = _spec_or_404(request.args.get("ref") or abort(400))
        specs = [_spec_or_404(x) for x in (request.args.get("sets") or "").split(",") if x.strip()][:6]
        return ref, specs

    def _cmp_cell_only():
        """Reference event ids of a clustering-compare cell (?cell=a:b:ka:kb:ca:cb), or None."""
        from . import compare as CMP
        from . import cluster_view as CV
        cell = request.args.get("cell")
        if not cell:
            return None
        try:
            a, b, ka, kb, ca, cb = cell.split(":")
            ra, rb = CV.get_run(int(a)), CV.get_run(int(b))
            if ra is None or rb is None:
                abort(404)
            ev = CMP.cell_events(ra, rb, int(ka), int(kb), int(ca) if ca != "" else None, int(cb) if cb != "" else None)
        except ValueError:
            abort(400)
        return {x["a"] for x in ev if x["a"] is not None} | {x["b"] for x in ev if x["a"] is None and x["b"] is not None}

    @app.get("/compare")
    def compare_page():
        from . import compare as CMP
        exps = auth.visible_experiments(current_user)
        sets = []
        for e in exps:
            for x in A.list_sets(e["id"]):
                src = jload(x.get("source_json"), {}) or {}
                sets.append({"id": x["id"], "name": x["name"], "exp_id": e["id"], "exp": e["name"], "n": x["n_events"],
                             "kind": x["kind"], "algo": (("Fix" if src.get("algorithm") == "FIX" else src.get("algorithm") or "NN1")
                                                         if x["kind"] == "nn" else None)})
        qcs = CMP.qc_sets([x["id"] for x in sets])
        raw = {}
        for e in exps:
            for x in A.list_sets(e["id"]):
                raw[x["id"]] = x
        for x in sets:
            x["qc"] = x["id"] in qcs
            x["qc_of"] = raw[x["id"]].get("qc_of_set_id")
        corr = {x["qc_of"]: x["id"] for x in sets if x["qc_of"]}
        for x in sets:
            x["corrected_id"] = corr.get(x["id"])
        ids = [e["id"] for e in exps]
        with db() as con:
            runs = rows(con, f"SELECT id, name, experiment_id, final_k, set_ids_json, created_at FROM cluster_runs "
                             f"WHERE status='done' AND experiment_id IN ({','.join('?' * len(ids)) or 'NULL'}) "
                             f"ORDER BY id DESC", ids)
        en = {e["id"]: e["name"] for e in exps}
        boot = {"exps": [{"id": e["id"], "name": e["name"]} for e in exps], "sets": sets,
                "runs": [{"id": r["id"], "name": r["name"], "exp_id": r["experiment_id"], "exp": en.get(r["experiment_id"], ""),
                          "k": r["final_k"], "set_ids": jload(r["set_ids_json"], [])} for r in runs],
                "q": {k: request.args.get(k) for k in ("exp", "mode", "ref", "sets", "a", "b", "ka", "kb", "cell", "focus")},
                "urls": {"sets": url_for("api_compare_sets"), "csv": url_for("api_compare_csv"),
                         "event": url_for("api_compare_event"), "trace": url_for("api_compare_trace"),
                         "runs": url_for("api_compare_runs"), "cell": url_for("api_compare_cell"),
                         "page": url_for("compare_page"), "qc": "/experiments/{exp}/qc?set={set}",
                         "plotly": (f"/report-assets/plotly-{_plotly_asset()[0]}.min.js" if _plotly_asset()[0] else None)}}
        return render_template("compare.html", boot=json.dumps(boot).replace("</", "<\\/"))

    @app.get("/api/compare/sets")
    def api_compare_sets():
        from . import compare as CMP
        ref, specs = _cmp_specs()
        try:
            return jsonify(CMP.compare_sets(ref, specs, only=_cmp_cell_only()))
        except Exception as e:      # noqa: BLE001
            app.logger.exception("compare %s with %s failed", ref, specs)
            return jsonify({"error": str(e)}), 500

    @app.get("/api/compare/sets.csv")
    def api_compare_csv():
        from . import compare as CMP
        ref, specs = _cmp_specs()
        res = CMP.compare_sets(ref, specs, only=_cmp_cell_only(), with_times=True)
        head, body = CMP.csv_table(res)
        import pandas as pd
        df = pd.DataFrame(body, columns=head)
        name = re.sub(r"[^A-Za-z0-9._ -]+", "_", f"compare {res['ref']['name']}")[:80]
        return Response(df.to_csv(index=False), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})

    @app.get("/api/compare/event")
    def api_compare_event():
        from . import compare as CMP
        specs = [_spec_or_404(x) for x in (request.args.get("specs") or "").split(",") if x.strip()]
        ids = [(int(x) if x.strip().isdigit() else None) for x in (request.args.get("ids") or "").split(",")]
        if len(ids) != len(specs):
            abort(400)
        ev = CMP.event_view(list(zip(specs, ids)))
        have = [x for x in ev if x]
        tr = None
        if have:
            ts = [t for x in have for t in x["times"].values() if t is not None]
            if ts:
                a, b = min(ts), max(ts)
                w = max(b - a, 0.02)
                try:
                    t0, t1 = a - 0.3 * w, b + 0.3 * w
                    tr = QC.trace({"recording_id": have[0]["rec"], "window_start": t0, "window_end": t1}, t0, t1, points=1800)
                except Exception as ex:     # noqa: BLE001
                    app.logger.warning("compare trace failed: %s", ex)
        return jsonify({"events": ev, "trace": tr, "rec": have[0]["rec"] if have else None})

    @app.get("/api/compare/trace")
    def api_compare_trace():
        rec = get_rec_or_404(request.args.get("rec", type=int) or abort(400))
        t0, t1 = request.args.get("t0", type=float), request.args.get("t1", type=float)
        if t0 is None or t1 is None or not t1 > t0:
            abort(400)
        return jsonify({"trace": QC.trace({"recording_id": rec["id"], "window_start": t0, "window_end": t1}, t0, t1,
                                          points=1800)})

    @app.get("/api/compare/runs")
    def api_compare_runs():
        from . import compare as CMP
        from . import cluster_view as CV
        ra, rb = CV.get_run(request.args.get("a", type=int) or 0), CV.get_run(request.args.get("b", type=int) or 0)
        if ra is None or rb is None:
            abort(404)
        ka = request.args.get("ka", type=int) or int(ra["final_k"])
        kb = request.args.get("kb", type=int) or int(rb["final_k"])
        try:
            return jsonify(CMP.compare_runs(ra, rb, ka, kb))
        except Exception as e:      # noqa: BLE001
            app.logger.exception("compare runs %s / %s failed", ra["id"], rb["id"])
            return jsonify({"error": str(e)}), 500

    @app.get("/api/compare/runs/cell")
    def api_compare_cell():
        from . import compare as CMP
        from . import cluster_view as CV
        ra, rb = CV.get_run(request.args.get("a", type=int) or 0), CV.get_run(request.args.get("b", type=int) or 0)
        if ra is None or rb is None:
            abort(404)
        ca, cb = request.args.get("ca", ""), request.args.get("cb", "")
        ev = CMP.cell_events(ra, rb, request.args.get("ka", type=int), request.args.get("kb", type=int),
                             int(ca) if ca != "" else None, int(cb) if cb != "" else None)
        return jsonify({"events": ev[:2000], "n": len(ev)})

    # ---------------------------------------------------------------- quality control (qc.py)
    def _qc_event(event_id, edit=False):
        e = A.get_event(event_id)
        if e is None or e["deleted"]:
            abort(404)
        s = get_set_or_404(e["set_id"], edit=edit)
        return e, s

    def _qc_run(run_id, set_id):
        """The run behind a "Send to QC" link, if it clustered this set (or the set this one corrects)."""
        if not run_id:
            return None
        run = _run_or_404(int(run_id))
        ids = [int(x) for x in jload(run["set_ids_json"], [])]
        if run["status"] != "done":
            return None
        if int(set_id) in ids:
            return run
        s_ = A.get_set(int(set_id))
        return run if s_ and (s_.get("qc_of_set_id") or 0) in ids else None

    def _qc_act(event_id):
        """(event, set, moved, error response) for a QC action: it goes to QC_corrected_<name> (corrections.py).
        moved: the action went to the corrected set (made now); an error response when the page is out of
        date because the corrected set already exists (nothing is changed; the page reopens there)."""
        from . import corrections as CO
        e, s = _qc_event(event_id, edit=True)
        e2, s2, moved, conflict = CO.target(e, s, current_user.username)
        if conflict:
            return None, None, moved, (jsonify({"error": f"The QC corrections of {s['name']} are kept in "
                                                         f"{moved['name']}. Opening it…", "moved": moved}), 409)
        return e2, s2, moved, None

    def _qc_version(d, e_clicked, e2, moved):
        """The version to check: the page's version was of the event in the original set when the action
        has just been moved to the new corrected set."""
        if moved and moved.get("created"):
            if d.get("version") is not None and int(d["version"]) != int(e_clicked["version"]):
                raise A.ConflictError(f"This event was changed by {e_clicked['updated_by']} — reloaded the latest version.")
            return e2["version"]
        return d.get("version")

    @app.get("/experiments/<int:exp_id>/qc")
    def qc_page(exp_id):
        exp = get_exp_or_404(exp_id)
        sets = A.list_sets(exp_id)
        if not sets:
            flash("This experiment has no annotation sets to check yet.", "warn")
            return redirect(url_for("experiment", exp_id=exp_id))
        # default: the newest NN set with events, else the newest set with events
        ranked = sorted(sets, key=lambda x: (bool(x["n_events"]), x["kind"] == "nn", x["created_at"] or 0), reverse=True)
        sid = request.args.get("set", type=int) or ranked[0]["id"]
        s = next((x for x in sets if x["id"] == sid), None)
        if s is None:
            abort(404)
        from . import corrections as CO
        corr = None if CO.is_corrected(s) else CO.corrected_of(sid)
        view_orig = request.args.get("orig") == "1"
        if corr is not None and not view_orig:       # QC works on the set's QC_corrected_ set
            args = request.args.to_dict()
            args["set"] = corr["id"]
            return redirect(url_for("qc_page", exp_id=exp_id, **args))
        orig = CO.original_of(s)
        run_id = request.args.get("run", type=int)
        run = _qc_run(run_id, sid) if run_id else None
        with db() as con:
            runs = rows(con, "SELECT id, name, final_k, set_ids_json FROM cluster_runs WHERE experiment_id=? "
                             "AND status='done' ORDER BY id DESC", (exp_id,))
        runs = [r for r in runs if {sid, s.get("qc_of_set_id") or 0} & {int(x) for x in jload(r["set_ids_json"], [])}]
        boot = {"exp": {"id": exp_id, "name": exp["name"]}, "set": {"id": sid, "name": s["name"]},
                "sets": [{"id": x["id"], "name": x["name"], "n": x["n_events"]} for x in sets],
                "can_edit": auth.can_edit_set(current_user, s) and not (view_orig and corr is not None),
                "qc": {"corrected_of": {"id": orig["id"], "name": orig["name"]} if orig else
                       ({"id": None, "name": (jload(s.get("source_json"), {}) or {}).get("qc_of_name") or "a deleted set"}
                        if CO.is_corrected(s) else None),
                       "corrected": {"id": corr["id"], "name": corr["name"]} if corr is not None else None,
                       "will_be": None if CO.is_corrected(s) or corr is not None else CO.PREFIX + s["name"],
                       "view_orig": view_orig},
                "open": request.args.get("open", type=int),
                "run": {"id": run["id"], "name": run["name"]} if run else None,
                "k": request.args.get("k", type=int) if run else None,
                "cluster": request.args.get("cluster", type=int) if run else None,
                "show": request.args.get("show") or "all",
                "runs": [{"id": r["id"], "name": r["name"], "k": r["final_k"]} for r in runs],
                "rules": QC.QC_RULES,
                "urls": {"events": url_for("api_qc_events", set_id=sid), "thumbs": url_for("api_qc_thumbs", set_id=sid),
                         "event": url_for("api_qc_event", event_id=0)[:-1], "page": url_for("qc_page", exp_id=exp_id),
                         "details": url_for("api_qc_details", set_id=sid),
                         "fix": url_for("experiment", exp_id=exp_id, fix_set=sid) + "#fix"}}
        return render_template("qc.html", exp=exp, s=s, boot=json.dumps(boot).replace("</", "<\\/"))

    @app.get("/api/qc/sets/<int:set_id>/events")
    def api_qc_events(set_id):
        s = get_set_or_404(set_id)
        run = _qc_run(request.args.get("run", type=int), set_id)
        k = cv = None
        if run is not None:
            from . import cluster_view as CV
            k = request.args.get("k", type=int) or int(run["final_k"])
            cv = CV.info(run["id"], k)
            if cv is None or cv.get("error"):
                return jsonify({"error": (cv or {}).get("error", "run not available")}), 409
        try:
            evs = QC.event_list(set_id, run, k)
        except Exception as e:      # noqa: BLE001
            app.logger.exception("QC list for set %s failed", set_id)
            return jsonify({"error": str(e)}), 500
        return jsonify({"set": {"id": s["id"], "name": s["name"], "formula": s["formula"]}, "events": evs,
                        "can_edit": auth.can_edit_set(current_user, s),
                        "run": None if cv is None else {"id": run["id"], "name": run["name"], "k": k,
                                                        "colors": cv["colors"], "display": cv["display"],
                                                        "report": cv["report"]}})

    @app.get("/api/qc/sets/<int:set_id>/thumbs")
    def api_qc_thumbs(set_id):
        get_set_or_404(set_id)
        ids = [int(x) for x in (request.args.get("ids") or "").split(",") if x.strip().isdigit()][:80]
        pts = min(600, max(120, request.args.get("pts", 220, type=int)))
        evs = [e for e in (A.get_event(eid) for eid in ids) if e is not None and e["set_id"] == set_id and not e["deleted"]]
        mods = QC.qc_mods(evs)
        out = {}
        for e in evs:
            try:
                tr = QC.trace(e, points=pts, compact=True)
            except Exception as ex:     # noqa: BLE001
                app.logger.warning("QC thumb for event %s failed: %s", e["id"], ex)
                tr = None
            md = mods.get(e["id"]) or {}
            out[str(e["id"])] = {"trace": tr, "times": {f: QC._num(e.get(f)) for f in QC.MOVABLE},
                                 "orig": md.get("original") if md.get("modified") else None}
        return jsonify(out)

    @app.get("/api/qc/sets/<int:set_id>/details")
    def api_qc_details(set_id):
        """The editor's data (event + signal) for up to 25 events at once: the QC page fetches the events
        around the one open so that Previous / Next are instant."""
        s = get_set_or_404(set_id)
        ids = [int(x) for x in (request.args.get("ids") or "").split(",") if x.strip().isdigit()][:25]
        pts = min(4000, max(400, request.args.get("pts", 1800, type=int)))
        out = {}
        for eid in ids:
            e = A.get_event(eid)
            if e is None or e["set_id"] != set_id or e["deleted"]:
                continue
            try:
                tr = QC.trace(e, points=pts)
            except Exception as ex:     # noqa: BLE001
                app.logger.warning("QC trace for event %s failed: %s", eid, ex)
                tr = None
            out[str(eid)] = {"event": QC.event_detail(e, s["formula"]), "trace": tr,
                             "tagger": f"/tagger/?rec={e['recording_id']}&set={e['set_id']}&ev={e['id']}"}
        return jsonify(out)

    @app.get("/api/qc/events/<int:event_id>")
    def api_qc_event(event_id):
        e, s = _qc_event(event_id)
        t0, t1 = request.args.get("t0", type=float), request.args.get("t1", type=float)
        try:
            tr = QC.trace(e, t0, t1, points=min(4000, max(400, request.args.get("pts", 1800, type=int))))
        except Exception as ex:     # noqa: BLE001
            app.logger.warning("QC trace for event %s failed: %s", event_id, ex)
            tr = None
        if t0 is not None and t1 is not None:
            return jsonify({"trace": tr})
        return jsonify({"event": QC.event_detail(e, s["formula"]), "trace": tr,
                        "tagger": f"/tagger/?rec={e['recording_id']}&set={e['set_id']}&ev={e['id']}"})

    def _qc_body():
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            abort(400)
        return d

    @app.post("/api/qc/events/<int:event_id>/preview")
    def api_qc_preview(event_id):
        e, s = _qc_event(event_id)
        return jsonify(QC.preview(e, _qc_body().get("times") or {}, s["formula"]))

    @app.post("/api/qc/events/<int:event_id>/fix")
    def api_qc_fix(event_id):
        """Fix optical / electrical / all (fixer.py): where the points would go. Nothing is saved; the editor
        moves them as if dragged."""
        from . import fixer
        e, s = _qc_event(event_id)
        d = _qc_body()
        try:
            r = fixer.fix(e, str(d.get("part") or "all"), d.get("times") or {})
        except fixer.FixError as ex:
            return jsonify({"error": f"Fix could not guess the points: {ex}."}), 422
        return jsonify(r)

    @app.post("/api/qc/events/<int:event_id>/save")
    def api_qc_save(event_id):
        clicked = A.get_event(event_id)
        e, s, moved, err = _qc_act(event_id)
        if err:
            return err
        d = _qc_body()
        try:
            ev, changed = QC.save(e, d.get("times") or {}, _qc_version(d, clicked, e, moved), current_user.username,
                                  s["formula"])
        except A.ConflictError as ex:
            return jsonify({"error": str(ex), "event": QC.event_detail(A.get_event(e["id"]), s["formula"]),
                            "moved": moved}), 409
        return jsonify({"event": ev, "changed": changed, "moved": moved})

    @app.post("/api/qc/events/<int:event_id>/revert")
    def api_qc_revert(event_id):
        """Put the event back as it was when it was opened in the editor (a new edit in the history)."""
        clicked = A.get_event(event_id)
        e, s, moved, err = _qc_act(event_id)
        if err:
            return err
        eid = e["id"]
        d = _qc_body()
        allowed = set(QC.MOVABLE) | {v for f in QC.OPT_VAL.values() for v in f} | set(QC.ELEC_VAL.values())
        fields = {k: v for k, v in (d.get("fields") or {}).items() if k in allowed and e.get(k) != v}
        try:
            if fields:
                A.update_event(eid, fields, _qc_version(d, clicked, e, moved), current_user.username, action="qc")
        except A.ConflictError as ex:
            return jsonify({"error": str(ex), "event": QC.event_detail(A.get_event(eid), s["formula"]), "moved": moved}), 409
        st = d.get("state") or {}
        if "suppressed" in st:
            A.set_suppressed([eid], bool(st["suppressed"]), current_user.username, st.get("suppress_reason"))
        if "marked" in st:
            A.set_marked([eid], bool(st["marked"]), current_user.username, st.get("mark_note"))
        return jsonify({"event": QC.event_detail(A.get_event(eid), s["formula"]), "moved": moved})

    @app.post("/api/qc/events/<int:event_id>/state")
    def api_qc_state(event_id):
        e, s, moved, err = _qc_act(event_id)
        if err:
            return err
        eid = e["id"]
        d = _qc_body()
        if "suppressed" in d:
            A.set_suppressed([eid], bool(d["suppressed"]), current_user.username, (d.get("reason") or "")[:200])
        if "marked" in d:
            A.set_marked([eid], bool(d["marked"]), current_user.username, (d.get("note") or "")[:500])
        if d.get("reviewed"):
            A.set_reviewed(eid, current_user.username)
        return jsonify({"event": QC.event_detail(A.get_event(eid), s["formula"]), "moved": moved})

    @app.post("/api/qc/events/<int:event_id>/delete")
    def api_qc_delete(event_id):
        e, s, moved, err = _qc_act(event_id)
        if err:
            return err
        n = A.delete_events([e["id"]], current_user.username)
        return jsonify({"deleted": n, "moved": moved})

    def _run_or_404(run_id):
        with db() as con:
            run = one(con, "SELECT * FROM cluster_runs WHERE id=?", (run_id,))
        if run is None:
            abort(404)
        get_exp_or_404(run["experiment_id"])
        return run

    # ---------------------------------------------------------------- clustering report pages
    # The report file on disk is never changed. What NanoTag adds - friendly cluster names, custom
    # cluster colors, the extra Explore-other-K controls and the report at a chosen K - is added to the
    # page as it is served (report_names.js and the figures redrawn by report_figs).
    def _plotly_asset():
        """(version, path) of the plotly.js file of the installed plotly package, or (None, None)."""
        if not hasattr(_plotly_asset, "v"):
            _plotly_asset.v = (None, None)
            try:
                import plotly
                f = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
                with open(f, encoding="utf-8", errors="replace") as fh:
                    m = re.search(r"plotly\.js v(\d+\.\d+\.\d+)", fh.read(400))
                if m:
                    _plotly_asset.v = (m.group(1), f)
            except Exception:       # noqa: BLE001
                pass
        return _plotly_asset.v

    @app.get("/report-assets/plotly-<ver>.min.js")
    def report_plotly(ver):
        v, f = _plotly_asset()
        if v is None or ver != v:
            abort(404)
        return send_file(f, mimetype="application/javascript", max_age=31536000)

    def _share_plotly(doc):
        """A report carries its own 4.8 MB copy of plotly.js. When it is the same version as the one this
        server has, the page loads the server's copy instead: the browser keeps it, so over a slow link the
        report comes down in a fraction of the time. A report with any other version keeps its own copy."""
        m = re.search(r"<script>/\*\*\s*\n\* plotly\.js v(\d+\.\d+\.\d+)\n", doc)
        if not m:
            return doc
        v, _ = _plotly_asset()
        end = doc.find("</script>", m.end())
        if v != m.group(1) or end < 0:
            return doc
        src = url_for("report_plotly", ver=v)
        return doc[:m.start()] + f'<script src="{src}"></script>' + doc[end + len("</script>"):]

    def _report_view(run, k=None):
        from . import report_figs
        if k is None or int(k) == int(run["final_k"] or 0):
            return report_figs.default_view(run)
        from . import report_views as RV
        return {"k": int(k), "report": RV.chosen_dir(run, k) / "cluster_report.html", "chosen": True}

    def _report_boot(run, view):
        """What report_names.js needs on a report page (window.NANOTAG_REPORT)."""
        from . import report_views as RV
        names, colors = _cluster_names(run["id"]), RV.run_colors(run["id"])
        rid, k = run["id"], view["k"]
        from . import vendor
        try:
            pal = list(vendor.clustering().PALETTE)
        except Exception:           # noqa: BLE001
            pal = []
        boot = {"run_id": rid, "final_k": k, "recommended_k": run["final_k"], "chosen": bool(view["chosen"]),
                "k_bic": run["k_bic"], "names": names, "colors": colors, "palette": pal,
                "figs": _named_figures(run, names, colors, view), "chosen_ks": RV.chosen_list(run),
                "max_lines": RV.MAX_LINES, "max_line": RV.MAX_LINE,
                "urls": {"report": url_for("cluster_report", run_id=rid),
                         "report_k": url_for("cluster_report_k", run_id=rid, k=0)[:-1],
                         "names": url_for("api_cluster_name", run_id=rid),
                         "colors": url_for("api_cluster_colors", run_id=rid),
                         "explore": url_for("api_cluster_explore", run_id=rid),
                         "point": url_for("api_cluster_point", run_id=rid),
                         "previews": url_for("api_cluster_previews", run_id=rid),
                         "medians": url_for("api_cluster_medians", run_id=rid),
                         "zip": (url_for("cluster_k_zip", run_id=rid, k=k) if view["chosen"]
                                 else url_for("cluster_zip", run_id=rid)),
                         "labels": (url_for("cluster_k_labels_csv", run_id=rid, k=k) if view["chosen"]
                                    else url_for("cluster_labels_csv", run_id=rid)),
                         "export": (url_for("cluster_k_export", run_id=rid, k=k) if view["chosen"]
                                    else url_for("cluster_export", run_id=rid)),
                         "qc": url_for("qc_page", exp_id=run["experiment_id"])},
                "qc_set": (jload(run["set_ids_json"], []) or [None])[0]}
        try:
            boot["source"] = RV.run_source(run)
        except Exception:           # noqa: BLE001
            app.logger.exception("run %s: data source", rid)
            boot["source"] = None
        return boot

    def _serve_report(run, view):
        p = Path(view["report"])
        if not p.exists():
            abort(404)
        doc = _share_plotly(p.read_text(encoding="utf-8", errors="replace"))
        boot = json.dumps(_report_boot(run, view)).replace("</", "<\\/")
        extra = (f"<script>window.NANOTAG_REPORT = {boot};</script>\n"
                 f"<script src=\"{url_for('static', filename='report_names.js', v=c.VERSION)}\"></script>\n")
        i = doc.rfind("</body>")
        doc = doc[:i] + extra + doc[i:] if i >= 0 else doc + extra
        return Response(doc, mimetype="text/html")

    @app.get("/cluster/<int:run_id>/report")
    def cluster_report(run_id):
        run = _run_or_404(run_id)
        return _serve_report(run, _report_view(run))

    @app.get("/cluster/<int:run_id>/report/k/<int:k>")
    def cluster_report_k(run_id, k):
        """The run's full report at a K of its sweep chosen by the user (made on first use, then kept in
        <run>/chosen_K<k>/ together with its result files). The recommended K is the run's own report."""
        run = _run_or_404(run_id)
        if run["status"] != "done":
            abort(404)
        if k == int(run["final_k"] or 0):
            return redirect(url_for("cluster_report", run_id=run_id))
        from . import report_views as RV
        try:
            RV.build_chosen(run, k)
        except RV.SweepUnavailable as e:
            return Response(f"<!DOCTYPE html><meta charset='utf-8'><title>Report at K = {k}</title>"
                            f"<p style='font-family:sans-serif'>A report at K = {k} cannot be made for this run: "
                            f"{_html.escape(str(e))}.</p>", status=409, mimetype="text/html")
        return _serve_report(run, _report_view(run, k))

    def _export_doc(run, view, medians=True, source=True, hists=True):
        """The report at this view as one HTML file for people without an account (report_export);
        medians=False leaves out the Cluster median properties section, source=False the Data source
        section (annotation sets and files), hists=False the Feature histograms section."""
        from . import report_export
        if not Path(view["report"]).exists():
            abort(404)
        script = (Path(app.static_folder) / "report_names.js").read_text(encoding="utf-8")
        return report_export.cached(run, view, _report_boot(run, view), script, medians=medians, source=source,
                                    hists=hists)

    def _export_name(run, view):
        return f"{_download_name(run['name'])}_report_K{view['k']}{'-chosen' if view['chosen'] else ''}.html"

    def _send_export(run, view):
        doc = _export_doc(run, view, medians=request.args.get("medians") != "0", source=request.args.get("source") != "0",
                          hists=request.args.get("hists") != "0")
        return Response(doc, mimetype="text/html", headers={
            "Content-Disposition": f'attachment; filename="{_export_name(run, view)}"'})

    def _zip_export(run, view):
        """The exported report for a ZIP download, or None (the ZIP is still sent without it)."""
        try:
            return _export_doc(run, view) if Path(view["report"]).exists() else None
        except Exception:           # noqa: BLE001
            app.logger.exception("run %s: report export for the ZIP failed", run["id"])
            return None

    @app.get("/cluster/<int:run_id>/report/export.html")
    def cluster_export(run_id):
        run = _run_or_404(run_id)
        if run["status"] != "done":
            abort(404)
        return _send_export(run, _report_view(run))

    @app.get("/cluster/<int:run_id>/report/k/<int:k>/export.html")
    def cluster_k_export(run_id, k):
        run = _run_or_404(run_id)
        if k == int(run["final_k"] or 0):
            return redirect(url_for("cluster_export", run_id=run_id))
        _chosen_or_404(run, k)
        return _send_export(run, _report_view(run, k))

    def _chosen_or_404(run, k):
        from . import report_views as RV
        if run["status"] != "done" or k == int(run["final_k"] or 0) or not RV.chosen_ready(run, k):
            abort(404)
        return RV.chosen_dir(run, k)

    @app.get("/cluster/<int:run_id>/k/<int:k>/download.zip")
    def cluster_k_zip(run_id, k):
        run = _run_or_404(run_id)
        d = _chosen_or_404(run, k)

        def entries():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.name != "nanotag_chosen.json":
                    yield str(p.relative_to(d)), p.read_bytes()
            if doc is not None:
                yield _export_name(run, view), doc.encode("utf-8")
        view = _report_view(run, k)
        doc = _zip_export(run, view)
        return Response(stream_with_context(stream_zip(entries())), mimetype="application/zip",
                        headers={"Content-Disposition":
                                 f'attachment; filename="{_download_name(run["name"])}_clustering_K{k}-chosen.zip"'})

    @app.get("/cluster/<int:run_id>/k/<int:k>/labels.csv")
    def cluster_k_labels_csv(run_id, k):
        run = _run_or_404(run_id)
        _chosen_or_404(run, k)
        from . import report_views as RV
        df = RV.chosen_labels_frame(run, RV.load_sweep(run), k)
        return send_file(io.BytesIO(df.to_csv(index=False).encode()), as_attachment=True,
                         download_name=f"{_download_name(run['name'])}_labels_K{k}-chosen.csv", mimetype="text/csv")

    def _cluster_names(run_id):
        """{"<K>": {"<cluster index>": "friendly name"}} for one clustering run."""
        from . import report_views as RV
        return RV.run_names(run_id)

    def _named_figures(run, names, colors=None, view=None):
        """The report's figures redrawn with the friendly names and colors ({} if there are none). A problem
        here never stops the report from opening: the figures then simply keep C0, C1, ... and their colors."""
        if not names and not colors:
            return {}
        try:
            from . import report_figs
            job_log = None
            if run.get("job_id"):
                with db() as con:
                    j = one(con, "SELECT log FROM jobs WHERE id=?", (run["job_id"],))
                job_log = j["log"] if j else None
            return report_figs.figures(run, names, colors, view, job_log)
        except Exception:
            app.logger.exception("report figures with cluster names/colors failed for run %s", run.get("id"))
            return {"skipped": ["ksel", "pairs", "pies", "sankey"]}

    def _view_from_request(run, d):
        """Which report page made the request (its K), so the figures sent back fit that page."""
        try:
            vk = int(d.get("view_k") or 0)
        except (TypeError, ValueError):
            vk = 0
        from . import report_views as RV
        if vk and vk != int(run["final_k"] or 0) and RV.chosen_ready(run, vk):
            return _report_view(run, vk)
        return _report_view(run)

    def _k_cluster(d):
        try:
            k, cl = int(d.get("k")), int(d.get("cluster"))
        except (TypeError, ValueError):
            return None, None, (jsonify({"error": "k and cluster must be numbers"}), 400)
        if not (1 <= k <= 100 and 0 <= cl < k):
            return None, None, (jsonify({"error": "no such cluster"}), 400)
        return k, cl, None

    @app.post("/api/cluster/<int:run_id>/names")
    def api_cluster_name(run_id):
        """Set (or, with an empty name, clear) the friendly name of cluster C<cluster> at one K. A name may
        have several lines: a line break or a typed \\n starts a new line (report_views.clean_name)."""
        from . import report_views as RV
        run = _run_or_404(run_id)
        d = request.get_json(silent=True) or {}
        k, cl, err = _k_cluster(d)
        if err:
            return err
        name = RV.clean_name(d.get("name"))
        with db() as con, tx(con):
            if name.strip():
                con.execute("""INSERT INTO cluster_names(run_id, k, cluster, name, updated_by, updated_at)
                               VALUES (?,?,?,?,?,?)
                               ON CONFLICT(run_id, k, cluster) DO UPDATE SET name=excluded.name,
                               updated_by=excluded.updated_by, updated_at=excluded.updated_at""",
                            (run_id, k, cl, name, current_user.username, now()))
            else:
                con.execute("DELETE FROM cluster_names WHERE run_id=? AND k=? AND cluster=?", (run_id, k, cl))
        names, colors = _cluster_names(run_id), RV.run_colors(run_id)
        return jsonify({"ok": True, "names": names, "colors": colors,
                        "figs": _named_figures(run, names, colors, _view_from_request(run, d))})

    @app.post("/api/cluster/<int:run_id>/colors")
    def api_cluster_colors(run_id):
        """Set the color of cluster C<cluster> at one K ({"k", "cluster", "color": "#RRGGBB" or "" to go back
        to the default}), or with {"k", "reset": true} put every cluster of that K back to the defaults."""
        from . import report_views as RV
        run = _run_or_404(run_id)
        d = request.get_json(silent=True) or {}
        if d.get("reset"):
            try:
                k = int(d.get("k"))
            except (TypeError, ValueError):
                return jsonify({"error": "k must be a number"}), 400
            with db() as con, tx(con):
                con.execute("DELETE FROM cluster_colors WHERE run_id=? AND k=?", (run_id, k))
        else:
            k, cl, err = _k_cluster(d)
            if err:
                return err
            raw = str(d.get("color") or "").strip()
            color = RV.clean_color(raw)
            if raw and not color:
                return jsonify({"error": "a color is written #RRGGBB"}), 400
            with db() as con, tx(con):
                if color:
                    con.execute("""INSERT INTO cluster_colors(run_id, k, cluster, color, updated_by, updated_at)
                                   VALUES (?,?,?,?,?,?)
                                   ON CONFLICT(run_id, k, cluster) DO UPDATE SET color=excluded.color,
                                   updated_by=excluded.updated_by, updated_at=excluded.updated_at""",
                                (run_id, k, cl, color, current_user.username, now()))
                else:
                    con.execute("DELETE FROM cluster_colors WHERE run_id=? AND k=? AND cluster=?", (run_id, k, cl))
        names, colors = _cluster_names(run_id), RV.run_colors(run_id)
        return jsonify({"ok": True, "names": names, "colors": colors,
                        "figs": _named_figures(run, names, colors, _view_from_request(run, d))})

    @app.get("/api/cluster/<int:run_id>/point")
    def api_cluster_point(run_id):
        """One point of a report's 3D plot (point j of cluster c's trace at K): its event, the run's feature
        values, whether the event changed after the run, and the signal around it (report_views.point_info)."""
        from . import report_views as RV
        run = _run_or_404(run_id)
        if run["status"] != "done":
            abort(404)
        try:
            k, c, j = int(request.args["k"]), int(request.args["c"]), int(request.args["j"])
        except (KeyError, ValueError):
            return jsonify({"error": "k, c and j must be numbers"}), 400
        try:
            d = RV.point_info(run, k, c, j)
        except IndexError:
            return jsonify({"error": "no such point"}), 404
        except RV.SweepUnavailable as e:
            return jsonify({"error": str(e)}), 409
        if d.get("event") and d["status"] != "deleted":
            d["viewer"] = (f"/cluster-view/?run={run_id}&k={k}&ev={d['event']['id']}"
                           f"&vk={int(request.args.get('vk') or run['final_k'] or k)}")
        return jsonify(d)

    @app.get("/api/cluster/<int:run_id>/previews")
    def api_cluster_previews(run_id):
        """What the report page needs to show every event's preview without asking the server per point
        (report_views.preview_manifest); the previews themselves come from api_cluster_preview_part."""
        from . import report_views as RV
        run = _run_or_404(run_id)
        if run["status"] != "done":
            abort(404)
        try:
            vk = int(request.args.get("vk") or run["final_k"])
            return jsonify(RV.preview_manifest(run, vk))
        except (RV.SweepUnavailable, KeyError) as e:
            return jsonify({"error": str(e)}), 409

    @app.get("/api/cluster/<int:run_id>/previews/<stamp>/<int:part>")
    def api_cluster_preview_part(run_id, stamp, part):
        """One file of cached event previews (gzipped JSON). Its address carries the state of the run's
        events, so the browser keeps it (see _no_stale); an outdated address answers 404."""
        from . import report_views as RV
        run = _run_or_404(run_id)
        if run["status"] != "done" or not re.fullmatch(r"[0-9a-f]{12}", stamp):
            abort(404)
        data = RV.preview_part(run, part, stamp)
        if data is None:
            abort(404)
        return Response(data, mimetype="application/json", headers={"Content-Encoding": "gzip"})

    @app.get("/api/cluster/<int:run_id>/medians")
    def api_cluster_medians(run_id):
        """The report's "Cluster median properties" at one K: each cluster's median ranks and values and
        its most typical event with its signal (report_views.cluster_medians)."""
        from . import report_views as RV
        run = _run_or_404(run_id)
        if run["status"] != "done":
            abort(404)
        try:
            k = int(request.args.get("k") or run["final_k"])
        except ValueError:
            return jsonify({"error": "bad K"}), 400
        try:
            if k not in RV.sweep_ks(run):
                return jsonify({"error": f"no clusters at K = {k} for this run"}), 404
            return jsonify(RV.cluster_medians(run, k))
        except (RV.SweepUnavailable, KeyError) as e:
            return jsonify({"error": str(e)}), 409

    @app.get("/api/cluster/<int:run_id>/explore")
    def api_cluster_explore(run_id):
        """Every event's features and its cluster at every K: lets the report's Explore-other-K 3D plot
        use any X/Y/Z feature and show each point's source file/row (fetched when that tab is opened)."""
        from . import report_views as RV
        run = _run_or_404(run_id)
        try:
            return jsonify(RV.explore_payload(RV.load_sweep(run)))
        except RV.SweepUnavailable as e:
            return jsonify({"error": str(e)}), 409

    @app.get("/cluster/<int:run_id>/download.zip")
    def cluster_zip(run_id):
        run = _run_or_404(run_id)
        d = Path(run["out_dir"] or "")
        if not d.exists():
            abort(404)

        def entries():
            for p in sorted(d.rglob("*")):
                if p.is_file() and "nanotag_previews" not in p.relative_to(d).parts:
                    yield str(p.relative_to(d)), p.read_bytes()
            if doc is not None:
                yield _export_name(run, view), doc.encode("utf-8")
        view = _report_view(run)
        doc = _zip_export(run, view) if run["status"] == "done" else None
        return Response(stream_with_context(stream_zip(entries())), mimetype="application/zip",
                        headers={"Content-Disposition":
                                 f'attachment; filename="{_download_name(run["name"])}_clustering.zip"'})

    @app.get("/cluster/<int:run_id>/labels.csv")
    def cluster_labels_csv(run_id):
        run = _run_or_404(run_id)
        import pandas as pd
        with db() as con:
            lab = rows(con, """SELECT l.cluster, e.id AS db_event_id, e.event_no AS event_id, r.file_name,
                               s.name AS annotation_set FROM cluster_labels l
                               JOIN events e ON e.id=l.event_id JOIN recordings r ON r.id=e.recording_id
                               JOIN annotation_sets s ON s.id=e.set_id WHERE l.run_id=?
                               ORDER BY s.name, r.file_name, e.event_no""", (run_id,))
        df = pd.DataFrame(lab, columns=["annotation_set", "file_name", "event_id", "db_event_id", "cluster"])
        df["cluster"] = "C" + df["cluster"].astype(str)
        return send_file(io.BytesIO(df.to_csv(index=False).encode()), as_attachment=True,
                         download_name=f"{_download_name(run['name'])}_labels.csv", mimetype="text/csv")

    @app.post("/cluster/<int:run_id>/delete")
    def cluster_delete(run_id):
        run = _run_or_404(run_id)
        if not auth.can_delete_run(current_user, run, get_exp_or_404(run["experiment_id"])):
            abort(403)
        deletion.delete_run(run)
        flash(f"Clustering run '{run['name']}' deleted.", "ok")
        return back()

    @app.post("/experiments/<int:exp_id>/cluster/delete")
    def clusters_delete(exp_id):
        exp = get_exp_or_404(exp_id)
        ids = {int(x) for x in request.form.getlist("run_ids") if str(x).isdigit()}
        with db() as con:
            runs = [r for r in rows(con, "SELECT * FROM cluster_runs WHERE experiment_id=?", (exp_id,)) if r["id"] in ids]
        if not runs:
            flash("Tick one or more clustering runs to delete.", "warn")
            return back()
        if any(not auth.can_delete_run(current_user, r, exp) for r in runs):
            flash("You can delete only your own runs (or runs in an experiment you created) — ask an admin.", "error")
            return back()
        for r in runs:
            deletion.delete_run(r)
        flash(f"Deleted {len(runs)} clustering run(s).", "ok")
        return back()

    # ------------------------------------------------------------- experiment bundle
    @app.get("/experiments/<int:exp_id>/bundle.zip")
    def experiment_bundle(exp_id):
        exp = get_exp_or_404(exp_id)
        include_abf = request.args.get("abf") == "1"
        recs = recordings_of(exp_id)
        sets = A.list_sets(exp_id)
        fnames = {r["id"]: r["file_name"] for r in recs}

        def entries():
            manifest = {
                "format": "nanotag-bundle", "version": 1, "exported_at": now(), "exported_by": current_user.username,
                "experiment": {k: exp[k] for k in ("name", "description", "sensor", "analytes", "solution")},
                "recordings": [{k: r[k] for k in ("file_name", "sha256", "size_bytes", "fs", "duration",
                                                  "role_elec", "role_opt", "role_optref")} for r in recs],
                "sets": [],
            }
            for s in sets:
                ev_file = f"sets/{s['id']}_events.jsonl"
                lines = []
                for e in A.list_events(s["id"]):
                    d = {k: e[k] for k in EVENT_FIELDS}
                    d["derived"] = jload(e["derived_json"])
                    d["file_name"] = fnames.get(e["recording_id"])
                    lines.append(json.dumps(d))
                yield ev_file, ("\n".join(lines) + "\n").encode()
                df = legacy.legacy_frame(A.list_events(s["id"]), fnames, s["formula"], audit=True)
                yield f"sets/{_download_name(s['name'])}.csv", legacy.frame_to_bytes(df, "csv")
                yield f"sets/{_download_name(s['name'])}_history.csv", legacy.frame_to_bytes(history_frame(s), "csv")
                manifest["sets"].append({"name": s["name"], "kind": s["kind"], "formula": s["formula"],
                                         "created_by": s["created_by"], "source": jload(s["source_json"], {}),
                                         "events_file": ev_file})
            if include_abf:
                for r in recs:
                    if r["abf_path"] and os.path.exists(r["abf_path"]):
                        yield f"abf/{r['file_name']}", Path(r["abf_path"])
            yield "manifest.json", json.dumps(manifest, indent=2).encode()
        return Response(stream_with_context(stream_zip(entries())), mimetype="application/zip",
                        headers={"Content-Disposition":
                                 f'attachment; filename="{_download_name(exp["name"])}_bundle.zip"'})

    # ------------------------------------------------------------- jobs
    @app.get("/jobs")
    def jobs_page():
        return render_template("jobs.html", jobs_list=jobs.list_jobs(None, 200))

    @app.get("/jobs/<int:job_id>")
    def job_page(job_id):
        j = jobs.get_job(job_id)
        if j is None:
            abort(404)
        if j["experiment_id"]:
            get_exp_or_404(j["experiment_id"])
        return render_template("job.html", j=j, params=jload(j["params_json"], {}),
                               result=jload(j["result_json"], {}))

    @app.get("/api/jobs")
    def api_jobs():
        exp_id = request.args.get("experiment_id")
        lst = jobs.list_jobs(int(exp_id) if exp_id else None, 30)
        with db() as con:
            recs = rows(con, "SELECT id, status, error FROM recordings WHERE experiment_id=?",
                        (int(exp_id),)) if exp_id else []
        return jsonify({"jobs": lst, "recordings": recs})

    @app.get("/api/jobs/<int:job_id>")
    def api_job(job_id):
        j = jobs.get_job(job_id)
        if j is None:
            abort(404)
        return jsonify({k: j[k] for k in ("id", "status", "progress", "message", "log", "result_json")})

    @app.post("/jobs/clear")
    def jobs_clear():
        exp_id = request.form.get("experiment_id")
        if exp_id:
            exp = get_exp_or_404(int(exp_id))
            mine_only = not auth.can_delete_experiment(current_user, exp)
            n = deletion.clear_finished_jobs(int(exp_id), None if not mine_only else current_user.username)
        else:
            n = deletion.clear_finished_jobs(None, None if current_user.is_admin else current_user.username)
        flash(f"Cleared {n} finished job(s) from the list.", "ok")
        return back()

    @app.post("/jobs/<int:job_id>/cancel")
    def job_cancel(job_id):
        """Cancel a queued job or stop a running one (its creator or an admin)."""
        j = jobs.get_job(job_id)
        if j is None:
            abort(404)
        if not (current_user.is_admin or j["created_by"] == current_user.username):
            flash(f"Only {j['created_by']} or an administrator can stop job #{job_id}.", "error")
            return back()
        st = jobs.cancel_job(job_id, current_user.username)
        if st == "cancelled":
            flash(f"Job #{job_id} ({j['kind']}) cancelled before it started.", "ok")
        elif st == "cancelling":
            flash(f"Stopping job #{job_id} ({j['kind']}) — it will show as cancelled in a few seconds; "
                  f"partial results are removed.", "ok")
        else:
            flash(f"Job #{job_id} is already {j['status']}.", "warn")
        if request.headers.get("Accept", "").startswith("application/json"):
            return jsonify({"status": st})
        return back()

    # ------------------------------------------------------------- models
    @app.get("/models")
    def models_page():
        from . import algorithms as AL
        with db() as con:
            ms = rows(con, "SELECT * FROM models ORDER BY algorithm, name")
        for m in ms:
            m["can_delete"] = current_user.is_admin or (
                (m["uploaded_by"] or "").lower() == current_user.username.lower() and not m["is_default"])
        return render_template("models.html", models=ms, algorithms=AL.ALGORITHMS)

    @app.post("/models/<int:model_id>/default")
    @admin_required
    def model_default(model_id):
        with db() as con, tx(con):
            m = one(con, "SELECT * FROM models WHERE id=?", (model_id,))
            if m and m.get("algorithm") and m["algorithm"] != "unknown":   # one default per algorithm
                con.execute("UPDATE models SET is_default=(id=?) WHERE algorithm=?", (model_id, m["algorithm"]))
        return back()

    @app.post("/models/<int:model_id>/delete")
    def model_delete(model_id):
        with db() as con:
            m = one(con, "SELECT * FROM models WHERE id=?", (model_id,))
        if not m:
            abort(404)
        if not (current_user.is_admin or ((m["uploaded_by"] or "").lower() == current_user.username.lower()
                                          and not m["is_default"])):
            abort(403)              # users delete the checkpoints they added; the defaults only an admin
        with db() as con:
            con.execute("DELETE FROM models WHERE id=?", (model_id,))
        if m and m["path"].startswith(str(c.MODELS_DIR)):
            Path(m["path"]).unlink(missing_ok=True)
        return back()

    @app.get("/models/<int:model_id>/download")
    def model_download(model_id):
        with db() as con:
            m = one(con, "SELECT * FROM models WHERE id=?", (model_id,))
        if not m:
            abort(404)
        return send_file(m["path"], as_attachment=True, download_name=m.get("filename") or f"{m['name']}.pt")

    # ------------------------------------------------------------- admin
    @app.get("/admin")
    @admin_required
    def admin():
        du = shutil.disk_usage(c.DATA)
        return render_template("admin.html", users=auth.list_users(),
                               disk={"total": du.total, "used": du.used, "free": du.free},
                               roots=[str(r) for r in c.IMPORT_ROOTS], cfg=c)

    # ------------------------------------------------------------- whole-server export (move to another machine)
    @app.get("/admin/export-site")
    @admin_required
    def admin_export_site():
        """Download users, experiments, annotations + history, models, clustering outputs and settings as one
        .tar (optionally with display data and ABFs). Import on the new server: deploy/migrate-from.sh FILE."""
        from . import sitemove
        zarr_ = request.args.get("zarr") == "1"
        abf = request.args.get("abf") == "1"
        name = f"nanotag-site-{_download_name(socket.gethostname())}-{time.strftime('%Y%m%d-%H%M')}.tar"
        app.logger.info("site export by %s (zarr=%s abf=%s)", current_user.username, zarr_, abf)
        return Response(stream_with_context(sitemove.export_site(zarr_, abf, current_user.username)),
                        mimetype="application/x-tar",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.get("/api/admin/site-summary")
    @admin_required
    def api_site_summary():
        from . import sitemove
        return jsonify(sitemove.site_summary())

    @app.post("/admin/users/add")
    @admin_required
    def admin_user_add():
        try:
            auth.add_user(request.form["username"], request.form["password"], request.form.get("role", "user"),
                          request.form.get("full_name", ""))
            flash(f"User {request.form['username']} added.", "ok")
        except ValueError as e:
            flash(str(e), "error")
        return back()

    @app.post("/admin/users/<username>/password")
    @admin_required
    def admin_user_pw(username):
        try:
            auth.set_password(username, request.form["password"])
            flash(f"Password reset for {username}.", "ok")
        except ValueError as e:
            flash(str(e), "error")
        return back()

    @app.post("/admin/users/<username>/role")
    @admin_required
    def admin_user_role(username):
        try:
            auth.set_role(username, request.form["role"])
            flash(f"{username} is now {request.form['role']}.", "ok")
        except ValueError as e:
            flash(str(e), "error")
        return back()

    # ------------------------------------------------------------- general file browser
    @app.get("/files")
    def files_page():
        return render_template("files.html", roots=browse_roots(), exps=auth.visible_experiments(current_user),
                               incoming=str(c.INCOMING_DIR),
                               start=request.args.get("path") or str(c.INCOMING_DIR))

    @app.get("/api/files")
    def api_files():
        path = Path(request.args.get("path") or c.INCOMING_DIR)
        if not path.exists() or not path.is_dir() or not _within_roots(path):
            return jsonify({"error": "That folder is outside the folders NanoTag may read."}), 403
        with db() as con:
            used = {}
            for r in rows(con, """SELECT r.stem, r.abf_path, e.id AS exp_id, e.name AS exp_name
                                  FROM recordings r JOIN experiments e ON e.id=r.experiment_id"""):
                used.setdefault(r["stem"], []).append({"exp_id": r["exp_id"], "exp_name": r["exp_name"]})
        dirs, files = [], []
        try:
            for e in sorted(path.iterdir(), key=lambda x: x.name.lower()):
                if e.name.startswith("."):
                    continue
                try:
                    st = e.stat()
                except OSError:
                    continue
                if e.is_dir():
                    dirs.append({"path": str(e), "name": e.name, "mtime": st.st_mtime})
                    continue
                ext = e.suffix.lower()
                kind = ("abf" if ext == ".abf" or (c.ALLOW_FAKE_ABF and e.name.endswith(".fakeabf.npz"))
                        else "table" if ext in (".csv", ".xlsx", ".xls", ".xlsm")
                        else "zip" if ext == ".zip" else "model" if ext == ".pt" else "other")
                item = {"path": str(e), "name": e.name, "size": st.st_size, "mtime": st.st_mtime, "kind": kind}
                if kind == "abf":
                    item["used_in"] = used.get(legacy.file_stem(e.name), [])
                files.append(item)
        except PermissionError:
            return jsonify({"error": "Permission denied (the nanotag service user cannot read this folder)."}), 403
        crumbs = []
        root = next((r for r in browse_roots() if _within(path, [r["path"]])), None)
        if root:
            q = path.resolve()
            rp = Path(root["path"]).resolve()
            parts = [q] + [x for x in q.parents if _within(x, [rp])]
            crumbs = [{"path": str(x), "name": (x.name if x != rp else root["label"])} for x in reversed(parts)]
        return jsonify({"path": str(path), "writable": _writable(path), "dirs": dirs, "files": files,
                        "crumbs": crumbs, "root": root})

    @app.get("/files/download")
    def files_download():
        path = Path(request.args.get("path") or "")
        if not path.is_file() or not _within_roots(path):
            abort(404)
        return send_file(path, as_attachment=True, download_name=path.name, conditional=True)

    @app.post("/api/files/mkdir")
    def files_mkdir():
        d = request.get_json(force=True)
        parent = Path(d.get("path") or "")
        name = jobs.safe_name(d.get("name") or "")
        if not parent.is_dir() or not _writable(parent) or not name:
            return jsonify({"error": "Folders can only be created inside the incoming folder."}), 403
        (parent / name).mkdir(exist_ok=True)
        try:
            os.chmod(parent / name, 0o2775)
        except OSError:
            pass
        return jsonify({"ok": True, "path": str(parent / name)})

    @app.post("/files/delete")
    def files_delete():
        paths = [Path(x) for x in request.form.getlist("paths")]
        bad = [x for x in paths if not x.is_file() or not _writable(x)]
        if bad or not paths:
            flash("Only files inside the incoming folder can be deleted here.", "error")
            return back()
        if not current_user.is_admin:
            abort(403)
        for x in paths:
            x.unlink(missing_ok=True)
        flash(f"Deleted {len(paths)} file(s).", "ok")
        return back()

    def _target_experiment():
        """Existing experiment from the form, a new one if a name was typed, or 'auto' (from file names)."""
        if (request.form.get("experiment_id") or "") == "auto" and not (request.form.get("new_experiment") or "").strip():
            return "auto"
        new_name = (request.form.get("new_experiment") or "").strip()
        if new_name:
            with db() as con:
                ex = one(con, "SELECT * FROM experiments WHERE name=?", (new_name,))
                if ex:
                    get_exp_or_404(ex["id"])
                    return ex["id"]
                cur = con.execute("INSERT INTO experiments(name, created_by, created_at) VALUES (?,?,?)",
                                  (new_name, current_user.username, now()))
                exp_id = cur.lastrowid
            A.create_set(exp_id, "Manual tags", current_user.username)
            return exp_id
        exp_id = int(request.form.get("experiment_id") or 0)
        get_exp_or_404(exp_id)
        return exp_id

    @app.post("/files/import-abf")
    def files_import_abf():
        files = request.form.getlist("paths")
        if not files or any(not _within_roots(Path(f)) or not Path(f).is_file() for f in files):
            flash("Select one or more ABF files first.", "error")
            return back()
        exp_id = _target_experiment()
        groups = {}
        if exp_id == "auto":
            try:
                for f in files:
                    groups.setdefault(_auto_experiment(Path(f).name), []).append(f)
            except ValueError as e:
                flash(str(e), "error")
                return back()
        else:
            groups[exp_id] = files
        for eid, lst in groups.items():
            jobs.enqueue("import_files", {"experiment_id": eid, "files": lst, "mode": request.form.get("mode", "copy"),
                                          "replace": bool(request.form.get("replace"))}, current_user.username, eid)
        if len(groups) == 1:
            eid = next(iter(groups))
            flash(f"Importing {len(files)} ABF file(s). They appear below as they are processed.", "ok")
            return redirect(url_for("experiment", exp_id=eid) + "#recordings")
        flash(f"Importing {len(files)} ABF file(s) into {len(groups)} experiments (named from the file names).", "ok")
        return redirect(url_for("experiments"))

    @app.post("/files/import-events")
    def files_import_events():
        files = [Path(f) for f in request.form.getlist("paths")]
        if not files or any(not _within_roots(f) or not f.is_file() for f in files):
            flash("Select one or more CSV/XLSX files first.", "error")
            return back()
        exp_id = _target_experiment()
        form = dict(request.form)
        form.pop("target_set", None)
        if exp_id != "auto":
            set_id, msg, cat = _import_tables(exp_id, [(f.name, f.read_bytes()) for f in files], form)
            flash(msg, cat)
            return redirect(url_for("experiment", exp_id=exp_id) + "#annotations")
        # automatic: send each row to the experiment that holds a recording with that file_name
        per_exp, unmatched = {}, {}
        with db() as con:
            stems = {}
            for r in rows(con, "SELECT r.file_name, r.experiment_id FROM recordings r"):
                stems.setdefault(legacy.norm_name(r["file_name"]), r["experiment_id"])
        for f in files:
            try:
                df = legacy.read_table_bytes(f.read_bytes(), f.name)
            except Exception as e:
                flash(f"{f.name}: {e}", "error")
                continue
            fn_col = next((col for col in df.columns if legacy._norm(col) in ("file_name", "filename")), None)
            if fn_col is None:
                flash(f"{f.name}: no file_name column, so the experiment cannot be worked out — choose one.", "error")
                continue
            for i, fn in enumerate(df[fn_col]):
                eid = stems.get(legacy.norm_name(fn))
                if eid is None:
                    unmatched[str(fn)] = unmatched.get(str(fn), 0) + 1
                    continue
                per_exp.setdefault(eid, {}).setdefault(f.name, []).append(i)
            for eid, by_file in per_exp.items():
                if f.name in by_file:
                    by_file[f.name] = df.iloc[by_file[f.name]].to_csv(index=False).encode()
        msgs = []
        for eid, by_file in per_exp.items():
            get_exp_or_404(eid)
            tables = [(n if n.lower().endswith(".csv") else n.rsplit(".", 1)[0] + ".csv", b)
                      for n, b in by_file.items() if isinstance(b, bytes)]
            _, msg, _ = _import_tables(eid, tables, form)
            with db() as con:
                msgs.append(f"{one(con, 'SELECT name FROM experiments WHERE id=?', (eid,))['name']}: {msg}")
        if unmatched:
            msgs.append("Rows whose file_name matches no imported ABF (import the ABFs first): " +
                        "; ".join(f"{k}: {v}" for k, v in list(unmatched.items())[:10]))
        flash(" | ".join(msgs) or "Nothing imported.", "ok" if per_exp and not unmatched else "warn")
        if len(per_exp) == 1:
            return redirect(url_for("experiment", exp_id=next(iter(per_exp))) + "#annotations")
        return redirect(url_for("experiments"))

    # ------------------------------------------------------------- import a whole folder
    def _root_hint(folder):
        return f"sudo /opt/nanotag/current/deploy/add-import-root.sh '{folder}'"

    @app.get("/import")
    def import_page():
        start = request.args.get("path") or ""
        if not start:
            extra = [str(r) for r in c.IMPORT_ROOTS if Path(r).resolve() != c.INCOMING_DIR.resolve()]
            start = extra[0] if extra else str(c.INCOMING_DIR)
        return render_template("import.html", start=start, roots=browse_roots(),
                               default_set=folder_import.DEFAULT_SET_NAME)

    @app.get("/api/import/scan")
    def api_import_scan():
        raw = (request.args.get("path") or "").strip()
        if not raw:
            return jsonify({"error": "Type or pick a folder first."}), 400
        folder = Path(raw).expanduser()
        if not folder.is_absolute():
            return jsonify({"error": "Use the full path of the folder, e.g. /home/you/NanoporeTagging/SiO2_Tagging"}), 400
        if not _within_roots(folder, include_store=False):
            return jsonify({"error": f"NanoTag is not allowed to read {folder} yet. An admin can allow it by "
                                     f"running this once on the server:", "hint": _root_hint(folder)}), 403
        try:
            if not folder.is_dir():
                return jsonify({"error": f"{folder} is not a folder (or the NanoTag service cannot see it).",
                                "hint": _root_hint(folder)}), 404
            plan = folder_import.scan(folder, recursive=request.args.get("recursive") == "1",
                                      set_name=(request.args.get("set_name") or folder_import.DEFAULT_SET_NAME).strip())
        except PermissionError:
            return jsonify({"error": f"The NanoTag service may not read {folder}. Fix with:",
                            "hint": _root_hint(folder)}), 403
        for g in plan["groups"]:
            g["allowed"] = not g["exists"] or auth.can_view_experiment(
                current_user, {"id": g["experiment_id"], "restricted": g["restricted"]})
        return jsonify(plan)

    @app.post("/api/import/run")
    def api_import_run():
        d = request.get_json(force=True) or {}
        mode = d.get("mode") or "inplace"
        if mode not in folder_import.MODES:
            return jsonify({"error": "bad mode"}), 400
        items = []
        for it in d.get("items") or []:
            abf = Path(it.get("abf") or "")
            if not abf.is_file() or not folder_import.is_abf(abf) or not _within_roots(abf, include_store=False):
                return jsonify({"error": f"Not an ABF inside an allowed folder: {abf}"}), 400
            ev = it.get("events") or None
            if ev and (not Path(ev).is_file() or not _within_roots(Path(ev), include_store=False)):
                return jsonify({"error": f"Event file not readable: {ev}"}), 400
            items.append({"abf": str(abf), "events": ev,
                          "experiment": (it.get("experiment") or "").strip() or naming.guess_experiment_name(abf.name)})
        if not items:
            return jsonify({"error": "Nothing ticked to import."}), 400
        set_name = (d.get("set_name") or folder_import.DEFAULT_SET_NAME).strip()
        try:
            done = folder_import.enqueue_import(items, mode, set_name, current_user.username,
                                                can_view=lambda e: auth.can_view_experiment(current_user, e),
                                                folder=d.get("folder"), formula=d.get("formula") or "tagger",
                                                replace=bool(d.get("replace")))
        except PermissionError as e:
            return jsonify({"error": str(e)}), 403
        n_ev = sum(1 for it in items if it["events"])
        flash(f"Importing {len(items)} recording(s) and {n_ev} event file(s) into {len(done)} experiment(s). "
              f"Events are available right away; each recording shows 'ready' once its signal is processed "
              f"(about a minute per 1.8 GB file, several in parallel).", "ok")
        target = (url_for("experiment", exp_id=done[0][0]) + "#recordings") if len(done) == 1 else url_for("experiments")
        return jsonify({"ok": True, "jobs": [{"experiment_id": e, "job_id": j, "n": n} for e, j, n in done],
                        "redirect": target})

    @app.get("/help")
    def help_page():
        return render_template("help.html", incoming=str(c.INCOMING_DIR), roots=[str(r) for r in c.IMPORT_ROOTS])

    @app.post("/admin/users/<username>/active")
    @admin_required
    def admin_user_active(username):
        try:
            auth.set_active(username, request.form.get("active") == "1")
        except ValueError as e:
            flash(str(e), "error")
        return back()
