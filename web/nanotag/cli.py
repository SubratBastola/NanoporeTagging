"""nanotag-admin: command-line administration.

    nanotag-admin init                              create folders + database (idempotent)
    nanotag-admin ensure-admin [--password PW]      create 'admin' if it doesn't exist (default admin2025!!)
    nanotag-admin add-user NAME [--admin] [--password PW] [--full-name "..."]
    nanotag-admin passwd NAME [--password PW]       (prompts if --password is omitted)
    nanotag-admin set-role NAME admin|user
    nanotag-admin disable NAME | enable NAME
    nanotag-admin list-users
    nanotag-admin register-model PATH [--name N] [--default]
    nanotag-admin backup [--keep-days 14]
    nanotag-admin import-folder DIR [--mode inplace|copy|link|move] [--all] [--recursive] [--set-name N]
                                [--user NAME] [--dry-run]
                                                    import every ABF + its _event.csv (like the web page)
    nanotag-admin export-site [--out FILE] [--with-zarr] [--with-abf]
                                                    everything needed to move this server: users, experiments,
                                                    annotations + history, models, clustering outputs, settings
    nanotag-admin import-site BUNDLE|STAGING_DIR [--force] [--map OLD=NEW]
                                                    install a site bundle here (REPLACES this server's data; stop
                                                    the services first — deploy/migrate-from.sh does it all)
    nanotag-admin site-summary                      what an export would contain
    nanotag-admin export-snippets SET [--n 300] [--modified-only] [--fs 2000] [--no-fix] [--out FILE]
                                                    the signal around each event of a set (id or exact name)
                                                    with its points, the points it was copied from and Fix's
                                                    guesses, in one small .zip (for tuning Fix)
    nanotag-admin check                             self-test used by install/update scripts
"""
import argparse
import getpass
import hashlib
import shutil
import socket
import sqlite3
import sys
import time
from pathlib import Path

from . import auth
from .config import cfg
from .db import connect, db, jload, migrate, now, one

DEFAULT_ADMIN_PASSWORD = "admin2025!!"


def _pw(args, confirm=True):
    if args.password:
        return args.password
    p1 = getpass.getpass("New password: ")
    if confirm and p1 != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    return p1


def cmd_qc_split(args):
    from .corrections import split_existing
    migrate()
    with db() as con:
        r = one(con, "SELECT value FROM site_meta WHERE key='qc_split'")
    rep = jload(r["value"], {}) if r and r["value"] not in (None, "running") else {}
    if rep.get("error"):
        print(f"The split on update failed: {rep['error']}")
    for x in rep.get("sets") or []:
        print(f"split {time.strftime('%Y-%m-%d %H:%M', time.localtime(rep['at']))}: '{x['set']}' -> '{x['corrected']}' "
              f"({x['events_restored']} put back, {x['events_undeleted']} undeleted, {x['events_removed']} removed)")
    if r is not None and not rep.get("sets") and not rep.get("error"):
        print("The update found no set changed in place by QC.")
    if args.run:
        done = split_existing()
        print(f"{len(done)} set(s) split now." if done else "No NN set is changed in place without a QC_corrected_ set.")


def cmd_init(args):
    c = cfg()
    c.ensure_dirs()
    v = migrate()
    print(f"Data folder: {c.DATA}\nDatabase: {c.DB_PATH} (schema v{v})")


def cmd_ensure_admin(args):
    migrate()
    if auth.get_user_row("admin"):
        print("User 'admin' already exists (password unchanged).")
        return
    auth.add_user("admin", args.password or DEFAULT_ADMIN_PASSWORD, "admin", "Administrator", enforce_policy=False)
    print("Created user 'admin'.")


def cmd_add_user(args):
    migrate()
    auth.add_user(args.name, _pw(args), "admin" if args.admin else "user", args.full_name or "")
    print(f"Added {'admin' if args.admin else 'user'} '{args.name}'.")


def cmd_passwd(args):
    auth.set_password(args.name, _pw(args))
    print(f"Password updated for '{args.name}'.")


def cmd_set_role(args):
    auth.set_role(args.name, args.role)
    print(f"'{args.name}' is now {args.role}.")


def cmd_enable(args, active=True):
    auth.set_active(args.name, active)
    print(f"'{args.name}' {'enabled' if active else 'disabled'}.")


def cmd_list(args):
    for u in auth.list_users():
        last = time.strftime("%Y-%m-%d %H:%M", time.localtime(u["last_login"])) if u["last_login"] else "never"
        print(f"{u['username']:20s} {u['role']:6s} {'active' if u['active'] else 'DISABLED':9s} last login: {last}")


def cmd_register_model(args):
    c = cfg()
    c.ensure_dirs()
    migrate()
    from .algorithms import WRONG_CHECKPOINT, detect_checkpoint
    src = Path(args.path)
    data = src.read_bytes()
    h = hashlib.sha256(data).hexdigest()
    name = args.name or src.stem
    algo = detect_checkpoint(src)
    if algo is None:
        raise SystemExit(f"{src}: {WRONG_CHECKPOINT}")
    with db() as con:
        ex = one(con, "SELECT * FROM models WHERE sha256=?", (h,))
        if ex:
            print(f"Model already registered as '{ex['name']}' ({ex.get('algorithm') or algo}).")
            if args.default:
                con.execute("UPDATE models SET is_default=(id=?) WHERE algorithm=?", (ex["id"], ex.get("algorithm") or algo))
            return
        base, i = name, 2
        while one(con, "SELECT id FROM models WHERE name=?", (name,)):
            name = f"{base}_{i}"
            i += 1
        dest = c.MODELS_DIR / f"{name}_{h[:8]}.pt"
        shutil.copy2(src, dest)
        first = one(con, "SELECT COUNT(*) AS n FROM models WHERE algorithm=?", (algo,))["n"] == 0
        cur = con.execute("INSERT INTO models(name, path, sha256, is_default, uploaded_by, created_at, algorithm, filename) "
                          "VALUES (?,?,?,?,?,?,?,?)", (name, str(dest), h, 1 if (first or args.default) else 0,
                                                       "install", now(), algo, src.name))
        if args.default:
            con.execute("UPDATE models SET is_default=(id=?) WHERE algorithm=?", (cur.lastrowid, algo))
    print(f"Registered {algo} model '{name}' -> {dest}")


def cmd_backup(args):
    c = cfg()
    c.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    dest = c.BACKUP_DIR / f"nanotag-{time.strftime('%Y%m%d-%H%M%S')}.sqlite3"
    src = connect()
    dst = sqlite3.connect(str(dest))
    with dst:
        src.backup(dst)
    dst.close()
    src.close()
    print(f"Backup written: {dest}")
    cutoff = time.time() - args.keep_days * 86400
    for f in c.BACKUP_DIR.glob("nanotag-*.sqlite3"):
        if f.stat().st_mtime < cutoff:
            f.unlink()
            print(f"Pruned {f.name}")


def cmd_import_folder(args):
    from . import folder_import
    migrate()
    plan = folder_import.scan(Path(args.dir).resolve(), recursive=args.recursive, set_name=args.set_name)
    items = []
    for g in plan["groups"]:
        print(f"\n{g['experiment']}  ({'existing' if g['exists'] else 'new'} experiment)")
        for it in g["items"]:
            take = it["selected"] or (args.all and not (it["existing"] and it["existing"]["status"] != "missing"))
            e = it["events"]
            ev = (f"{e['name']} ({e['rows']} rows)" if e and not e["error"] else
                  f"{e['name']} UNREADABLE: {e['error']}" if e else "-")
            x = it["existing"]
            st = ("new" if not x else f"in NanoTag, {x['n_events']} events" + (" (DIFFERS)" if x.get("differs") else "")
                  if x["has_events"] else
                  "in NanoTag, EVENTS MISSING" if e else "in NanoTag")
            print(f"  [{'x' if take else ' '}] {it['name']:<50s} {it['condition'] or '-':<9s} {st:<28s} {ev}")
            if take:
                items.append({"abf": it["abf"], "events": it["events"]["path"] if it["events"] and not
                              it["events"]["error"] else None, "experiment": g["experiment"]})
    if plan["unused_tables"]:
        print("\nNot used:")
        for t in plan["unused_tables"]:
            print(f"  {t['name']}: {t['why']}")
    print(f"\n{len(items)} of {plan['n_abf']} ABF file(s) selected.")
    if args.dry_run or not items:
        return
    for exp_id, jid, n in folder_import.enqueue_import(items, args.mode, args.set_name, args.user,
                                                       folder=str(Path(args.dir).resolve())):
        print(f"Queued import job #{jid}: {n} recording(s) -> experiment #{exp_id}")


def cmd_export_site(args):
    from . import sitemove
    c = cfg()
    c.ensure_dirs()
    migrate()
    out = Path(args.out) if args.out else (
        c.DATA / "exports" / f"nanotag-site-{socket.gethostname()}-{time.strftime('%Y%m%d-%H%M%S')}.tar")
    if args.out and not out.is_absolute():
        out = c.DATA / "exports" / out
    print(f"Exporting NanoTag {c.VERSION} data + configuration"
          + (" + display data" if args.with_zarr else "") + (" + ABFs" if args.with_abf else ""))
    sitemove.export_site_to_file(out, include_zarr=args.with_zarr, include_abf=args.with_abf, user="cli")
    try:
        out.chmod(0o640)
    except OSError:
        pass
    print(f"BUNDLE={out}")


def cmd_export_snippets(args):
    from . import snippets
    c = cfg()
    c.ensure_dirs()
    migrate()
    s = snippets.find_set(args.set)
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s["name"])[:60].strip("_")
    out = Path(args.out) if args.out else Path(f"snippets-{s['id']}-{stem}-{time.strftime('%Y%m%d-%H%M')}.zip")
    if not out.is_absolute():
        out = c.DATA / "exports" / out
    out, n = snippets.export(s["id"], out, n=args.n, modified_only=args.modified_only, fs_out=args.fs,
                             with_fix=not args.no_fix, seed=args.seed)
    print(f"SNIPPETS={out}")
    print(f"Copy it to your home folder:  sudo cp '{out}' ~/ && sudo chown $USER ~/'{out.name}'")


def cmd_import_site(args):
    from . import sitemove
    maps = []
    for m in args.map or []:
        if "=" not in m:
            sys.exit(f"--map needs OLD=NEW, got {m!r}")
        a, b = m.split("=", 1)
        maps.append((a, b))
    rep = sitemove.import_site(args.source, force=args.force, keep_inplace=not args.copy_inplace, path_map=maps)
    print(f"\nImported {rep['users']} user(s) and {rep['experiments']} experiment(s).")
    if rep.get("backup"):
        print(f"Previous database: {rep['backup']}")
    if rep.get("portable_config"):
        print("Old server settings worth keeping (migrate-from.sh --apply-config copies them):")
        for k, v in rep["portable_config"].items():
            print(f"  {k}={v}")
    print(f"All old settings saved in {rep['config_file']}")
    for w in rep["warnings"]:
        print(f"NOTE: {w}")


def cmd_site_summary(args):
    from . import sitemove
    migrate()
    s = sitemove.site_summary()
    print("Contents:", ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in s["counts"].items()))
    for k, v in s["bytes"].items():
        print(f"  {k:16s} {v / 1e9:10.3f} GB")
    print(f"  ABFs used in place (outside the data folder): {s['inplace_abf']}")


def cmd_check(args):
    c = cfg()
    ok = True
    print(f"NanoTag {c.VERSION}")
    try:
        v = migrate()
        with db() as con:
            n = one(con, "SELECT COUNT(*) AS n FROM users")["n"]
        print(f"  database ok (schema v{v}, {n} users)")
    except Exception as e:
        ok = False
        print(f"  DATABASE ERROR: {e}")
    for f in ("NeuralNetwork.py", "clustering.py"):
        p = c.VENDOR_DIR / f
        print(f"  {'ok ' if p.exists() else 'MISSING'} {p}")
        ok &= p.exists()
    for mod in ("numpy", "scipy", "pandas", "zarr", "pyabf", "torch", "sklearn", "dash", "flask", "matplotlib"):
        try:
            __import__(mod)
            from importlib.metadata import version as _v
            dist = {"sklearn": "scikit-learn"}.get(mod, mod)
            print(f"  ok  {mod} {_v(dist)}")
        except Exception as e:
            ok = False
            print(f"  IMPORT ERROR {mod}: {e}")
    try:
        from . import vendor
        vendor.neuralnetwork()
        vendor.clustering()
        print("  ok  original NeuralNetwork.py / clustering.py import")
    except Exception as e:
        ok = False
        print(f"  ERROR loading original scripts: {e}")
    du = shutil.disk_usage(c.DATA)
    print(f"  disk free under {c.DATA}: {du.free / 1e12:.2f} TB")
    sys.exit(0 if ok else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nanotag-admin", description="NanoTag administration")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("init").set_defaults(fn=cmd_init)
    p = sp.add_parser("ensure-admin"); p.add_argument("--password"); p.set_defaults(fn=cmd_ensure_admin)
    p = sp.add_parser("add-user"); p.add_argument("name"); p.add_argument("--admin", action="store_true")
    p.add_argument("--password"); p.add_argument("--full-name"); p.set_defaults(fn=cmd_add_user)
    p = sp.add_parser("passwd"); p.add_argument("name"); p.add_argument("--password"); p.set_defaults(fn=cmd_passwd)
    p = sp.add_parser("set-role"); p.add_argument("name"); p.add_argument("role", choices=["admin", "user"])
    p.set_defaults(fn=cmd_set_role)
    p = sp.add_parser("disable"); p.add_argument("name"); p.set_defaults(fn=lambda a: cmd_enable(a, False))
    p = sp.add_parser("enable"); p.add_argument("name"); p.set_defaults(fn=lambda a: cmd_enable(a, True))
    sp.add_parser("list-users").set_defaults(fn=cmd_list)
    p = sp.add_parser("register-model"); p.add_argument("path"); p.add_argument("--name")
    p.add_argument("--default", action="store_true"); p.set_defaults(fn=cmd_register_model)
    p = sp.add_parser("backup"); p.add_argument("--keep-days", type=int, default=14); p.set_defaults(fn=cmd_backup)
    sp.add_parser("check").set_defaults(fn=cmd_check)
    p = sp.add_parser("export-site", help="export users, experiments, annotations, models, outputs and settings")
    p.add_argument("--out", help="bundle file (default <data>/exports/nanotag-site-<host>-<time>.tar)")
    p.add_argument("--with-zarr", action="store_true", help="include display data (no re-ingest needed)")
    p.add_argument("--with-abf", action="store_true", help="include the ABF files and pending uploads")
    p.set_defaults(fn=cmd_export_site)
    p = sp.add_parser("import-site", help="install a site bundle (replaces this server's data)")
    p.add_argument("source", help="bundle .tar, or a staging folder prepared by migrate-from.sh")
    p.add_argument("--force", action="store_true", help="replace a server that already has data")
    p.add_argument("--map", action="append", metavar="OLD=NEW", help="rewrite ABF path prefix (repeatable)")
    p.add_argument("--copy-inplace", action="store_true",
                   help="use the bundled copies of in-place ABFs even if the same path exists here")
    p.set_defaults(fn=cmd_import_site)
    sp.add_parser("site-summary").set_defaults(fn=cmd_site_summary)
    p = sp.add_parser("export-snippets", help="the signal around each event of a set with its points, in a "
                                              "small .zip (for tuning Fix)")
    p.add_argument("set", help="the set's id or exact name")
    p.add_argument("--n", type=int, default=300, help="at most this many events, picked at random (0 = all; "
                                                      "default 300, about 20 MB)")
    p.add_argument("--modified-only", action="store_true",
                   help="only events whose points differ from the event they were copied from (QC-moved)")
    p.add_argument("--fs", type=float, default=2000.0, help="sampling rate of the saved signal (default 2000 Hz)")
    p.add_argument("--no-fix", action="store_true", help="leave out Fix's guesses (faster)")
    p.add_argument("--seed", type=int, default=1, help="for the random pick")
    p.add_argument("--out", help="file (default <data>/exports/snippets-<set id>-<name>-<time>.zip)")
    p.set_defaults(fn=cmd_export_snippets)
    p = sp.add_parser("qc-split", help="QC corrections in their own sets: show what the 0.1.28 update split; "
                                       "--run splits NN sets still changed in place")
    p.add_argument("--run", action="store_true"); p.set_defaults(fn=cmd_qc_split)
    p = sp.add_parser("import-folder"); p.add_argument("dir")
    p.add_argument("--mode", choices=["inplace", "copy", "link", "move"], default="inplace")
    p.add_argument("--all", action="store_true", help="also ABFs without an event file (e.g. baseline)")
    p.add_argument("--recursive", action="store_true"); p.add_argument("--set-name", default="Event CSVs")
    p.add_argument("--user", default="admin"); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_import_folder)
    args = ap.parse_args(argv)
    try:
        args.fn(args)
    except ValueError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
