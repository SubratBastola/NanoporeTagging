"""Landmark algorithms NanoTag can run on the windows of an annotation set (0.1.25).

Each algorithm wraps one script in vendor/, which is loaded unchanged (vendor.py):

  NN1  NeuralNetwork.py   StrongOpt1D optical model + z-score/refinement; checkpoint {"model": state_dict}
  NN2  NeuralNetwork2.py  optical + electrical heatmap CNNs with a guard layer; checkpoint
                          {"optical": state_dict, "electrical": state_dict}

A checkpoint belongs to one algorithm. NanoTag tells which from the key names inside the file (no torch
needed, see detect_checkpoint), so a checkpoint can have any file name.

A runner turns one event window into a row of results (the columns of the script's __predicted.xlsx).
To add an algorithm: put its script in vendor/, add an entry to ALGORITHMS, and a runner class with
prepare_recording() and run() like the two below. An algorithm without a checkpoint sets "checkpoint": False.
"""
import hashlib
import pickletools
import time
import zipfile
from pathlib import Path

import numpy as np

from .config import cfg

ALGORITHMS = {
    "NN1": {"label": "NN1 · NeuralNetwork.py", "script": "NeuralNetwork.py", "checkpoint": True,
            "default_checkpoint": "best_opt_strict.pt",
            "about": "the original pipeline: StrongOpt1D optical model, z-score edge detection and refinement"},
    "NN2": {"label": "NN2 · NeuralNetwork2.py", "script": "NeuralNetwork2.py", "checkpoint": True,
            "default_checkpoint": "best_opt_strict2.pt",
            "about": "optical and electrical CNNs with a guard layer; marks uncertain events review_required"},
}
DEFAULT_ALGORITHM = "NN1"

# Rule-based landmark guesses (fixer.py), run by the Fix job (jobs.job_fix), not by the NN form (0.1.33).
FIX = {"label": "Fix · fixer.py", "script": "fixer.py",
       "about": "rule-based landmark guesses (the QC editor's Fix buttons) for every event of a set"}
FIX_PARTS = {        # part -> (what the form says, short name for set names and labels)
    "o2": ("O2 only (keep O1, O3 and E1–E4)", "O2"),
    "o2+electrical": ("O2 and E1–E4 (keep O1, O3)", "O2+E"),
    "electrical": ("E1–E4 (keep O1–O3)", "E"),
    "optical": ("O1–O3 from the window (keep E1–E4)", "O"),
    "all": ("all points from the window", "all"),
}


def label(algo):
    if algo == "FIX":
        return FIX["label"]
    return ALGORITHMS.get(algo, {}).get("label", algo or "?")


def describe(src, kind="nn"):
    """(short, long) labels of the algorithm that made a set, from its source_json; (None, None) if none."""
    src = src or {}
    if kind != "nn":
        return None, None
    algo = src.get("algorithm") or "NN1"
    when = ""
    if src.get("run_at"):
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(src["run_at"]))
    if algo == "FIX" and src.get("mode") == "windows":
        short = "Fix · guessed windows" + (" and points" if src.get("part") else "")
        long_ = ("Fix (fixer.py) found the traps' windows in the optical signal of every recording"
                 + (" and guessed their points" if src.get("part") else "")
                 + (f", NanoTag {src['nanotag_version']}" if src.get("nanotag_version") else "")
                 + (f", run {when} by {src.get('run_by')}" if when else ""))
        return short, long_
    if algo == "FIX":
        part = FIX_PARTS.get(src.get("part") or "all", ("", src.get("part") or ""))
        short = "Fix · " + ("guess from windows" if src.get("mode") == "guess" else "fixed " + part[1])
        long_ = (("Fix (fixer.py) guessed every point from the event windows of " if src.get("mode") == "guess"
                  else f"Fix (fixer.py) moved {part[0]} of ") + f"{src.get('source_set_name') or 'a set'}"
                 + (f" (set {src['source_set_id']})" if src.get("source_set_id") else "")
                 + (f", NanoTag {src['nanotag_version']}" if src.get("nanotag_version") else "")
                 + (f", run {when} by {src.get('run_by')}" if when else ""))
        return short, long_
    short = " · ".join(x for x in (algo, src.get("model_file") or (src.get("model") and src["model"] + ".pt")) if x)
    long_ = (f"{label(algo)} with checkpoint {src.get('model_file') or src.get('model')} "
             f"(sha256 {str(src.get('model_sha256') or '')[:12]})"
             + (f", run {when} by {src.get('run_by')}" if when else "")
             + (f", on the windows of {src['source_set_name']}" if src.get("source_set_name") else ""))
    return short, long_


# ------------------------------------------------------------------ checkpoints
def _pickle_strings(path):
    p = Path(path)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            names = [n for n in z.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
            if not names:
                return set()
            data = z.read(names[0])
    else:                                     # the old (pre-1.6) torch format: a plain pickle first
        data = p.read_bytes()[:4 << 20]
    out = set()
    try:
        for _op, arg, _pos in pickletools.genops(data):
            if isinstance(arg, str):
                out.add(arg)
    except Exception:       # noqa: BLE001  (trailing tensor data after the pickle, or a damaged file)
        pass
    return out


def detect_checkpoint(path):
    """'NN1', 'NN2' or None (not a checkpoint NanoTag can run), from the key names in the file."""
    try:
        s = _pickle_strings(path)
    except Exception:       # noqa: BLE001
        return None
    if {"optical", "electrical"} <= s:
        return "NN2"
    if "model" in s:
        return "NN1"
    return None


WRONG_CHECKPOINT = ("This file isn't a checkpoint NanoTag can run. NN1 (NeuralNetwork.py) needs a dict with a "
                    "\"model\" state_dict; NN2 (NeuralNetwork2.py) needs \"optical\" and \"electrical\" state_dicts.")


def script_sha256(algo):
    p = cfg().VENDOR_DIR / ALGORITHMS[algo]["script"]
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def set_name(algo, model_name, source_name, user, when=None):
    """The name of the set a run makes: NN2 · best_opt_strict2 · on Event CSVs · 2026-12-10 14:05 · oguz"""
    t = time.strftime("%Y-%m-%d %H:%M", time.localtime(when or time.time()))
    return " · ".join(x for x in (algo, model_name, f"on {source_name}", t, user) if x)


# ------------------------------------------------------------------ runners
def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


class NN1Runner:
    """NeuralNetwork.py exactly as the NN job ran it up to 0.1.24."""
    algo = "NN1"

    def __init__(self, model_path, log):
        import torch
        from . import vendor
        self.NN = NN = vendor.neuralnetwork()
        NN.set_seed()
        torch.set_num_threads(max(1, cfg().TORCH_THREADS))
        log(f"Algorithm NN1 ({ALGORITHMS['NN1']['script']}) on device {NN.DEVICE}")
        ck = torch.load(model_path, map_location="cpu")
        self.net = NN.StrongOpt1D().to(NN.DEVICE).eval()
        self.net.load_state_dict(ck["model"])

    def prepare_recording(self, rec):
        NN = self.NN
        NN.USE_FIXED_CHANNELS = True
        NN.CH_ELEC, NN.CH_OPT, NN.CH_OPTREF = int(rec["role_elec"]), int(rec["role_opt"]), int(rec["role_optref"])

    def run(self, abf, fs, ranges, base, row, tmp):
        """-> (pred row dict, None); raises on failure with a message for the event's notes."""
        npz = self.NN.npz_path_for(str(tmp), base, row["event_id"])
        try:
            self.NN.build_npz_for_row(abf, fs, ranges, base, row, npz)
        except Exception as ex:
            raise RuntimeError(f"npz build failed: {ex}") from ex
        try:
            return self.NN.run_inference_on_npz(self.net, npz), None
        except Exception as ex:
            raise RuntimeError(f"infer fail: {ex}") from ex

    def resolve_sweep_range(self, abf):
        return self.NN.resolve_sweep_range(abf)


class NN2Runner:
    """NeuralNetwork2.py: its own NPZ cut (build_npz_for_row) and its CNN + guard detector, unchanged.

    The script blanks the landmarks of a channel it is unsure about and keeps its guesses in
    *_candidate_s columns. NanoTag keeps the guesses as the landmarks (with the script's own formulas for
    the levels and features, as if they were valid) and marks the event review_required with the script's
    notes, so a person can check it in QC; review_required events are left out of clustering unless the
    run includes them."""
    algo = "NN2"

    def __init__(self, model_path, log):
        import torch
        from . import vendor
        self.NN = NN = vendor.neuralnetwork2()
        torch.set_num_threads(max(1, cfg().TORCH_THREADS))
        log(f"Algorithm NN2 ({ALGORITHMS['NN2']['script']}, {NN.ALGO_VERSION}) on cpu")
        self.det = NN.GuardedDetector(str(model_path))
        NN._DETECTOR = self.det            # the script's own entry points use this one, not its default file

    def prepare_recording(self, rec):
        NN = self.NN
        NN.USE_FIXED_CHANNELS = True
        NN.CH_ELEC, NN.CH_OPT, NN.CH_OPTREF = int(rec["role_elec"]), int(rec["role_opt"]), int(rec["role_optref"])

    def resolve_sweep_range(self, abf):
        return self.NN.resolve_sweep_range(abf)

    def run(self, abf, fs, ranges, base, row, tmp):
        NN = self.NN
        ws, we = float(row["window_start"]), float(row["window_end"])
        npz = NN.npz_path_for(str(tmp), base, row["event_id"], ws, we)
        try:
            NN.build_npz_for_row(abf, fs, ranges, base, row, npz)
        except Exception as ex:
            raise RuntimeError(f"npz build failed: {ex}") from ex
        try:
            with np.load(npz, allow_pickle=True) as z:
                x = z["x_raw"].astype(np.float64)
                fs_ = float(z["fs"])
                t0 = float(z["t0"])
                n = int(z["length"])
            t = t0 + np.arange(n, dtype=np.float64) / fs_
            elec, opt, ref = x[0], x[1], x[2]
            op, el = self.det.detect_all(t, NN._fill_nan(opt), NN._fill_nan(elec), fs_, ws, we)
            real = NN.make_row(t, elec, opt, ref, fs_, ws, we, lambda *a: (op, el), "cnn+guard")
            if real["QC_status"] == "accepted":
                return real, None
            # the guesses, with the levels and features the script computes for valid landmarks
            forced = NN.make_row(t, elec, opt, ref, fs_, ws, we,
                                 lambda *a: (dict(op, valid=True), dict(el, valid_entry=True, valid_exit=True)),
                                 "cnn+guard")
            pred = dict(forced)
            for k in ("notes", "QC_status", "optical_valid", "entry_valid", "exit_valid"):
                pred[k] = real[k]
            return pred, real
        except Exception as ex:
            raise RuntimeError(f"infer fail: {ex}") from ex


RUNNERS = {"NN1": NN1Runner, "NN2": NN2Runner}

AUDIT = ("QC_status", "optical_valid", "entry_valid", "exit_valid", "rise_z", "fall_z", "entry_spike_z",
         "exit_spike_z", "detector_method")


def review_fields(pred):
    """review_required / review_note / algo_json for an event, from a runner's row."""
    from .db import jdump
    audit = {k: (pred.get(k) if not isinstance(pred.get(k), (float, np.floating)) else _num(pred.get(k)))
             for k in AUDIT if k in pred}
    rr = pred.get("QC_status") == "review_required"
    return {"review_required": 1 if rr else 0, "review_note": (pred.get("notes") or "review required") if rr else None,
            "algo_json": jdump(audit) if audit else None}
