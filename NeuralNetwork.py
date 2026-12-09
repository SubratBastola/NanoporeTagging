# Neural landmark pipeline V3 — standalone replacement for the original ABF/Excel script.
# Put best_opt_strict.pt in the same directory. Optical CNN first, electrical CNN second.
# Run: python NeuralNetwork.py
# Optional smoke test: python NeuralNetwork.py --npz demo_event.npz
# Dependencies: numpy scipy pandas openpyxl pyabf torch>=2.4
# Synthetic-trained model; validate on annotated experimental signals before production use.

import os, glob, json, tempfile, time
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import find_peaks, medfilt

OUTPUT_SUFFIX = "__predicted_v3_cnn"
ALGO_VERSION = "neural-optical-v3.0"   # stored in checkpoints; changing it forces Phase B to redo rows


# ============================== LANDMARK CONFIG ==============================
@dataclass
class LandmarkConfig:
    # ---- where to look (relative to the window tags) ----
    SEARCH_FRAC: float = 0.15      # O1 / O3 search half-width around each tag, fraction of window length
    SEARCH_MIN_S: float = 0.020
    SEARCH_MAX_S: float = 1.000
    PRIOR_STRENGTH: float = 0.50   # pull toward the tags (fit-error inflation at the search-zone edge)
    MAX_RAMP_FRAC: float = 0.15    # longest allowed rise/fall, fraction of window length
    MAX_RAMP_S: float = 0.40
    RAMP_PENALTY: float = 0.10     # prefers crisp edges over slow drift
    # ---- optical smoothing ----
    DESPIKE_LOC_MS: float = 30.0   # median filter for locating edges (kills glitches; capped at 10% of window)
    DESPIKE_MS: float = 15.0       # median filter for the precise corner fit (capped at 5% of window)
    FIT_POINTS: int = 300          # grid resolution of each fit pass
    MIN_EDGE_Z: float = 8.0        # weaker edges get a "weak rise/fall" note (pure noise scores ~1, p95 ~6-8)
    # ---- electrical ----
    ELEC_SMOOTH_MS: float = 1.0
    ELEC_BASE_MS: float = 60.0     # rolling-median baseline length
    ENTRY_POLARITY: int = +1       # +1 = upward entry spike, -1 = downward, 0 = whichever is bigger
    EXIT_POLARITY: int = -1        # -1 = downward exit spike (as in the examples)
    SPIKE_MIN_Z: float = 3.0
    FIRST_BIG_FRAC: float = 0.6    # E2 = FIRST spike that is >= 60% of the biggest one in the entry zone
    SPIKE_PAD_MIN_S: float = 0.020
    SPIKE_PAD_FRAC: float = 0.04   # spike search also extends 4% of the event length past O2 / O3
    SPIKE_PRE_S: float = 0.010     # entry spike may sit slightly before O1
    E4_QUIET_MS: float = 3.0       # E4 = start of the first >= 3 ms quiet stretch after E3
    E4_MAX_S: float = 0.100
    MIN_GAP_S: float = 0.0005
    LEVEL_MS: float = 15.0         # averaging length for the reported V / pA levels


DEFAULT_LM_CFG = LandmarkConfig()


# ============================== PIPELINE CONFIG ==============================
# NPZ build
CONTEXT_FRAC   = 0.55   # signal kept on EACH side of the window, as a fraction of window length...
CONTEXT_MIN_S  = 0.35   # ...but at least this much (the old 10 ms pad gave no baseline to compare against)
CONTEXT_MAX_S  = 3.0
LPF_HZ         = 100.0  # optical + reference low-pass (same as before); None disables
ELEC_LPF_HZ    = 1000.0 # electrical low-pass. 100 Hz (old value) smeared/shrank the spikes; set to
                        # 100.0 if you need spike heights comparable with older output files.
BESSEL_ORDER   = 6      # (Butterworth order, name kept from the old script)
TARGET_FS      = 5000.0
MIN_SAMPLES    = 32
MAX_WINDOW_S   = 60.0
NPZ_DIRNAME    = "_tmp_npz_v3_cnn"   # new folder: old NPZs only had 10 ms of context

USE_FIXED_CHANNELS = True
CH_ELEC, CH_OPT, CH_OPTREF = 0, 2, 3

LM_CFG = LandmarkConfig()        # override knobs here, e.g. LandmarkConfig(SEARCH_FRAC=0.10)

XLSX_FLUSH_EVERY_ROWS = 10
FORCE_REDO_PHASE_B = False       # checkpoints from a different ALGO_VERSION are ignored automatically

ATOMIC_WRITE_RETRIES = 6
ATOMIC_WRITE_RETRY_DELAY_S = 0.25

REQUIRED_IN_COLS = ["event_id","file_name","sensor","analytes","solution","window_start","window_end"]
OUT_COLS = [
    "event_id","file_name","sensor","analytes","solution",
    "event_start (s)","event_end (s)","notes",
    "Base (V)","Step (V)","RefBase (V)","RefStep (V)",
    "entry Base (pA)","entry Peak (pA)","exit Peak (pA)","exit Base (pA)",
    "duration","OSC","RefOSC","entry spike","exit spike",
    "event_plateau","event_plateau_t","entry_base_t","entry_peak_t","exit_peak_t","exit_base_t",
    # QC (new, appended at the end): edge / spike strength. Low values = check that row.
    "rise_z","fall_z","entry_spike_z","exit_spike_z",
]


# ============================== GENERIC DSP UTILS ==============================
def robust_sigma(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1e-12
    return float(1.4826 * np.median(np.abs(x - np.median(x))) + 1e-12)


def _odd(n):
    n = int(max(1, round(n)))
    return n if n % 2 else n + 1


def moving_average(x, n):
    n = _odd(n)
    if n <= 1:
        return np.asarray(x, float)
    pad = n // 2
    k = np.ones(n) / n
    return np.convolve(np.pad(np.asarray(x, float), pad, mode="edge"), k, mode="valid")


def despike(y, n):
    """Median filter: removes narrow glitches but keeps step edges and ramps in place."""
    n = _odd(n)
    y = np.asarray(y, float)
    if n < 3 or y.size < n:
        return y
    return medfilt(y, n)


def _fill_nan(x):
    x = np.asarray(x, float)
    bad = ~np.isfinite(x)
    if bad.any():
        if bad.all():
            return np.zeros_like(x)
        idx = np.arange(x.size)
        x = x.copy(); x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def level_near(t, y, tc, side, span_s):
    """Median of y just before (side=-1) / just after (+1) / around (0) time tc."""
    if side < 0:   m = (t >= tc - span_s) & (t <= tc)
    elif side > 0: m = (t >= tc) & (t <= tc + span_s)
    else:          m = (t >= tc - span_s / 2) & (t <= tc + span_s / 2)
    return float(np.median(y[m])) if np.any(m) else float(np.interp(tc, t, y))


def design_sos(order, cutoff_hz, fs):
    if cutoff_hz is None:
        return None
    cutoff_hz = min(float(cutoff_hz), 0.45 * fs)
    return signal.butter(order, cutoff_hz, btype="low", output="sos", fs=fs)


def apply_filtfilt(x, sos):
    x = np.asarray(x, dtype=np.float32)
    if sos is None or len(x) < 8:
        return x
    try:
        return signal.sosfiltfilt(sos, x).astype(np.float32)
    except Exception:
        y = signal.sosfilt(sos, x)
        y = signal.sosfilt(sos, y[::-1])[::-1]
        return y.astype(np.float32)


def stride_decimate(x, fs_in, fs_target):
    if fs_target is None:
        return np.asarray(x, dtype=np.float32), float(fs_in)
    dec = max(1, int(round(float(fs_in) / float(fs_target))))
    return np.asarray(x[::dec], dtype=np.float32), float(fs_in / dec)


import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
N=384
def patch(t,y,tag,D,kind,role):
    if kind=='opt':
        h=min(max(.43*D,.055),1.6); g=tag+np.linspace(-h-.04,h+min(.23*D,.18)+.035,N)*role
    else: g=tag+np.linspace(-.135,.245,N)
    v=np.interp(g,t,y); v=np.clip((v-np.median(v))/max(np.std(v),1e-9),-12,12)
    return np.stack([v,np.linspace(-1,1,N),np.full(N,role),np.full(N,np.log(max(D,.02)))],axis=0).astype('float32'),g
class Block(nn.Sequential):
    def __init__(self,a,b,k=5,s=1): super().__init__(nn.Conv1d(a,b,k,stride=s,padding=k//2),nn.GroupNorm(4,b),nn.SiLU())
class HeatmapNet(nn.Module):
    def __init__(self):
        super().__init__(); self.a=Block(4,12,9); self.b=Block(12,16,7,2); self.c=Block(16,24,7,2); self.d=Block(24,32,5,2); self.mid=Block(32,32,7); self.u=Block(56,24); self.v=Block(40,16); self.w=Block(28,12); self.out=nn.Conv1d(12,2,1); self.pres=nn.Linear(32,2)
    def forward(self,x):
        a=self.a(x); b=self.b(a); c=self.c(b); d=self.mid(self.d(c)); u=self.u(torch.cat([F.interpolate(d,size=c.shape[-1],mode='linear',align_corners=False),c],1)); v=self.v(torch.cat([F.interpolate(u,size=b.shape[-1],mode='linear',align_corners=False),b],1)); w=self.w(torch.cat([F.interpolate(v,size=a.shape[-1],mode='linear',align_corners=False),a],1)); return self.out(w),self.pres(d.mean(-1))
def decode(model,x,g):
    with torch.inference_mode(): h,p=model(torch.from_numpy(x[None])); h=h.softmax(-1)[0].numpy(); p=p.sigmoid()[0].numpy()
    times=[]; conf=[]
    for v in h:
        j=int(v.argmax()); lo=max(0,j-2); hi=min(N,j+3); times.append(float(np.average(g[lo:hi],weights=v[lo:hi]))); conf.append(float(v[lo:hi].sum()))
    return times,p,conf
class NeuralDetector:
    def __init__(self,path=None):
        state=torch.load(path or Path(__file__).with_name('best_opt_strict.pt'),map_location='cpu',weights_only=True); self.opt=HeatmapNet(); self.elec=HeatmapNet(); self.opt.load_state_dict(state['optical']); self.elec.load_state_dict(state['electrical']); self.opt.eval(); self.elec.eval()
    def detect_all(self,t,opt,elec,fs,ws,we):
        D=we-ws; a,pa,ca=decode(self.opt,*patch(t,opt,ws,D,'opt',1)); b,pb,cb=decode(self.opt,*patch(t,opt,we,D,'opt',-1)); o1,o2=a; o3,f=b; ov=bool(min(*pa,*pb)>.65 and o1<o2<f<o3 and min(*ca,*cb)>.025); op=dict(O1=o1,O2=o2,O3=o3,fall_start=f,valid=ov,notes=[] if ov else ['neural optical uncertain'],z_rise=float(pa.min()),z_fall=float(pb.min()))
        a,pa,ca=decode(self.elec,*patch(t,elec,(o1+o2)/2,D,'elec',1)); b,pb,cb=decode(self.elec,*patch(t,elec,(f+o3)/2,D,'elec',-1)); e2=a[0]; e3,e4=b; va=bool(ov and pa[0]>.65 and ca[0]>.05 and e2<e3); vb=bool(ov and min(pb)>.65 and min(cb)>.03 and e2<e3<e4); el=dict(E1=min(o1,e2-.0005),E2=e2,E3=e3,E4=e4,valid_entry=va,valid_exit=vb,z_entry=float(pa[0]),z_exit=float(pb[0]),notes=[] if va and vb else ['neural electrical uncertain']); return op,el


# ============================== FILE / CHECKPOINT UTILS ==============================
def safe_id(x):
    s = str(x).strip()
    for ch in ["/", "\\", " ", ":", "*", "?", '"', "<", ">", "|"]:
        s = s.replace(ch, "_")
    return s or "unknown"


def _json_default(o):
    if hasattr(o, "item"):
        try: return o.item()
        except Exception: pass
    return str(o)


def atomic_write_bytes_via(write_fn, final_path, retries=ATOMIC_WRITE_RETRIES, delay=ATOMIC_WRITE_RETRY_DELAY_S):
    """Write to a tmp file in the same folder, then os.replace() it into place (retries
    around transient Windows locks from antivirus / OneDrive / indexing)."""
    d = os.path.dirname(final_path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=d, suffix=".tmp")
    os.close(fd)
    try:
        write_fn(tmp_path)
        last_err = None
        for attempt in range(retries):
            try:
                os.replace(tmp_path, final_path)
                return
            except PermissionError as e:
                last_err = e
                if attempt < retries - 1:
                    time.sleep(delay * (attempt + 1))
        raise last_err
    except Exception:
        if os.path.exists(tmp_path):
            try: os.remove(tmp_path)
            except Exception: pass
        raise


def atomic_write_json(path, data):
    def _write(tmp_path):
        with open(tmp_path, "w") as f:
            json.dump(data, f, default=_json_default)
    atomic_write_bytes_via(_write, path)


def load_checkpoint(path):
    """Returns {row_index_str: out_row}. Checkpoints from another ALGO_VERSION (or the old
    format) are ignored so stale landmarks are never reused."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except Exception:
        print(f"  [warn] checkpoint {os.path.basename(path)} unreadable, ignoring it.")
        return {}
    if not isinstance(data, dict) or data.get("version") != ALGO_VERSION:
        print(f"  [info] checkpoint {os.path.basename(path)} is from an older algorithm, recomputing.")
        return {}
    return data.get("rows", {})


def save_checkpoint(path, rows):
    atomic_write_json(path, {"version": ALGO_VERSION, "rows": rows})


# ============================== ABF CUT ==============================
def resolve_sweep_range(abf):
    """List of (sweep_idx, t0, t1) in absolute seconds across the whole file."""
    ranges = []; t = 0.0
    for s in range(abf.sweepCount):
        abf.setSweep(sweepNumber=s, channel=0)
        dur = float(abf.sweepLengthSec)
        ranges.append((s, t, t + dur)); t += dur
    return ranges


def cut_span(abf, fs, ranges, t0_abs, t1_abs):
    """Cut [t0_abs, t1_abs] (absolute seconds, sweeps laid end to end) for every channel,
    stitching consecutive sweeps when the span crosses a sweep boundary."""
    fs_ok = float(abf.dataRate) if hasattr(abf, "dataRate") else fs
    parts = [[] for _ in range(abf.channelCount)]
    seg_t0 = None
    for s, s0, s1 in ranges:
        if s1 <= t0_abs or s0 >= t1_abs:
            continue
        i0 = int(round(max(0.0, t0_abs - s0) * fs_ok))
        i1 = int(round((min(s1, t1_abs) - s0) * fs_ok))
        if i1 <= i0:
            continue
        if seg_t0 is None:
            seg_t0 = s0 + i0 / fs_ok
        for ch in range(abf.channelCount):
            abf.setSweep(sweepNumber=s, channel=ch)
            parts[ch].append(np.asarray(abf.sweepY[i0:i1], dtype=np.float32))
    if seg_t0 is None:
        raise ValueError("window not in any sweep")
    return [np.concatenate(p) for p in parts], fs_ok, seg_t0


def pick_channels(names, units):
    if USE_FIXED_CHANNELS:
        return CH_ELEC, CH_OPT, CH_OPTREF
    cand_e = [i for i, u in enumerate(units) if "pa" in str(u).lower() or str(u).lower().endswith("a")]
    elec = cand_e[0] if cand_e else 0
    volt = [i for i, u in enumerate(units) if str(u).lower() == "v"]
    if volt:
        ref = None
        for i in volt:
            if "ref" in str(names[i]).lower(): ref = i; break
        if ref is None and len(volt) >= 2: ref = volt[1]
        if ref is None: ref = volt[0]
        opt = volt[0] if volt[0] != ref else (volt[1] if len(volt) >= 2 else volt[0])
    else:
        others = [i for i in range(len(names)) if i != elec]
        opt = others[0] if others else elec
        ref = others[1] if len(others) > 1 else opt
    return int(elec), int(opt), int(ref)


# ============================== SCAN + GUI PREVIEW ==============================
def _excel_paths(folder):
    out = []
    for pat in ["*.xlsx", "*.xls", "*.xlsm", "*.csv"]:
        out += glob.glob(os.path.join(folder, pat))
    # never treat our own outputs as inputs
    return sorted(p for p in set(out) if "__predicted" not in os.path.basename(p))


def _read_table(xp):
    return pd.read_csv(xp) if xp.lower().endswith(".csv") else pd.read_excel(xp)


def scan_folder(folder):
    excels = _excel_paths(folder)
    abfs = sorted(glob.glob(os.path.join(folder, "**", "*.abf"), recursive=True))
    abf_map = {os.path.splitext(os.path.basename(p))[0].lower(): p for p in abfs}
    matches = []; unmatched = []; mentioned = set()
    for xp in excels:
        try: df = _read_table(xp)
        except Exception: df = pd.DataFrame()
        bases = []
        if not df.empty:
            col = next((c for c in df.columns if str(c).strip().lower() == "file_name"), None)
            if col is not None:
                for v in df[col].dropna().astype(str).values:
                    b = os.path.splitext(os.path.basename(v.strip()))[0].lower()
                    if b: bases.append(b)
        this = []
        for b in sorted(set(bases)):
            if b in abf_map:
                this.append((b, abf_map[b])); mentioned.add(b)
            else:
                unmatched.append((xp, b))
        matches.append((xp, this))
    orphans = [p for b, p in abf_map.items() if b not in mentioned]
    print(f"[scan] Found {len(excels)} Excel(s), {len(abfs)} ABF(s), "
          f"{sum(len(m) for _, m in matches)} matched pair(s).")
    return excels, abfs, matches, unmatched, orphans


def preview_gui(folder, excels, abfs, matches, unmatched, orphans):
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk(); root.title("Preview: Excel/ABF scan"); root.geometry("1100x600")
    try: root.call('wm', 'attributes', '.', '-topmost', True)
    except Exception: pass
    frm = ttk.Frame(root, padding=10); frm.pack(fill="both", expand=True)
    info = (f"Folder: {folder}\nExcels: {len(excels)}   ABFs: {len(abfs)}   Matched pairs: "
            f"{sum(len(m) for _, m in matches)}   Unmatched refs: {len(unmatched)}   Orphans: {len(orphans)}")
    ttk.Label(frm, text=info).pack(anchor="w", pady=(0, 8))
    paned = ttk.PanedWindow(frm, orient="horizontal"); paned.pack(fill="both", expand=True)

    def listbox(parent, title, items):
        lf = ttk.Labelframe(parent, text=title)
        lb = tk.Listbox(lf); sb = ttk.Scrollbar(lf, orient="vertical", command=lb.yview)
        lb.config(yscrollcommand=sb.set)
        lb.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        for it in items: lb.insert("end", it)
        lf.pack(fill="both", expand=True, pady=(0, 6))

    left = ttk.Frame(paned, padding=6)
    listbox(left, "Excels", [os.path.basename(p) for p in excels])
    listbox(left, "ABFs", abfs)
    paned.add(left, weight=1)
    mid = ttk.Frame(paned, padding=6)
    rows = []
    for xp, ml in matches:
        x = os.path.basename(xp)
        if not ml: rows.append(f"[{x}] — no matches")
        rows += [f"[{x}] {b} → {ap}" for b, ap in ml]
    listbox(mid, "Matches (excel → base → abf)", rows)
    paned.add(mid, weight=2)
    right = ttk.Frame(paned, padding=6)
    listbox(right, "Unmatched Excel refs", [f"[{os.path.basename(xp)}]  {b}" for xp, b in unmatched])
    listbox(right, "Orphan ABFs", orphans)
    paned.add(right, weight=1)
    proceed = {"ok": False}
    b = ttk.Frame(frm); b.pack(fill="x", pady=8)
    ttk.Button(b, text="Cancel", command=root.destroy).pack(side="right", padx=(0, 6))
    ttk.Button(b, text="Proceed", command=lambda: (proceed.update(ok=True), root.destroy())).pack(side="right")
    root.mainloop()
    return proceed["ok"]


def pick_folder_dialog():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    try: root.call('wm', 'attributes', '.', '-topmost', True)
    except Exception: pass
    d = filedialog.askdirectory(title="Select folder with Excel + ABF")
    root.destroy(); return d


# ============================== PHASE A: NPZ CREATION ==============================
def npz_path_for(npz_dir, base, event_id, ws, we):
    """Deterministic name; includes the window so an edited window gets a fresh NPZ."""
    return os.path.join(npz_dir, f"{base}__evt{safe_id(event_id)}__{ws:.4f}_{we:.4f}.npz")


def open_abf(abf_path):
    import pyabf
    A = pyabf.ABF(abf_path)
    fs = float(A.dataRate) if hasattr(A, "dataRate") else (1.0 / float(A.dataSecPerPoint))
    return A, fs, resolve_sweep_range(A)


def context_for(D):
    return float(np.clip(CONTEXT_FRAC * D, CONTEXT_MIN_S, CONTEXT_MAX_S))


def build_npz_for_row(A, fs, ranges, base, row, out_path):
    ws = float(row["window_start"]); we = float(row["window_end"])
    if not np.isfinite(ws) or not np.isfinite(we) or we <= ws:
        raise ValueError("bad window_start/window_end")
    if (we - ws) > MAX_WINDOW_S:
        raise ValueError("window too long")
    ctx = context_for(we - ws)
    t0 = max(0.0, ws - ctx); t1 = we + ctx
    if not ranges or we <= ranges[0][1] or ws >= ranges[-1][2]:
        raise ValueError("window not in any sweep")
    ys, fs_ok, seg_t0_abs = cut_span(A, fs, ranges, t0, t1)
    names = [A.adcNames[i] if hasattr(A, "adcNames") else f"ch{i}" for i in range(A.channelCount)]
    units = [A.adcUnits[i] if hasattr(A, "adcUnits") else "" for i in range(A.channelCount)]
    elec_i, opt_i, ref_i = pick_channels(names, units)
    elec, opt, ref = ys[elec_i], ys[opt_i], ys[ref_i]
    L = min(len(elec), len(opt), len(ref))
    elec, opt, ref = elec[:L], opt[:L], ref[:L]

    sos_o = design_sos(BESSEL_ORDER, LPF_HZ, fs_ok)
    sos_e = design_sos(BESSEL_ORDER, ELEC_LPF_HZ, fs_ok)
    elec = apply_filtfilt(elec, sos_e); opt = apply_filtfilt(opt, sos_o); ref = apply_filtfilt(ref, sos_o)
    elec, fs_out = stride_decimate(elec, fs_ok, TARGET_FS)
    opt, _ = stride_decimate(opt, fs_ok, TARGET_FS)
    ref, _ = stride_decimate(ref, fs_ok, TARGET_FS)
    L = min(len(elec), len(opt), len(ref))
    if L < MIN_SAMPLES:
        raise ValueError("too few samples after cut/decimate")
    x_raw = np.stack([elec[:L], opt[:L], ref[:L]], axis=0).astype(np.float32)

    def _write(tmp_path):
        tmp_npz = tmp_path if tmp_path.endswith(".npz") else tmp_path + ".npz"
        np.savez_compressed(tmp_npz, x_raw=x_raw, fs=float(fs_out), t0=float(seg_t0_abs),
                            length=int(L), base_name=base, window_start=ws, window_end=we,
                            version=ALGO_VERSION)
        if tmp_npz != tmp_path:
            os.replace(tmp_npz, tmp_path)
    atomic_write_bytes_via(_write, out_path)
    return out_path


# ============================== PHASE B: LANDMARKS ==============================
KEYS=['O1','O2','O3','E1','E2','E3','E4']; TIMECOLS=['event_start (s)','event_plateau_t','event_end (s)','entry_base_t','entry_peak_t','exit_peak_t','exit_base_t']
EXTRA=['detector_method','QC_status','optical_valid','entry_valid','exit_valid','optical_disagreement_ms','entry_disagreement_ms','exit_disagreement_ms','recovery_disagreement_ms']+[k+'_candidate_s' for k in KEYS]

OUT_COLS += EXTRA

def make_row(t,elec,opt,ref,fs,ws,we,detect,method):
    t=np.asarray(t,float); opt=_fill_nan(opt); elec=_fill_nan(elec); ref=_fill_nan(ref)
    op,el=detect(t,opt,elec,fs,ws,we); p={**op,**el}; ov=bool(op['valid']); iv=bool(el['valid_entry']); xv=bool(el['valid_exit']); notes=list(op['notes'])+list(el['notes']); status='accepted' if ov and iv and xv else 'review_required'
    span=.015
    def lev(y,tc,side): return level_near(t,y,tc,side,span) if np.isfinite(tc) else None
    def at(y,tc): return float(np.interp(tc,t,y)) if np.isfinite(tc) else None
    def osc(a,b): return abs((b-a)/((a+b)/2)*100) if a is not None and b is not None and a+b!=0 else None
    v0,v1=lev(opt,op['O1'],-1),lev(opt,op['O2'],1); r0,r1=lev(ref,op['O1'],-1),lev(ref,op['O2'],1)
    eb,ep=lev(elec,el['E1'],-1),at(elec,el['E2']); xp,xb=at(elec,el['E3']),lev(elec,el['E4'],1)
    # Validity applies by channel; failed candidates are preserved only in audit columns.
    d={'detector_method':method,'QC_status':status,'optical_valid':ov,'entry_valid':iv,'exit_valid':xv,'notes':'; '.join(notes) or 'ok','Base (V)':v0 if ov else None,'Step (V)':v1 if ov else None,'RefBase (V)':r0 if ov else None,'RefStep (V)':r1 if ov else None,'OSC':osc(v0,v1) if ov else None,'RefOSC':osc(r0,r1) if ov else None,'duration':op['O3']-op['O1'] if ov else None,'event_plateau':op['O2'] if ov else None,'entry Base (pA)':eb if iv else None,'entry Peak (pA)':ep if iv else None,'exit Peak (pA)':xp if xv else None,'exit Base (pA)':xb if xv else None,'entry spike':ep-eb if iv and ep is not None and eb is not None else None,'exit spike':xp-xb if xv and xp is not None and xb is not None else None,'rise_z':op['z_rise'],'fall_z':op['z_fall'],'entry_spike_z':el['z_entry'],'exit_spike_z':el['z_exit']}
    for k,col,valid in zip(KEYS,TIMECOLS,[ov,ov,ov,iv,iv,xv,xv]): d[col]=float(p[k]) if valid and np.isfinite(p[k]) else None; d[k+'_candidate_s']=float(p[k]) if np.isfinite(p[k]) else None
    for k in EXTRA:
        if k.endswith('_disagreement_ms'): d[k]=p.get(k)
    return d

_DETECTOR = None

def landmarks_from_arrays(t, elec, opt, ref, fs, ws, we, cfg=LM_CFG):
    global _DETECTOR
    if _DETECTOR is None:
        torch.set_num_threads(1)
        _DETECTOR = NeuralDetector()
    return make_row(t,elec,opt,ref,fs,ws,we,_DETECTOR.detect_all,'cnn')


def run_landmarks_on_npz(npz_path, ws=None, we=None, cfg=LM_CFG):
    with np.load(npz_path, allow_pickle=True) as z:
        x_raw = z["x_raw"].astype(np.float64); fs = float(z["fs"]); t0 = float(z["t0"]); L = int(z["length"])
        if ws is None: ws = float(z["window_start"])
        if we is None: we = float(z["window_end"])
    t = t0 + np.arange(L, dtype=np.float64) / fs
    return landmarks_from_arrays(t, x_raw[0], x_raw[1], x_raw[2], fs, float(ws), float(we), cfg)


def fill_spikes(df):
    """entry spike = entry Peak - entry Base ; exit spike = exit Peak - exit Base."""
    for spike, peak, base in [("entry spike", "entry Peak (pA)", "entry Base (pA)"),
                              ("exit spike", "exit Peak (pA)", "exit Base (pA)")]:
        df[spike] = pd.to_numeric(df[peak], errors="coerce") - pd.to_numeric(df[base], errors="coerce")
    return df


def atomic_write_xlsx(df, path):
    def _write(tmp_path):
        tmp_xlsx = tmp_path if tmp_path.endswith(".xlsx") else tmp_path + ".xlsx"
        df.to_excel(tmp_xlsx, index=False)
        if tmp_xlsx != tmp_path:
            os.replace(tmp_xlsx, tmp_path)
    atomic_write_bytes_via(_write, path)


def blank_out_row(row, note):
    out = {c: None for c in OUT_COLS}
    for k in ("event_id", "file_name", "sensor", "analytes", "solution"):
        out[k] = row[k]
    out["notes"] = note
    return out


def _clean(v):
    """Make a cell JSON-safe (numpy scalars -> python, NaN stays NaN)."""
    if hasattr(v, "item"):
        try: v = v.item()
        except Exception: pass
    return v


# ============================== MAIN ==============================
def main():
    folder = pick_folder_dialog()
    if not folder or not os.path.isdir(folder): raise FileNotFoundError("Folder not found")

    excels, abfs, matches, unmatched, orphans = scan_folder(folder)
    if not preview_gui(folder, excels, abfs, matches, unmatched, orphans):
        print("Cancelled."); return
    print(f"\nOutput files will be written next to each source Excel, "
          f"as '<name>{OUTPUT_SUFFIX}.xlsx', inside: {folder}")

    npz_dir = os.path.join(folder, NPZ_DIRNAME)
    os.makedirs(npz_dir, exist_ok=True)

    # ---- Phase A, pass 1: what needs building (no ABF opened yet) ----
    jobs_by_excel = {}
    pending_by_abf = {}
    for xp, pair_list in matches:
        if not pair_list: continue
        df = _read_table(xp)
        miss = [c for c in REQUIRED_IN_COLS if c not in df.columns]
        if miss:
            print(f"[{os.path.basename(xp)}] missing required cols {miss} -> skip file.")
            continue
        base_to_abf = {os.path.splitext(os.path.basename(ap))[0].lower(): ap for _, ap in pair_list}
        jobs = [None] * len(df)
        for i, (_, row) in enumerate(df.iterrows()):
            rec = {k: _clean(row.get(k, None)) for k in REQUIRED_IN_COLS}
            base = os.path.splitext(os.path.basename(str(rec["file_name"]).strip()))[0].lower()
            try:
                ws = float(rec["window_start"]); we = float(rec["window_end"])
            except Exception:
                jobs[i] = {"row": rec, "npz": None, "note": "bad window_start/window_end"}; continue
            if base not in base_to_abf:
                jobs[i] = {"row": rec, "npz": None, "note": "abf not found"}; continue
            target = npz_path_for(npz_dir, base, rec["event_id"], ws, we)
            if os.path.exists(target) and os.path.getsize(target) > 0:
                jobs[i] = {"row": rec, "npz": target, "note": ""}
            else:
                pending_by_abf.setdefault(base_to_abf[base], []).append((xp, i, rec, target, base))
        jobs_by_excel[xp] = jobs

    n_reused = sum(1 for jobs in jobs_by_excel.values() for j in jobs if j and j.get("npz"))
    n_pending = sum(len(v) for v in pending_by_abf.values())
    print(f"\n[Phase A] {n_reused} NPZ(s) already on disk, {n_pending} event(s) to build "
          f"across {len(pending_by_abf)} ABF file(s).")

    # ---- Phase A, pass 2: open each ABF once, cut all its events ----
    for abf_path, items in pending_by_abf.items():
        print(f"  [Phase A] {os.path.basename(abf_path)}: opening once for {len(items)} event(s)...")
        try:
            A, fs, ranges = open_abf(abf_path)
        except Exception as e:
            for xp, i, rec, target, base in items:
                jobs_by_excel[xp][i] = {"row": rec, "npz": None, "note": f"abf open failed: {e}"}
            continue
        for xp, i, rec, target, base in items:
            try:
                build_npz_for_row(A, fs, ranges, base, rec, target)
                jobs_by_excel[xp][i] = {"row": rec, "npz": target, "note": ""}
            except Exception as e:
                jobs_by_excel[xp][i] = {"row": rec, "npz": None, "note": f"npz build failed: {e}"}
        del A

    # ---- Phase B: landmarks ----
    print("\n[Phase B] Landmark detection ...")
    for xp, jobs in jobs_by_excel.items():
        out_xlsx = os.path.splitext(xp)[0] + OUTPUT_SUFFIX + ".xlsx"
        ckpt_path = os.path.splitext(xp)[0] + OUTPUT_SUFFIX + ".checkpoint.json"
        checkpoint = {} if FORCE_REDO_PHASE_B else load_checkpoint(ckpt_path)
        n_already = sum(1 for i in range(len(jobs)) if str(i) in checkpoint)
        print(f"\n[Phase B] {os.path.basename(xp)}: "
              + (f"resuming, {n_already}/{len(jobs)} row(s) already done." if n_already
                 else f"{len(jobs)} row(s) to process."))

        for i, j in enumerate(jobs):
            key = str(i)
            if key in checkpoint:
                continue
            row = j["row"]
            if not j["npz"]:
                out_row = blank_out_row(row, j["note"])
            else:
                try:
                    pred = run_landmarks_on_npz(j["npz"], float(row["window_start"]), float(row["window_end"]))
                    out_row = {k: row[k] for k in ("event_id", "file_name", "sensor", "analytes", "solution")}
                    out_row.update({k: _clean(pred[k]) for k in OUT_COLS if k in pred})
                except Exception as e:
                    out_row = blank_out_row(row, f"landmark fail: {e}")
            checkpoint[key] = out_row

            try:
                save_checkpoint(ckpt_path, checkpoint)
            except PermissionError as e:
                print(f"  [warn] could not write checkpoint after row {i} (will retry on next row): {e}")

            if (i + 1) % XLSX_FLUSH_EVERY_ROWS == 0:
                partial = [checkpoint[str(k)] if str(k) in checkpoint else blank_out_row(jobs[k]["row"], "pending")
                           for k in range(len(jobs))]
                try:
                    atomic_write_xlsx(fill_spikes(pd.DataFrame(partial, columns=OUT_COLS)), out_xlsx)
                    print(f"  [flush] {os.path.basename(out_xlsx)}  ({i+1}/{len(jobs)} rows done so far)")
                except PermissionError as e:
                    print(f"  [warn] could not flush partial xlsx at row {i+1}: {e}")

        df_out = fill_spikes(pd.DataFrame([checkpoint[str(i)] for i in range(len(jobs))], columns=OUT_COLS))
        try:
            atomic_write_xlsx(df_out, out_xlsx)
            n_weak = int(df_out["notes"].astype(str).str.contains("weak").sum())
            print(f"[write] {os.path.basename(out_xlsx)}  ({len(df_out)} rows, {n_weak} flagged 'weak')  ->  {out_xlsx}")
        except PermissionError as e:
            print(f"  [ERROR] could not write final {os.path.basename(out_xlsx)}: {e}")
            print(f"  All results are in {os.path.basename(ckpt_path)} -- close the xlsx and rerun.")

    print("\nDone. Temp NPZs:", npz_dir)


if __name__ == "__main__":
    import argparse, hashlib
    parser = argparse.ArgumentParser(description="Optical-first neural landmark detector")
    parser.add_argument('--npz', type=Path, help='Process a single prepared NPZ instead of opening the folder GUI')
    args = parser.parse_args()
    model_path = Path(__file__).with_name('best_opt_strict.pt')
    if not model_path.is_file():
        parser.error(f'Model not found: {model_path}')
    ALGO_VERSION += '-' + hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]
    torch.set_num_threads(1)
    _DETECTOR = NeuralDetector(model_path)
    if args.npz:
        print(json.dumps(run_landmarks_on_npz(args.npz), indent=2, default=_json_default))
    else:
        main()