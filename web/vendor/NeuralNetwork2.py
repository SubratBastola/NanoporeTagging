# Neural landmark pipeline V3.2 (CNN + guard layer) — standalone replacement for the original ABF/Excel script.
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

OUTPUT_SUFFIX = "__predicted_v32_cnn"
ALGO_VERSION = "neural-optical-v3.2-guard"   # stored in checkpoints; changing it forces Phase B to redo rows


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


# ============================== GUARD LAYER (v3.2) ==============================
# Sits on top of the CNN. The CNN gives precise corners when it is looking at the right
# feature; the guard checks that it is, and re-locates the landmark with a classical
# detector when it is not. Failure modes it targets:
#   (a) optical landmarks collapsing onto a narrow glitch / transient far from the tags
#   (b) every landmark piling up near one edge (tiny duration, entry spike "late")
#   (c) electrical E2/E3 placed on plain noise, with the CNN still saying "valid"
from scipy.ndimage import median_filter, gaussian_filter1d


class GuardConfig:
    ZONE_FRAC = 0.25        # O1 / O3 must lie within +/- this fraction of D of their tag...
    ZONE_MIN_S = 0.03
    ZONE_MAX_S = 1.0        # ...capped at this
    PRIOR = 0.5             # score down-weighting at the zone edge (0 = none)
    LEVEL_FRAC = 0.08       # length of the level windows either side of an edge (fraction of D)
    LEVEL_MIN_S = 0.04
    LEVEL_MAX_S = 0.15
    RAMP_GAPS_S = (0.004, 0.02, 0.06, 0.15)   # ramp lengths tried by the edge detector
    MAX_RAMP_S = 0.40
    DESPIKE_LOC_MS = 30.0   # median filter before locating (kills glitches shorter than ~half this)
    DESPIKE_FIT_MS = 10.0
    EDGE_VALID_Z = 2.5      # edge significance vs. the drift/noise of the same record
    REL_STEP = 0.5          # CNN edge must be >= this fraction of the strongest same-sign step near the tag
    PERSIST_S = 0.30        # the new level must still hold this long after the edge (rejects dips)
    RETURN_S = 0.15         # ...and must not climb back toward the old level within this time
    RETURN_FRAC = 0.6       # (recovery beyond this fraction of the step = transient)
    MIN_DUR_FRAC = 0.30     # O3-O1 must be >= this fraction of the window length
    AGREE_FRAC = 0.04       # CNN kept if within max(this*D, AGREE_MIN_S) of the classical edge
    AGREE_MIN_S = 0.015
    ELEC_BASE_MS = 60.0
    SPIKE_VALID_Z = 5.2     # minimum multiscale robust z for a supported spike
    FIRST_BIG_FRAC = 0.6
    SPIKE_PAD_MIN_S = 0.02
    SPIKE_PAD_FRAC = 0.04
    SPIKE_PRE_S = 0.01
    ENTRY_POLARITY = +1     # +1 up, -1 down, 0 either
    EXIT_POLARITY = -1
    SPIKE_AGREE_S = 0.002
    E4_QUIET_MS = 3.0
    E4_QUIET_Z = 2.0
    E4_MAX_S = 0.10


def _rsig(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) + 1e-12 if x.size else 1e-12


def _odd(n):
    n = int(max(1, round(n))); return n if n % 2 else n + 1


class Guard:
    def __init__(self, cfg=None):
        self.c = cfg or GuardConfig()

    # ---------------- optical ----------------
    def optical(self, t, opt, fs, ws, we, cnn, zoom=None, cnn_valid=True):
        """Keep the CNN corners unless they fail a structural check; then re-run the CNN
        zoomed on the tag (it cannot wander to a mid-window glitch from there)."""
        c = self.c; D = we - ws; notes = []
        y = median_filter(opt, _odd(min(c.DESPIKE_LOC_MS / 1e3, 0.1 * D) * fs), mode="nearest")
        zone = float(np.clip(c.ZONE_FRAC * D, c.ZONE_MIN_S, c.ZONE_MAX_S))
        Ls = float(np.clip(c.LEVEL_FRAC * D, c.LEVEL_MIN_S, c.LEVEL_MAX_S))
        P = max(Ls, min(c.PERSIST_S, 0.5 * D))
        inside = (t > ws + 0.2 * D) & (t < we - 0.2 * D); outside = (t < ws) | (t > we)
        pol = 1.0 if (np.median(y[inside]) - np.median(y[outside])) >= 0 else -1.0
        # noise for the reported z: short-scale scatter of the raw trace around a 10 ms median
        resid = opt - median_filter(opt, _odd(0.01 * fs), mode="nearest")
        noise = _rsig(resid[outside]) if outside.sum() > 10 else _rsig(resid)

        ys = median_filter(opt, _odd(0.02 * fs), mode="nearest")   # 20 ms running median for the return test

        def med(a, b):
            m = (t >= a) & (t <= b)
            return float(np.median(y[m])) if m.sum() >= 3 else np.nan

        def check(a, b, sign):
            """edge from a (start) to b (end): short step, persistent step, problems list."""
            g = 0.01
            short = med(b, b + Ls) - med(a - Ls, a)
            persist = min(abs(med(b + g, b + P) - med(a - Ls, a)), abs(med(b, b + Ls) - med(a - P, a - g)))
            probs = []
            if b <= a: probs.append("corners inverted"); return short, persist, probs
            if not np.isfinite(short) or np.sign(short) != sign: probs.append("wrong polarity")
            elif persist < c.REL_STEP * abs(short): probs.append("transient, level does not persist")
            else:
                pre = med(a - Ls, a); post = med(b, b + 0.02)
                m = (t > b) & (t <= b + min(c.RETURN_S, 0.3 * D))
                if m.sum() > 5 and np.isfinite(pre) and np.isfinite(post) and pre != post:
                    rec = (ys[m] - post) / (pre - post)
                    if np.nanmax(rec) > c.RETURN_FRAC: probs.append("transient, signal returns to the old level")
            return short, persist, probs

        res = {}
        for name, tag, sign, ca, cb in [("rise", ws, pol, cnn["O1"], cnn["O2"]),
                                        ("fall", we, -pol, cnn["fall_start"], cnn["O3"])]:
            anchor = ca if name == "rise" else cb
            probs = [] if abs(anchor - tag) <= zone else ["outside tag zone"]
            sh, pe, p2 = check(ca, cb, sign); probs += p2
            src = "cnn"
            if probs and zoom is not None:
                za, zb = zoom(tag, zone, +1 if name == "rise" else -1)
                zsh, zpe, zp = check(za, zb, sign)
                zanchor = za if name == "rise" else zb
                if not zp and abs(zanchor - tag) <= zone and za < zb:
                    ca, cb, sh, pe, src = za, zb, zsh, zpe, "cnn-zoom"
                    notes.append(f"{name}: CNN {probs[0]}, re-located")
                    probs = []
            if not probs and abs(sh) > 3.5*_rsig(opt[outside] - np.median(opt[outside])):
                ra,rb=self._ramp_fit(t,y,tag,ca,cb,sign,D)
                if (ra,rb)!=(ca,cb):
                    rsh,rpe,rp=check(ra,rb,sign)
                    if not rp and abs((ra if name=="rise" else rb)-tag)<=zone:
                        ca,cb,sh,pe,src=ra,rb,rsh,rpe,"cnn-ramp"
            if probs:
                notes.append(f"{name}: {probs[0]}")
            res[name] = dict(a=ca, b=cb, ok=not probs, z=abs(pe) / (noise + 1e-12), src=src)
        O1, O2 = res["rise"]["a"], res["rise"]["b"]; F, O3 = res["fall"]["a"], res["fall"]["b"]
        ok_order = O1 < O2 <= F < O3
        ok_dur = (O3 - O1) >= c.MIN_DUR_FRAC * D
        relocated = "cnn-zoom" in (res["rise"]["src"], res["fall"]["src"])
        # the CNN's own confidence refers to its original picks; a zoomed re-pick that passed the
        # structural checks replaces that verdict (it is still named in the notes for review)
        conf_ok = cnn_valid or relocated
        valid = bool(conf_ok and ok_order and ok_dur and res["rise"]["ok"] and res["fall"]["ok"])
        if not conf_ok: notes.append("CNN low confidence")
        if not ok_order: notes.append("optical order broken")
        if not ok_dur: notes.append(f"duration {O3 - O1:.3f}s < {c.MIN_DUR_FRAC:.0%} of window")
        return dict(O1=O1, O2=O2, fall_start=F, O3=O3, valid=valid, notes=notes,
                    z_rise=res["rise"]["z"], z_fall=res["fall"]["z"],
                    src_rise=res["rise"]["src"], src_fall=res["fall"]["src"])

    def _ramp_fit(self,t,y,tag,a,b,sign,D):
        """Refine longer corners with a local linear-ramp regression."""
        mid=(a+b)/2; span=min(.27,max(.075,.27*D))
        if not np.isfinite(mid) or abs(mid-tag)>max(.08,.25*D): return a,b
        step=max(1,int(round(.004/np.median(np.diff(t)))))
        m=np.flatnonzero((t>=mid-span)&(t<=mid+span))[::step]
        if len(m)<20: return a,b
        x=t[m]-mid; v=sign*y[m]; v=v-v.mean(); u=x-x.mean(); u=u/np.linalg.norm(u); v=v-u*np.dot(u,v)
        radius=min(.10,.13*D); centers=np.arange(-radius,radius+.002,.004)
        widths=np.unique(np.r_[.004,.008,.012,.02,.03,.045,.06,.08,.10,.12,.15,.18,.22,.26,b-a]); widths=widths[(widths>0)&(widths<=min(.30,.35*D,span*1.25))]
        if not len(widths): return a,b
        C,W=np.meshgrid(centers,widths); C=C.ravel(); W=W.ravel()
        R=np.clip((x[None,:]-C[:,None])/W[:,None]+.5,0,1); R-=R.mean(axis=1,keepdims=True); R-=np.sum(R*u,axis=1)[:,None]*u
        norm=np.sum(R*R,axis=1); dot=np.sum(R*v,axis=1); score=np.maximum(dot,0)**2/np.maximum(norm,1e-10); score*=1-.08*(C/max(.03,radius))**2
        k=int(np.argmax(score)); old=np.clip((x-(a-mid))/max(b-a,.001),0,1); old-=old.mean(); old-=u*np.dot(u,old)
        oldscore=max(0,np.dot(old,v))**2/max(np.dot(old,old),1e-10)
        if W[k]>=.065 and score[k]>oldscore*1.025 and score[k]>.18*np.dot(v,v): return mid+C[k]-W[k]/2,mid+C[k]+W[k]/2
        return a,b

    # ---------------- electrical ----------------
    def _spike(self,t,r,fs,lo,hi,pol,first_big,cnn_t):
        """Require multi-scale signal evidence; prefer CNN near supported peaks."""
        m=np.flatnonzero((t>=lo)&(t<=hi)); candidates=[]
        if len(m)<3: return None,0.,1
        for width in (.00045,.001,.002,.0035):
            sm=gaussian_filter1d(r,max(.5,width*fs),mode="nearest"); sig=_rsig(sm)
            for p in ([pol] if pol else [1,-1]):
                v=p*sm[m]/sig; pk,_=find_peaks(v,distance=max(1,int(.003*fs)))
                for j in pk:
                    z=float(v[j]); k=m[j]; dist=abs(t[k]-cnn_t) if np.isfinite(cnn_t) else 0.
                    candidates.append((z*(.82+.18*np.exp(-.5*(dist/.010)**2)),z,k,p))
        if not candidates: return None,0.,1
        score,z,k,p=max(candidates,key=lambda q:q[0])
        if first_big:
            early=[q for q in candidates if q[1]>=max(self.c.SPIKE_VALID_Z,first_big*z) and q[2]<k-int(.004*fs)]
            if early:
                j=min(q[2] for q in early); score,z,k,p=max((q for q in early if q[2]<=j+int(.003*fs)),key=lambda q:q[0])
        sm=gaussian_filter1d(r,max(.5,.00035*fs),mode="nearest")
        local=np.arange(max(m[0],k-int(.007*fs)),min(m[-1]+1,k+int(.007*fs)+1))
        k=int(local[np.argmax(p*sm[local])]); tc=float(t[k])
        if np.isfinite(cnn_t) and lo<=cnn_t<=hi and abs(cnn_t-tc)<=.007 and p*np.interp(cnn_t,t,sm)>=.45*p*sm[k] and (p*sm[k]/_rsig(sm)<6 or abs(cnn_t-tc)<.001): tc=float(cnn_t)
        return tc,z,p

    def _pulse_boundary(self,t,r,peak,pol,side,fs):
        """Fit a local half-pulse to estimate independent onset or recovery."""
        if peak is None or not np.isfinite(peak): return np.nan
        span=.045 if side<0 else .075
        m=np.flatnonzero((side*(t-peak)>=0)&(side*(t-peak)<=span))
        if len(m)<5: return np.nan
        sm=gaussian_filter1d(r,max(.5,.0007*fs),mode="nearest")
        x=side*(t[m]-peak); y=pol*sm[m]; widths=np.arange(.0015,min(span*.85,.060)+.0001,.0005)
        Q=np.clip(1-x[None,:]/widths[:,None],0,1)
        H=np.concatenate([np.sin(np.pi/2*Q)**2,Q,Q**2],axis=0)
        H-=H.mean(axis=1,keepdims=True); yy=y-y.mean()
        dot=np.sum(H*yy,axis=1); norm=np.sum(H*H,axis=1)
        scores=np.maximum(dot,0)**2/np.maximum(norm,1e-12)
        j=int(np.argmax(scores)); return float(peak+side*widths[j%len(widths)])

    def electrical(self,t,elec,fs,op,cnn_el,D):
        c=self.c; notes=[]
        base=median_filter(elec,_odd(c.ELEC_BASE_MS/1e3*fs),mode="nearest"); r=elec-base
        pad=max(c.SPIKE_PAD_MIN_S,c.SPIKE_PAD_FRAC*D)
        e2,z2,p2=self._spike(t,r,fs,op["O1"]-max(.025,c.SPIKE_PRE_S),op["O2"]+pad,c.ENTRY_POLARITY,c.FIRST_BIG_FRAC,cnn_el["E2"])
        e3,z3,p3=self._spike(t,r,fs,op["fall_start"]-pad,op["O3"]+max(.045,pad),c.EXIT_POLARITY,0,cnn_el["E3"])
        threshold=c.SPIKE_VALID_Z
        ve=bool(op["valid"] and e2 is not None and z2>=threshold)
        vx=bool(op["valid"] and e3 is not None and z3>=threshold and (e2 is None or e3>e2))
        e1=self._pulse_boundary(t,r,e2,p2,-1,fs); e4=self._pulse_boundary(t,r,e3,p3,+1,fs)
        ve=ve and np.isfinite(e1); vx=vx and np.isfinite(e4)
        if not ve: notes.append(f"entry uncertain (multiscale z={z2:.1f})")
        if not vx: notes.append(f"exit uncertain (multiscale z={z3:.1f})")
        return dict(E1=e1,E2=e2 if e2 is not None else np.nan,E3=e3 if e3 is not None else np.nan,E4=e4,valid_entry=bool(ve),valid_exit=bool(vx),z_entry=z2,z_exit=z3,notes=notes)

    def run(self, t, opt, elec, fs, ws, we, cnn_op, cnn_el):
        op = self.optical(t, opt, fs, ws, we, cnn_op)
        el = self.electrical(t, elec, fs, op, cnn_el, we - ws)
        return op, el


class GuardedDetector:
    """CNN first, then the guard: structural checks on the optical corners (re-running the CNN
    zoomed on the tag when they fail), electrical CNN re-run on the corrected optical landmarks,
    and spike-vs-noise checks that decide entry/exit validity."""
    def __init__(self, path=None, cfg=None):
        self.nd = NeuralDetector(path); self.g = Guard(cfg)

    def _zoom(self, t, opt, ws, we):
        def zoom(tag, zone, role):
            Dz = float(np.clip(zone / 0.43, 0.1, we - ws))
            x, grid = patch(t, opt, tag, Dz, 'opt', role)
            v, _, _ = decode(self.nd.opt, x, grid)
            return (v[0], v[1]) if role > 0 else (v[1], v[0])
        return zoom

    def _cnn_elec(self, t, elec, D, op):
        a, _, _ = decode(self.nd.elec, *patch(t, elec, (op['O1'] + op['O2']) / 2, D, 'elec', 1))
        b, _, _ = decode(self.nd.elec, *patch(t, elec, (op['fall_start'] + op['O3']) / 2, D, 'elec', -1))
        return dict(E2=a[0], E3=b[0], E4=b[1])

    def detect_all(self, t, opt, elec, fs, ws, we):
        cop, _ = self.nd.detect_all(t, opt, elec, fs, ws, we)
        op = self.g.optical(t, opt, fs, ws, we, cop, self._zoom(t, opt, ws, we), cnn_valid=cop['valid'])
        el = self.g.electrical(t, elec, fs, op, self._cnn_elec(t, elec, we - ws, op), we - ws)
        return op, el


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
        _DETECTOR = GuardedDetector()
    return make_row(t,elec,opt,ref,fs,ws,we,_DETECTOR.detect_all,'cnn+guard')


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
            n_weak = int((df_out["QC_status"] == "review_required").sum())
            print(f"[write] {os.path.basename(out_xlsx)}  ({len(df_out)} rows, {n_weak} flagged review_required)  ->  {out_xlsx}")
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
    _DETECTOR = GuardedDetector(model_path)
    if args.npz:
        print(json.dumps(run_landmarks_on_npz(args.npz), indent=2, default=_json_default))
    else:
        main()