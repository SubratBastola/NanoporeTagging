"""Fix: rule-based guesses of an event's landmarks (0.1.31; O2, E2, E3 0.1.33; O1, O3, E2 0.1.36; E1, E3, E4 0.1.38).

The QC editor's Fix buttons call fix(): the points move as if dragged (nothing is saved; Save keeps them,
Revert undoes them). The Fix job (jobs.job_fix) does the same for every event of a set and saves the result
as a new set: "Guess traps without NN" (from each event's window only) or "Fix traps" (from its points).
The guesses are made on the signal the editor shows (the display store: the Tagger-filtered 10 kHz signal),
so what you see is what was measured.

Parts (guess(part=...)): optical (O1-O3 from the window), electrical (E1-E4 from the event's O1 and O3),
all (optical, then electrical), o2 (O2 between the event's O1 and O3), o2+electrical (O2 and E1-E4 from
the event's O1 and O3, which are kept).

0.1.33: tuned on 685 events jake corrected in QC (2026_10_21 B3S6-D1 10fM Taysha BDS 027, export-snippets
of set 46). His O2 is the highest point of the optical signal between O1 and O3 (the NN puts it at the end
of the rise); his E3 is the largest electrical excursion just before O3, and his E2 comes after O1. The old
rules (O2 at the start of the plateau, E3 around the start of the fall) agreed with him on 12 % of O2s and
E3s within 25 ms; the new ones on 44-59 % (O2) and 61 % (E3) given his O1 and O3.

Optical (O1, O2, O3; R1-R3 share their times), 0.1.36. A trap raises the optical signal: rise, plateau,
fall. Tuned on the O1s and O3s jake placed himself (the ones he moved in QC), half of them held out.
  1. The window is someone's guess: the trap is looked for inside it, give or take WINDOW_SLACK_S (50 ms).
  2. The optical signal at OPT_RATE (200 Hz, block means), with a running median of EDGE_MEDIAN_S (25 ms).
     Levels: top = the TOP_PCT (90th) percentile inside the searched range; before / after = the 20th
     percentile of its first / last END_FRAC (1/12).
  3. The trap's edges are the outermost crossings of EDGE_LEVEL (30 %) of the way from the level before
     (after) to the top: the first point that gets there from the start, the last one from the end. So a
     dip or a partial drop in the middle of the trap is never taken for its end.
  4. O1 = the foot of the rise, often a small dip just before it: in the LOW_S (30 ms) before the rise's
     crossing, the last point within LOW_NOISE (3) noise units or LOW_FRAC (5 %) of the step of the lowest
     one (the lowest itself would be a random noise dip on a clean step). O3 = the bottom of the fall,
     however slowly it falls: the same in the LOW_S after the fall's crossing, the first such point.
     O2 = the highest point of the optical signal (5 ms running mean) between O1 and O3 (0.1.33).
  Held out (the half of the events not used for tuning, the O1s / O3s jake placed himself): within
  25 / 50 / 100 / 300 ms, O1 47 / 58 / 72 / 90 %, O3 52 / 69 / 78 / 92 % (NN2 38 / 55 / 69 / 88 and
  44 / 66 / 72 / 89; Fix 0.1.34 39 / 58 / 69 / 88 and 36 / 54 / 65 / 87). Up to 0.1.35: a fit of three flat
  levels and walks back to them.

Electrical (E1-E4), from O1 (entry) and O3 (exit):
  E2 = the most prominent upward peak (E2_SMOOTH_S running mean) from E2_BEFORE_S (50 ms) before O1 to
       E2_AFTER_S (200 ms) after it: the entry spike (0.1.36; jake's E2 is above his E1 in 64 % of his
       events, and upward peaks matched him best: 46 % of the E2s he placed himself within 25 ms, held out,
       against 22 % for the largest excursion of either sign from O1 to 150 ms after it, 0.1.33-0.1.35).
  E3 = the exit spike: the most prominent peak, up or down, from E3_BEFORE_S (100 ms) before O3 to E3_AFTER_S
       (250 ms) after it, its prominence divided by (1 + distance from O3 / E3_NEAR_S (100 ms)) so peaks near
       O3 win (0.1.38; up to 0.1.37 the largest excursion in the 40 ms before O3, which could put E3 and E4
       a few ms apart).
  E1 / E4 = the electrical background: from 100 to 400 ms (BASE_GAP_S) before E2 / after E3, which may be
       outside the window, the point of a 10 ms running mean closest to its median there (0.1.38; up to
       0.1.37 right next to the spike).
  Both spikes are also given in units of how much the level they are measured from varies (1.4826 x MAD
  of the 300 ms used for E1's / E4's median): the largest wiggle of a range with no spike is around 2-4 of
  these units, a clear spike is well above.

Fix electrical (and o2, o2+electrical) use O1 and O3 as they are now; when O1 and O3 are not both placed,
they use the optical guesses.
"""
import math

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

FS1 = 1000.0                 # working rate for the optical channel and for medians
OPT_SMOOTH_S = 0.015         # running median on the optical channel
NOISE_WIN_S = 0.051          # noise = MAD around a running median this long
MARGIN_MIN_S, MARGIN_FRAC = 0.3, 0.25    # (region(): how much signal export-snippets and fix() read)
WINDOW_SLACK_S = 0.05        # 0.1.36 optical: the trap is inside the window, give or take this
OPT_RATE = 200.0             # ... found at this rate (block means)
EDGE_MEDIAN_S = 0.025        # ... after a running median this long
TOP_PCT = 90                 # top level: this percentile inside the searched range
END_FRAC = 1.0 / 12          # level before / after: 20th percentile of this share at each end
EDGE_LEVEL = 0.30            # the edges: outermost crossings of this share of the way up
LOW_S = 0.030                # O1 / O3: the lowest point this long before / after the crossing
LOW_SMOOTH_S = 0.0           # ... of a running mean this long (none)
LOW_NOISE = 3.0              # ... or the nearest point within this many noise units of it
LOW_FRAC = 0.05              # ... or within this share of the trap's step, whichever is more
EDGE_S = 0.300               # (0.1.34-0.1.35) O1/O3 within this of the window's edges
EDGE_FRAC = 0.30             # (0.1.34-0.1.35)
LEVEL_NEAR_S, LEVEL_FAR_S = 0.15, 0.5     # level before the trap: median of this range before the rise
POST_NEAR_S, POST_FAR_S = 0.25, 0.6       # level after: this range after the fall (falls settle slowly)
STAY_S = 0.03                             # O3: settled for this long
TOL_SIGMA, TOL_FRAC = 2.5, 0.10     # O1 and the start of the fall
TOL_FRAC_IN = 0.05                     # O2 and O3: at the plateau / settled after the fall
MIN_SEG_S = 0.02
SPIKE_S = 0.100              # (up to 0.1.32) spike search +- around the optical edge
E2_BEFORE_S = 0.050          # E2: the most prominent upward peak from this long before O1 ...
E2_AFTER_S = 0.200           # ... to this long after it (0.1.36; 0.0 and 0.150 before)
E2_SMOOTH_S = 0.0025         # ... of a running mean this long
E2_SIGN = 1                  # ... upward (-1: downward)
E3_BEFORE_S = 0.100          # E3: the most prominent peak, up or down, from this long before O3 ...
E3_AFTER_S = 0.250           # ... to this long after it (0.1.38; 0.040 and 0 before) ...
E3_NEAR_S = 0.100            # ... its prominence divided by (1 + distance from O3 / this)
BASE_GAP_S = (0.100, 0.400)  # E1: this far before E2, E4: this far after E3 (0.1.38) ...
BASE_SMOOTH_S = 0.010        # ... at the point of a running mean this long closest to the median there
PEAK_SMOOTH_S = 0.005        # O2: running mean before taking the highest point
BASE_S = 0.300               # median level before / after a spike
ELEC_SMOOTH_S = 0.002        # light running mean on the electrical channel
MAX_SPAN_S = 120.0
WEAK_SPIKE = 5.0             # below this many units a spike is called weak

PARTS = ("optical", "electrical", "all", "o2", "o2+electrical")
OPT_F = ("event_start", "event_plateau", "event_end")
ELEC_F = ("entry_base_t", "entry_peak_t", "exit_peak_t", "exit_base_t")


class FixError(ValueError):
    pass


def _finite(y):
    y = np.asarray(y, dtype=float)
    bad = ~np.isfinite(y)
    if bad.all():
        raise FixError("no signal here")
    if bad.any():
        i = np.arange(len(y))
        y = y.copy()
        y[bad] = np.interp(i[bad], i[~bad], y[~bad])
    return y


def _block(t, y, k):
    k = max(1, int(k))
    n = len(y) // k * k
    if n == 0:
        return np.asarray(t[:1], float), np.asarray(y[:1], float)
    return t[:n].reshape(-1, k).mean(1), y[:n].reshape(-1, k).mean(1)


def _sigma(y, fs):
    w = max(3, int(round(NOISE_WIN_S * fs)) | 1)
    r = y - median_filter(y, size=w, mode="nearest")
    s = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    return s if s > 0 else max(1e-12, float(np.std(r)))


def _spread(t, y, a, b, fallback):
    """1.4826 x MAD of y between a and b: how much the level a spike is measured from varies."""
    m = (t >= a) & (t <= b)
    if m.sum() < 5:
        return fallback
    v = y[m]
    s = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    return s if s > 0 else fallback


def _med(t, y, a, b, fallback=None):
    m = (t >= a) & (t <= b)
    if m.sum() < 5:
        return fallback if fallback is not None else float(np.median(y))
    return float(np.median(y[m]))


def _box(tz, z, lo_t, hi_t, fall_lo=-math.inf, fall_hi=math.inf):
    """Three flat levels (before, trap, after), the trap above both; the rise between lo_t and hi_t, the
    fall between fall_lo and fall_hi. Returns (rise index, fall index) into z (first sample of the trap,
    first sample after it)."""
    N = len(z)
    dt = tz[1] - tz[0] if N > 1 else 1.0
    mn = max(2, int(round(MIN_SEG_S / dt)))
    c1 = np.concatenate([[0.0], np.cumsum(z)])
    c2 = np.concatenate([[0.0], np.cumsum(z * z)])
    best, bi, bj = math.inf, None, None
    for i in range(mn, N - 2 * mn + 1):
        if tz[i] < lo_t or tz[i] > hi_t:
            continue
        j = np.arange(i + mn, N - mn + 1)
        j = j[(tz[np.minimum(j, N - 1)] >= fall_lo) & (tz[np.minimum(j, N - 1)] <= fall_hi)]
        if not j.size:
            continue
        s_pre, q_pre = c1[i], c2[i]
        e_pre = q_pre - s_pre * s_pre / i
        s_mid, q_mid, l_mid = c1[j] - c1[i], c2[j] - c2[i], j - i
        s_post, q_post, l_post = c1[N] - c1[j], c2[N] - c2[j], N - j
        sse = e_pre + (q_mid - s_mid ** 2 / l_mid) + (q_post - s_post ** 2 / l_post)
        mid = s_mid / l_mid
        ok = (mid > s_pre / i) & (mid > s_post / l_post)
        if not ok.any():
            continue
        sse = np.where(ok, sse, math.inf)
        k = int(np.argmin(sse))
        if sse[k] < best:
            best, bi, bj = float(sse[k]), i, int(j[k])
    if bi is None:
        raise FixError("no optical trap here (no rise followed by a fall)")
    return bi, bj


def _steepest(tz, z, r0, r1, f0, f1, h_s=0.02):
    """(rise index, fall index): the steepest rise between r0 and r1 and the steepest fall between f0 and f1
    (change over h_s on each side), the fall after the rise."""
    dt = tz[1] - tz[0] if len(tz) > 1 else 1.0
    h = max(1, int(round(h_s / dt)))
    if len(z) < 2 * h + 3:
        raise FixError("too little signal around the window")
    d = np.full(len(z), np.nan)
    d[h:-h] = z[2 * h:] - z[:-2 * h]
    r = np.nonzero((tz >= r0) & (tz <= r1) & np.isfinite(d))[0]
    if not r.size:
        raise FixError("no optical rise near the window's start")
    i = int(r[np.nanargmax(d[r])])
    f = np.nonzero((tz >= f0) & (tz <= f1) & np.isfinite(d) & (np.arange(len(z)) > i))[0]
    if not f.size:
        raise FixError("no optical fall near the window's end")
    return i, int(f[np.nanargmin(d[f])])


def _smooth_opt(t, opt, fs):
    t1, y1 = _block(t, _finite(opt), round(fs / FS1))
    w = max(3, int(round(OPT_SMOOTH_S * FS1)) | 1)
    return t1, median_filter(y1, size=w, mode="nearest")


def optical(t, opt, fs, a, b):
    """{'event_start','event_plateau','event_end','fall_start'} and notes, from the window [a, b] (0.1.36)."""
    t = np.asarray(t, dtype=float)
    y = _finite(np.asarray(opt, dtype=float))
    tz, z0 = _block(t, y, max(1, int(round(fs / OPT_RATE))))
    rate = 1.0 / (tz[1] - tz[0]) if len(tz) > 1 else OPT_RATE
    n_med = max(1, int(round(EDGE_MEDIAN_S * rate))) | 1
    z = median_filter(z0, size=n_med, mode="nearest") if n_med > 1 else z0
    n_low = max(1, int(round(LOW_SMOOTH_S * rate)))
    zl = uniform_filter1d(z0, n_low) if n_low > 1 else z0
    sel = np.nonzero((tz >= a - WINDOW_SLACK_S) & (tz <= b + WINDOW_SLACK_S))[0]
    if sel.size < 10:
        raise FixError("too little signal in the window")
    zz = z[sel]
    top = float(np.percentile(zz, TOP_PCT))
    e = max(3, int(len(zz) * END_FRAC))
    pre, post = float(np.percentile(zz[:e], 20)), float(np.percentile(zz[-e:], 20))
    up = np.nonzero(zz >= pre + EDGE_LEVEL * (top - pre))[0]
    dn = np.nonzero(zz >= post + EDGE_LEVEL * (top - post))[0]
    if not up.size or not dn.size or sel[dn[-1]] <= sel[up[0]] or top <= max(pre, post):
        raise FixError("no optical trap here (no rise followed by a fall in the window)")
    tr, tf = float(tz[sel[up[0]]]), float(tz[sel[dn[-1]]])
    # the low point nearest the edge: of the points within LOW_NOISE x noise of the lowest, the last one
    # before the rise / the first one after the fall (on a clean step the lowest point is just noise)
    tol = max(LOW_NOISE * _sigma(z0, rate) if len(z0) > 3 else 0.0, LOW_FRAC * (top - min(pre, post)))
    m = np.nonzero((tz >= tr - LOW_S) & (tz <= tr))[0]
    o1 = float(tz[m[zl[m] <= zl[m].min() + tol][-1]]) if m.size else tr
    m = np.nonzero((tz >= tf) & (tz <= tf + LOW_S))[0]
    o3 = float(tz[m[zl[m] <= zl[m].min() + tol][0]]) if m.size else tf
    if o3 <= o1:
        o3 = max(o1 + 2e-3, tf)
    notes = {"opt_step": top - pre, "opt_noise": _sigma(z0, rate) if len(z0) > 3 else 0.0}
    return {"event_start": o1, "event_plateau": plateau(t, opt, fs, o1, o3), "event_end": o3,
            "fall_start": tf}, notes


def plateau(t, opt, fs, o1, o3):
    """O2: the highest point of the optical signal (PEAK_SMOOTH_S running mean) between O1 and O3."""
    t = np.asarray(t, dtype=float)
    m = (t >= o1) & (t <= o3)
    if m.sum() < 2:
        return float((o1 + o3) / 2)
    y = _finite(np.asarray(opt, dtype=float)[m])
    w = max(1, int(round(PEAK_SMOOTH_S * fs)))
    if w > 1 and len(y) > w:
        y = np.convolve(y, np.ones(w) / w, mode="same")
        k = w // 2                      # the running mean is biased toward the ends; don't pick those
        y[:k] = y[k]
        y[-k:] = y[-k - 1]
    return float(t[m][int(np.argmax(y))])


def fall_start(t, opt, fs, o2, o3):
    """The start of the optical fall that ends at O3 (for Fix electrical with the optical points as they are)."""
    t1, s = _smooth_opt(t, opt, fs)
    sig = _sigma(s, FS1)
    lo, hi = o2, o3 + 0.05
    sel = (t1 >= lo) & (t1 <= hi)
    if sel.sum() < 6:
        return o3
    ts, ss = t1[sel], s[sel]
    c = np.concatenate([[0.0], np.cumsum(ss)])
    n = len(ss)
    k = np.arange(2, n - 1)
    drop = c[k] / k - (c[n] - c[k]) / (n - k)            # mean before - mean after the split
    kk = int(k[np.argmax(drop)]) if k.size else n // 2
    tf = float(ts[kk])
    p_late = _med(t1, s, max(o2, tf - 0.3), tf - 0.01)
    post = _med(t1, s, o3, o3 + 0.3)
    tol = max(TOL_SIGMA * sig, TOL_FRAC * abs(p_late - post))
    idx = np.nonzero((t1 <= tf) & (t1 >= o2) & (s >= p_late - tol))[0]
    return float(t1[idx[-1]]) if idx.size else tf


def electrical(t, elec, fs, entry_at, exit_at):
    """E1-E4 from O1 (entry_at) and O3 (exit_at), and the spikes in noise units."""
    y = _finite(elec)
    w = max(1, int(round(ELEC_SMOOTH_S * fs)))
    e = np.convolve(y, np.ones(w) / w, mode="same") if w > 1 else y
    t1, e1 = _block(t, e, round(fs / FS1))
    sig = _sigma(e1, FS1)
    gap = 1.0 / fs

    # entry from O1 to E2_AFTER_S after it, exit in the E3_BEFORE_S before O3; the entry range ends at the
    # middle of the trap at the latest, so the two don't overlap
    s0, s1 = entry_at - E2_BEFORE_S, entry_at + E2_AFTER_S
    x0, x1 = exit_at - E3_BEFORE_S, exit_at + E3_AFTER_S
    mid = (entry_at + exit_at) / 2
    if s1 > mid:
        s1 = max(mid, s0 + 2 * gap)
    base_in = _med(t, e, s0 - BASE_S, s0)
    m = (t >= s0) & (t <= s1)
    if m.sum() < 2:
        raise FixError("no electrical signal around the optical entry")
    idx = np.nonzero(m)[0]
    w2 = max(1, int(round(E2_SMOOTH_S * fs)))
    e2 = uniform_filter1d(y, w2) if w2 > 1 else y
    seg = E2_SIGN * e2[idx]
    pk, pr = find_peaks(seg, prominence=0)
    i2 = int(idx[pk[np.argmax(pr["prominences"])]]) if pk.size else int(idx[np.argmax(seg)])
    # E1 / E4 (0.1.38): the background level, BASE_GAP_S before E2 / after E3 (it may be outside the window):
    # of a BASE_SMOOTH_S running mean there, the point closest to its median (nearest the spike on ties)
    wb = max(1, int(round(BASE_SMOOTH_S * fs)))
    eb = uniform_filter1d(y, wb) if wb > 1 else y

    def base_point(lo, hi, near_t):
        c = np.nonzero((t >= lo) & (t <= hi))[0]
        if not c.size:              # the signal read ends before that range: the nearest stretch there is
            c = np.nonzero((t < near_t - 0.01) if hi < near_t else (t > near_t + 0.01))[0]
            c = c[-int(0.3 * fs):] if hi < near_t else c[:int(0.3 * fs)]
        if not c.size:
            return None, None
        med = float(np.median(eb[c]))
        score = np.abs(eb[c] - med) + 1e-9 * np.abs(t[c] - near_t)
        return int(c[np.argmin(score)]), med

    g0, g1 = BASE_GAP_S
    i1, med_in = base_point(t[i2] - g1, t[i2] - g0, t[i2])
    if i1 is None:
        raise FixError("no electrical signal before the entry spike")
    sd_in = _spread(t, e, t[i2] - g1, t[i2] - g0, sig)

    # E3: the most prominent peak, up or down, from E3_BEFORE_S before O3 to E3_AFTER_S after it, preferring
    # peaks near O3 (and after E2)
    x0 = max(x0, t[i2] + 0.005)
    x1 = max(x1, x0 + 0.002)
    m = (t >= x0) & (t <= x1)
    if m.sum() < 3:
        raise FixError("no electrical signal around the optical exit")
    idx = np.nonzero(m)[0]
    best = None
    for sg in (1.0, -1.0):
        pk, pr = find_peaks(sg * e2[idx], prominence=0)
        if not pk.size:
            continue
        w = pr["prominences"] / (1.0 + np.abs(t[idx[pk]] - exit_at) / E3_NEAR_S)
        q = int(np.argmax(w))
        if best is None or w[q] > best[0]:
            best = (w[q], int(idx[pk[q]]))
    i3 = best[1] if best else int(idx[np.argmax(np.abs(e2[idx] - np.median(e2[idx])))])
    i4, med_out = base_point(t[i3] + g0, t[i3] + g1, t[i3])
    if i4 is None:
        raise FixError("no electrical signal after the exit spike")
    sd_out = _spread(t, e, t[i3] + g0, t[i3] + g1, sig)

    out = {"entry_base_t": float(t[i1]), "entry_peak_t": float(t[i2]),
           "exit_peak_t": float(t[i3]), "exit_base_t": float(t[i4])}
    notes = {"entry_spike": float(y[i2] - y[i1]), "exit_spike": float(y[i3] - y[i4]), "elec_noise": sig,
             "entry_snr": float((y[i2] - y[i1]) / sd_in), "exit_snr": float((y[i3] - y[i4]) / sd_out)}
    return out, notes


def guess(t, opt, elec, fs, a, b, part="all", times=None):
    """The landmark times Fix proposes. part: one of PARTS (see the top of this file). times: the event's
    current times (electrical, o2 and o2+electrical use its O1 and O3).
    Returns {'times': {field: t}, 'notes': {...}, 'text': str}."""
    if part not in PARTS:
        raise FixError("part must be one of " + ", ".join(PARTS))
    times = times or {}
    t = np.asarray(t, dtype=float)
    out, notes, said = {}, {}, []
    have_opt = (_ok(times.get("event_start")) and _ok(times.get("event_end"))
                and float(times["event_start"]) < float(times["event_end"]))
    if part in ("optical", "all") or not have_opt:
        g, n_ = optical(t, opt, fs, a, b)
        notes.update(n_)
        if part in ("optical", "all"):
            out.update({f: g[f] for f in OPT_F})
        else:
            said.append("O1 and O3 are not both placed, so their guesses were used")
            if part in ("o2", "o2+electrical"):
                out.update({f: g[f] for f in OPT_F})
        entry_at, exit_at = g["event_start"], g["event_end"]
        notes["fall_start"] = g["fall_start"]
    else:
        entry_at, exit_at = float(times["event_start"]), float(times["event_end"])
        if part in ("o2", "o2+electrical"):
            out["event_plateau"] = plateau(t, opt, fs, entry_at, exit_at)
    if part in ("electrical", "all", "o2+electrical"):
        g, n_ = electrical(t, elec, fs, entry_at, exit_at)
        out.update(g)
        notes.update(n_)
        for k, lab in (("entry_snr", "entry"), ("exit_snr", "exit")):
            v = abs(notes[k])
            said.append(f"{lab} spike {v:.1f}× noise" + (" (weak)" if v < WEAK_SPIKE else ""))
    out = {k: round(float(v), 5) for k, v in out.items()}
    return {"times": out, "notes": {k: float(v) for k, v in notes.items()}, "text": "; ".join(said)}


def _ok(v):
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------ Guess windows (0.1.40)
# For recordings without event windows: the traps found in a recording's optical signal, as windows.
# A trap is a sharp rise followed by a sharp fall with the level between them above the level on both
# sides. "Sharp" = the change over WIN_EDGE_S of the optical signal (WIN_RATE, running median
# WIN_MEDIAN_S) is at least WIN_EDGE_K times its typical size in the recording (1.4826 x MAD).
WIN_RATE = 200.0             # working rate (block means)
WIN_MEDIAN_S = 0.025         # running median before measuring changes
WIN_EDGE_S = 0.050           # a rise / fall: the change over this long
WIN_EDGE_K = 3.0             # ... at least this many times the typical change
WIN_MIN_S, WIN_MAX_S = 0.15, 10.0     # trap length (rise to fall)
WIN_LEVEL_S = 0.30           # levels before / after: median of this long next to the edges
WIN_LEVEL_FRAC = 0.35        # the trap is above both sides by this share of the smaller edge
WIN_MERGE_S = 0.40           # traps this close are one (a dip in a plateau)
WIN_PAD_S = 0.060            # window = rise - pad .. end of the fall + pad


def guess_windows(t, opt, fs):
    """[(window_start, window_end, rise_z, fall_z)] of the traps in a stretch of optical signal (whole
    recordings: t, opt at any rate >= WIN_RATE)."""
    t = np.asarray(t, dtype=float)
    y = _finite(np.asarray(opt, dtype=float))
    tz, z0 = _block(t, y, max(1, int(round(fs / WIN_RATE))))
    if len(tz) < 50:
        return []
    rate = 1.0 / (tz[1] - tz[0])
    nm = max(1, int(round(WIN_MEDIAN_S * rate))) | 1
    z = median_filter(z0, size=nm, mode="nearest") if nm > 1 else z0
    L = max(1, int(round(WIN_EDGE_S * rate)))
    d = np.zeros_like(z)
    d[:-L] = z[L:] - z[:-L]                       # d[i]: the change from i to i + L
    sd = 1.4826 * float(np.median(np.abs(d[:-L] - np.median(d[:-L]))))
    if not sd > 0:
        return []
    thr = WIN_EDGE_K * sd
    sup = max(1, int(round(0.1 * rate)))

    def peaks(x):                                 # local maxima above thr, at least 100 ms apart
        pk, _ = find_peaks(x, height=thr, distance=sup)
        return pk
    rises, falls = peaks(d), peaks(-d)
    nlev = max(3, int(round(WIN_LEVEL_S * rate)))
    out, last_end, fi = [], -np.inf, 0
    for r in rises:
        if tz[r] <= last_end:
            continue
        pre = float(np.median(z[max(0, r - nlev):r + 1]))
        while fi < len(falls) and falls[fi] <= r:
            fi += 1
        for f in falls[fi:]:
            dur = tz[f] - tz[r]
            if dur < WIN_MIN_S:
                continue
            if dur > WIN_MAX_S:
                break
            post = float(np.median(z[f + L:f + L + nlev])) if f + L < len(z) else z[-1]
            mid = float(np.median(z[r + L:f + 1])) if f + 1 > r + L else z[r + L]
            need = WIN_LEVEL_FRAC * min(d[r], -d[f])
            if mid - pre >= need and mid - post >= need:
                out.append([float(tz[r]), float(tz[min(len(tz) - 1, f + L)]), float(d[r] / sd), float(-d[f] / sd)])
                last_end = tz[f]
                break
    merged = []
    for w in out:                                 # a dip inside a plateau: one trap
        if merged and w[0] - merged[-1][1] <= WIN_MERGE_S:
            merged[-1][1] = w[1]
            merged[-1][3] = w[3]
        else:
            merged.append(w)
    t_lo, t_hi = float(t[0]), float(t[-1])
    return [(max(t_lo, a - WIN_PAD_S), min(t_hi, b + WIN_PAD_S), rz, fz) for a, b, rz, fz in merged]


def region(cur, duration):
    """(a, b, t0, t1): the window Fix searches (the event's window, or the span of its points) and the stretch
    of signal it reads for that (export-snippets saves the same stretch)."""
    a, b = cur.get("window_start"), cur.get("window_end")
    if a is None or b is None or not b > a:
        ts = [cur[f] for f in OPT_F + ELEC_F if cur.get(f) is not None]
        if len(ts) < 2 or max(ts) <= min(ts):
            raise FixError("the event has no window")
        a, b = min(ts), max(ts)
    if b - a > MAX_SPAN_S:
        raise FixError(f"the window is longer than {MAX_SPAN_S:.0f} s")
    m = max(MARGIN_MIN_S, MARGIN_FRAC * (b - a))
    pad = m + max(LEVEL_FAR_S, POST_FAR_S) + SPIKE_S + BASE_S + 0.05
    return a, b, max(0.0, a - pad), min(float(duration), b + pad)


def params():
    """Fix's settings (export-snippets records them with its guesses)."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items()
            if k.isupper() and (isinstance(v, (int, float)) or
                                (isinstance(v, tuple) and all(isinstance(x, (int, float)) for x in v)))}


def fix(e, part, times=None):
    """fix() for an event in the database: reads the display signal around it."""
    from . import qc, store
    rec = qc._rec(e["recording_id"])
    if not rec or rec["status"] != "ready" or not rec["zarr_path"]:
        raise FixError("the recording is not ready")
    if rec["role_opt"] is None or rec["role_elec"] is None:
        raise FixError("the recording has no optical or electrical channel")
    cur = {f: qc._num(e.get(f)) for f in qc.MOVABLE}
    for f, v in (times or {}).items():
        if f in cur and qc._num(v) is not None:
            cur[f] = qc._num(v)
    a, b, t0, t1 = region(cur, float(rec["duration"]))
    attrs = store.group_attrs(rec["zarr_path"])
    fs, n = float(rec["display_fs"]), int(rec["display_n"])
    budget = int((t1 - t0) * fs) + 10
    rd = lambda ch: store.read_window(rec["zarr_path"], int(ch), t0, t1, fs, n, attrs.get("levels", []),
                                      attrs.get("pyramid_factor", 10), budget=budget)
    x, opt, _ = rd(rec["role_opt"])
    _, elec, _ = rd(rec["role_elec"])
    r = guess(np.asarray(x, float), opt, elec, fs, a, b, part, cur)
    lo, hi = 0.0, float(rec["duration"])
    r["times"] = {k: min(max(v, lo), hi) for k, v in r["times"].items()}
    return r
