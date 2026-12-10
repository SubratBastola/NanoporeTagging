"""Fix: rule-based guesses of an event's landmarks (0.1.31; O2 and E2/E3 rules changed in 0.1.33).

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

Optical (O1, O2, O3; R1-R3 share their times). A trap raises the optical signal: rise, plateau, fall.
  1. The window is someone's guess, but a close one, so nothing is put in the middle of the trap: the
     rise is looked for from EDGE_S (300 ms) before the window's start to EDGE_S or EDGE_FRAC (30 %) of the
     window after it, whichever is less, and the fall the same way around the window's end; O1 and O3 are
     kept in those ranges (0.1.34; jake's O1 is within 300 ms of the window start in 93 % of his events,
     his O3 within 300 ms of the end in 97 %). Up to 0.1.33 the largest rise and fall anywhere in the window plus a margin
     were taken, which could put O3 halfway into a trap at a dip of its plateau.
  2. Smooth (1 kHz, 15 ms running median) and fit three flat levels, before / trap / after, the trap level
     above both; its two change points are the middle of the rise and of the fall. This finds the largest
     rise followed by a fall, wherever in the search range the NN looked.
  3. Levels: before = median of 0.15-0.5 s before the rise, after = median of 0.25-0.6 s after the fall,
     early plateau = median of 20-40 % of the trap, late plateau = median of 60-90 %.
     Tolerance = max(2.5 x noise, 10 % of the step), noise = MAD of the smoothed signal around a 51 ms
     running median.
     O1 = walking back from the rise, the first point back at the level before.
     O2 = the highest point of the optical signal (5 ms running mean) between O1 and O3 (0.1.33; up to
          0.1.32 it was the first point after O1 at the early plateau level).
     fall start = walking back from the fall, the last point still at the late plateau level.
     O3 = the first point after the fall back at the level after (5 % too) that stays within twice that
     for 30 ms: settled.

Electrical (E1-E4), from O1 (entry) and O3 (exit) (0.1.33; up to 0.1.32: +-100 ms around O1 and around
the start of the optical fall):
  E2 = the point from O1 to 150 ms after it farthest from the median electrical level of the 300 ms
       before O1 (either sign): the entry spike, or, if there is none, the largest excursion there.
  E1 = the median level before the spike (median of the 300 ms before the spike starts), placed at the
       last point before the spike where the signal is at that median.
  E3 = the point in the 40 ms before O3 farthest from the median level of the 300 ms after O3;
  E4 = the median level after the exit spike, at the first point after it at that median.
  Both spikes are also given in units of how much the level they are measured from varies (1.4826 x MAD
  of the 300 ms used for E1's / E4's median): the largest wiggle of a range with no spike is around 2-4 of
  these units, a clear spike is well above.

Fix electrical (and o2, o2+electrical) use O1 and O3 as they are now; when O1 and O3 are not both placed,
they use the optical guesses.
"""
import math

import numpy as np
from scipy.ndimage import median_filter

FS1 = 1000.0                 # working rate for the optical channel and for medians
OPT_SMOOTH_S = 0.015         # running median on the optical channel
NOISE_WIN_S = 0.051          # noise = MAD around a running median this long
MARGIN_MIN_S, MARGIN_FRAC = 0.3, 0.25    # (region(): how much signal export-snippets and fix() read)
EDGE_S = 0.300               # O1 within this of the window start, O3 within this of its end (0.1.34)
EDGE_FRAC = 0.30             # ... and no further into the window than this share of its length
LEVEL_NEAR_S, LEVEL_FAR_S = 0.15, 0.5     # level before the trap: median of this range before the rise
POST_NEAR_S, POST_FAR_S = 0.25, 0.6       # level after: this range after the fall (falls settle slowly)
STAY_S = 0.03                             # O3: settled for this long
TOL_SIGMA, TOL_FRAC = 2.5, 0.10     # O1 and the start of the fall
TOL_FRAC_IN = 0.05                     # O2 and O3: at the plateau / settled after the fall
MIN_SEG_S = 0.02
SPIKE_S = 0.100              # (up to 0.1.32) spike search +- around the optical edge
E2_AFTER_S = 0.150           # E2: from O1 to this long after it
E3_BEFORE_S = 0.040          # E3: this long before O3, up to O3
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
    """{'event_start','event_plateau','event_end','fall_start'} and notes, searching [a, b] plus a margin."""
    t1, s = _smooth_opt(t, opt, fs)
    sig = _sigma(s, FS1)
    lo, hi = a - EDGE_S, b + EDGE_S
    inside = min(EDGE_S, EDGE_FRAC * max(b - a, 0.0))
    sel = (t1 >= lo) & (t1 <= hi)
    if sel.sum() < 20:
        raise FixError("too little signal around the window")
    ts, ss = t1[sel], s[sel]
    k = max(1, int(math.ceil(len(ss) / 3000)))       # the box fit on at most ~3000 points
    tz, z = _block(ts, ss, k)
    try:
        i, j = _box(tz, z, lo, a + inside, b - inside, hi)
    except FixError:            # no trap level above both sides there: the steepest rise and fall instead
        i, j = _steepest(tz, z, lo, a + inside, b - inside, hi)
    dtz = tz[1] - tz[0] if len(tz) > 1 else 1.0 / FS1
    tr, tf = tz[i] - dtz / 2, tz[j] - dtz / 2          # middle of the rise / of the fall
    D = max(tf - tr, 2 * MIN_SEG_S)
    pre = _med(t1, s, tr - LEVEL_FAR_S, tr - LEVEL_NEAR_S, _med(t1, s, tr - LEVEL_FAR_S, tr - 0.01))
    post = _med(t1, s, tf + POST_NEAR_S, tf + POST_FAR_S, _med(t1, s, tf + 0.01, tf + POST_FAR_S))
    p_early = _med(t1, s, tr + 0.2 * D, tr + 0.4 * D)
    p_late = _med(t1, s, tr + 0.6 * D, tr + 0.9 * D)
    tol_r = max(TOL_SIGMA * sig, TOL_FRAC * abs(p_early - pre))
    tol_f = max(TOL_SIGMA * sig, TOL_FRAC * abs(p_late - post))
    tol_2 = max(TOL_SIGMA * sig, TOL_FRAC_IN * abs(p_early - pre))
    tol_3 = max(TOL_SIGMA * sig, TOL_FRAC_IN * abs(p_late - post))

    def last_before(t_hi, cond, t_lo):
        idx = np.nonzero((t1 <= t_hi) & (t1 >= t_lo) & cond)[0]
        return float(t1[idx[-1]]) if idx.size else None

    def first_after(t_lo, cond, t_hi):
        idx = np.nonzero((t1 >= t_lo) & (t1 <= t_hi) & cond)[0]
        return float(t1[idx[0]]) if idx.size else None

    o1 = last_before(tr, s <= pre + tol_r, tr - LEVEL_FAR_S) or max(float(t1[0]), tr - 0.05)
    o2 = first_after(o1, s >= p_early - tol_2, tf) or tr
    fs_ = last_before(tf, s >= p_late - tol_f, o2) or tf
    # O3: back at the level after, and staying there (within twice the tolerance) for STAY_S
    near = s <= post + tol_3
    keep = s <= post + 2 * tol_3
    w = max(1, int(round(STAY_S * FS1)))
    stay = np.array([keep[i:i + w].all() for i in range(len(keep))]) if len(keep) else keep
    o3 = first_after(tf, near & stay, tf + POST_FAR_S) or first_after(tf, near, tf + POST_FAR_S) or (tf + 0.05)
    o1 = min(max(o1, a - EDGE_S), a + inside)             # near the window's edges, not mid-trap
    o3 = min(max(o3, b - inside), b + EDGE_S)
    o2 = min(max(o2, o1 + 1e-3), fs_)
    if o3 <= o1:
        o3 = max(o1 + 2e-3, tf)
    notes = {"opt_step": p_early - pre, "opt_noise": sig}
    return {"event_start": o1, "event_plateau": plateau(t, opt, fs, o1, o3), "event_end": o3,
            "fall_start": max(fs_, o2)}, notes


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
    s0, s1 = entry_at, entry_at + E2_AFTER_S
    x0, x1 = exit_at - E3_BEFORE_S, exit_at
    mid = (entry_at + exit_at) / 2
    if s1 > mid:
        s1 = max(mid, s0 + 2 * gap)
    base_in = _med(t, e, s0 - BASE_S, s0)
    m = (t >= s0) & (t <= s1)
    if m.sum() < 2:
        raise FixError("no electrical signal around the optical entry")
    idx = np.nonzero(m)[0]
    dev = np.abs(e[idx] - base_in) - 1e-9 * np.abs(t[idx] - entry_at)
    i2 = int(idx[np.argmax(dev)])
    sgn = np.sign(e[i2] - base_in) or 1.0
    j = i2
    while j > 0 and t[j] > s0 - BASE_S and sgn * (e[j] - base_in) > sig:
        j -= 1
    spike_from = t[j]
    med_in = _med(t, e, spike_from - BASE_S, spike_from - 0.005, base_in)
    sd_in = _spread(t, e, spike_from - BASE_S, spike_from - 0.005, sig)
    cand = np.nonzero((t >= spike_from - BASE_S) & (t < min(spike_from, t[i2] - gap)))[0]
    near = cand[np.abs(e[cand] - med_in) <= 0.25 * sig] if cand.size else cand
    if near.size:
        i1 = int(near[-1])
    elif cand.size:
        i1 = int(cand[np.argmin(np.abs(e[cand] - med_in))])
    else:
        i1 = max(0, i2 - 1)

    # exit
    x0 = max(x0, t[i2] + 0.005)
    x1 = max(x1, x0 + 0.002)
    base_out = _med(t, e, exit_at, exit_at + BASE_S)
    m = (t >= x0) & (t <= x1)
    if m.sum() < 2:
        raise FixError("no electrical signal around the optical exit")
    idx = np.nonzero(m)[0]
    dev = np.abs(e[idx] - base_out) - 1e-9 * np.abs(t[idx] - exit_at)
    i3 = int(idx[np.argmax(dev)])
    sgn = np.sign(e[i3] - base_out) or 1.0
    j = i3
    while j < len(t) - 1 and t[j] < x1 + BASE_S and sgn * (e[j] - base_out) > sig:
        j += 1
    spike_to = t[j]
    med_out = _med(t, e, spike_to + 0.005, spike_to + BASE_S, base_out)
    sd_out = _spread(t, e, spike_to + 0.005, spike_to + BASE_S, sig)
    cand = np.nonzero((t > max(spike_to, t[i3] + gap)) & (t <= spike_to + BASE_S))[0]
    near = cand[np.abs(e[cand] - med_out) <= 0.25 * sig] if cand.size else cand
    if near.size:
        i4 = int(near[0])
    elif cand.size:
        i4 = int(cand[np.argmin(np.abs(e[cand] - med_out))])
    else:
        i4 = min(len(t) - 1, i3 + 1)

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
    return {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}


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
