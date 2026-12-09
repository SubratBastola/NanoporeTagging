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
