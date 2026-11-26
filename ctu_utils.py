"""
Small helper functions to load the CTU-CHB dataset.

Each record has two files:
  - XXXX.hea : a text "header" file. The lines starting with '#' hold the
               clinical information (pH, Apgar, mother's age, ...).
  - XXXX.dat : the raw signals. Two signals are stored side by side as 16-bit
               integers: fetal heart rate (FHR) and uterine contractions (UC).
               To get real units we divide by 100 (the "gain" in the header).
               A value of 0 means "no signal" (missing).
"""
import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ctu-chb-intrapartum-cardiotocography-database-1.0.0")
FS = 4  # sampling rate: 4 samples per second


def list_records():
    """Return the list of record names, e.g. ['1001', '1002', ...]."""
    with open(os.path.join(DATA_DIR, "RECORDS")) as f:
        return [line.strip() for line in f if line.strip()]


def load_header(record):
    """Read the clinical info from one .hea file into a dictionary."""
    info = {"record": record}
    with open(os.path.join(DATA_DIR, record + ".hea")) as f:
        for line in f:
            # Info lines look like:  "#pH           7.14"
            if not line.startswith("#") or line.startswith("#-"):
                continue
            parts = line[1:].strip().rsplit(None, 1)  # split off the last word (the value)
            if len(parts) != 2:
                continue
            name, value = parts
            info[name.strip()] = pd.to_numeric(value, errors="coerce")  # 'NaN' text -> NaN
    return info


def load_metadata():
    """Clinical info for all records as one table (one row per record)."""
    return pd.DataFrame([load_header(r) for r in list_records()])


def load_signals(record):
    """
    Return (fhr, uc) as numpy arrays for one record.
    FHR is in beats per minute (bpm). Missing samples are set to NaN.
    """
    raw = np.fromfile(os.path.join(DATA_DIR, record + ".dat"), dtype="<i2")
    raw = raw.reshape(-1, 2) / 100.0   # column 0 = FHR, column 1 = UC
    fhr = raw[:, 0].copy()
    uc = raw[:, 1].copy()
    fhr[fhr == 0] = np.nan   # 0 means the signal was lost
    uc[uc == 0] = np.nan
    return fhr, uc


def find_runs(mask):
    """
    Find the stretches where `mask` is True (e.g. mask = "signal is missing").
    Returns two arrays: where each stretch starts, and how long it is (in samples).
    """
    mask = np.asarray(mask).astype(int)
    # +1 where a stretch starts, -1 where it ends
    change = np.diff(np.concatenate([[0], mask, [0]]))
    starts = np.where(change == 1)[0]
    ends = np.where(change == -1)[0]
    return starts, ends - starts


def find_gaps(x):
    """Find the stretches of missing (NaN) values in a signal (start, length)."""
    return find_runs(np.isnan(x))


def fill_short_gaps(x, max_gap_seconds=10):
    """
    Fill gaps shorter than `max_gap_seconds` by drawing a straight line
    between the value before and the value after the gap (linear interpolation).
    Longer gaps are left as NaN (= truly missing).
    """
    x = x.copy()
    max_len = max_gap_seconds * FS
    starts, lengths = find_gaps(x)
    for s, n in zip(starts, lengths):
        e = s + n                       # first sample after the gap
        if n < max_len and s > 0 and e < len(x):   # skip gaps at the very start/end
            x[s:e] = np.linspace(x[s - 1], x[e], n + 2)[1:-1]
    return x
