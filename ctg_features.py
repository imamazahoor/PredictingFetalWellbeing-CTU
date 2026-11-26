"""
Segmentation of a CTG recording into baseline, variability, accelerations,
decelerations and contractions, plus a function that turns this into a
feature vector for a chosen time window.

Rules (simplified versions of the usual clinical definitions):
  - Baseline:      the "resting" heart rate = moving median over 10 minutes.
  - Variability:   in each 1-minute block, max - min of the heart rate.
  - Acceleration:  FHR goes ABOVE baseline, reaching at least +15 bpm,
                   and lasting at least 15 s (start/end = when it is more than 5 bpm away).
  - Deceleration:  same, but BELOW baseline (at least -15 bpm, at least 15 s).
  - Contraction:   a bump in the UC signal that rises at least 10 units above
                   its surroundings and is at least 20 s wide (at half height).
  - Late deceleration: the lowest point of the deceleration comes more than
                   20 s after the peak of a contraction.
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from ctu_utils import FS, fill_short_gaps, find_runs


# ---------- 1. Clean the heart rate ----------
def clean_fhr(fhr):
    """Remove impossible values (< 50 or > 220 bpm) and fill gaps shorter than 10 s."""
    fhr = fhr.copy()
    fhr[(fhr < 50) | (fhr > 220)] = np.nan
    return fill_short_gaps(fhr)


# ---------- 2. Baseline ----------
def get_baseline(fhr, window_minutes=10):
    """Moving median over a 10-minute window (needs at least 1 minute of signal)."""
    baseline = pd.Series(fhr).rolling(window_minutes * 60 * FS, center=True,
                                      min_periods=60 * FS).median()
    # Where there was not enough signal, connect the baseline with a straight line
    return baseline.interpolate(limit_direction="both").values


# ---------- 3. Variability ----------
def get_variability(fhr):
    """
    For each 1-minute block: max - min of the heart rate (in bpm).
    Blocks with less than 30 s of signal get NaN.
    """
    minute = np.arange(len(fhr)) // (60 * FS)      # which minute each sample belongs to
    groups = pd.Series(fhr).groupby(minute)
    amplitude = groups.max() - groups.min()
    amplitude[groups.count() < 30 * FS] = np.nan
    return amplitude.values


# ---------- 4. Accelerations and decelerations ----------
def find_fhr_events(fhr, baseline, direction, min_bpm=15, min_seconds=15, start_bpm=5):
    """
    direction = +1 for accelerations (above baseline), -1 for decelerations (below).
    An event starts when FHR moves more than `start_bpm` (5) away from the baseline
    and ends when it comes back. We keep it only if it reaches at least
    `min_bpm` (15) away from the baseline and lasts at least `min_seconds` (15 s).
    """
    distance = (fhr - baseline) * direction           # positive = away from baseline in that direction
    starts, lengths = find_runs(distance > start_bpm)  # (NaN counts as False)
    events = []
    for s, n in zip(starts, lengths):
        if n >= min_seconds * FS and np.nanmax(distance[s:s + n]) >= min_bpm:
            part = distance[s:s + n]
            events.append({"start": s,
                           "end": s + n,
                           "peak": s + np.nanargmax(part),     # highest / lowest point
                           "depth_bpm": np.nanmax(part),
                           "duration_s": n / FS})
    return pd.DataFrame(events, columns=["start", "end", "peak", "depth_bpm", "duration_s"])


# ---------- 5. Contractions ----------
def find_contractions(uc, min_rise=10, min_seconds=20):
    """
    Find bumps in the UC signal using scipy's find_peaks:
      - prominence: how much the bump sticks out above its surroundings
      - width: how wide the bump is (measured at half its height, at least 20 s)
    """
    filled = pd.Series(uc).interpolate(limit_direction="both").fillna(0)
    smooth = filled.rolling(10 * FS, center=True, min_periods=1).mean().values  # 10 s smoothing
    peaks, info = find_peaks(smooth, prominence=min_rise, width=min_seconds * FS,
                             distance=60 * FS)       # at most one contraction per minute
    contractions = pd.DataFrame({"start": info["left_ips"].astype(int),
                                 "end": info["right_ips"].astype(int),
                                 "peak": peaks})
    # Drop "contractions" whose peak falls inside a gap of the original UC signal
    return contractions[~np.isnan(uc[peaks])].reset_index(drop=True)


# ---------- 6. Link decelerations to contractions ----------
def link_decels_to_contractions(decels, contractions, uc, max_lag_seconds=60, late_seconds=20):
    """
    For each deceleration, find the closest contraction peak.
    lag_s = time from contraction peak to the lowest point of the deceleration.
    Adds a 'type' column:
      'no UC'     - the UC signal is missing at that moment, so we can't tell
      'linked'    - a contraction peak is within 60 s of the lowest point
      'not linked'- no contraction close by
    and a 'late' column: linked AND lowest point comes > 20 s after the contraction peak.
    """
    decels = decels.copy()
    decels["contraction_peak"] = np.nan
    decels["lag_s"] = np.nan
    decels["type"] = "not linked"
    for i, d in decels.iterrows():
        if np.isnan(uc[int(d["peak"])]):
            decels.loc[i, "type"] = "no UC"
            continue
        if len(contractions) == 0:
            continue
        lags = (d["peak"] - contractions["peak"].values) / FS
        j = np.argmin(np.abs(lags))
        if abs(lags[j]) <= max_lag_seconds:
            decels.loc[i, ["contraction_peak", "lag_s", "type"]] = [contractions["peak"].iloc[j], lags[j], "linked"]
    decels["late"] = (decels["type"] == "linked") & (decels["lag_s"] > late_seconds)
    return decels


# ---------- Put it all together ----------
def segment(fhr_raw, uc_raw):
    """Run all steps on one recording. Returns a dictionary with everything."""
    fhr = clean_fhr(fhr_raw)
    baseline = get_baseline(fhr)
    contractions = find_contractions(uc_raw)
    decels = find_fhr_events(fhr, baseline, direction=-1)
    decels = link_decels_to_contractions(decels, contractions, uc_raw)
    return {"fhr": fhr,
            "uc": uc_raw,
            "baseline": baseline,
            "variability": get_variability(fhr),
            "accels": find_fhr_events(fhr, baseline, direction=+1),
            "decels": decels,
            "contractions": contractions}


def compute_features(seg, start, end):
    """
    Feature vector for the window [start, end) (in samples).
    Events are counted if their highest/lowest point falls inside the window.
    """
    minutes = (end - start) / FS / 60
    fhr = seg["fhr"][start:end]

    def in_window(events):
        return events[(events["peak"] >= start) & (events["peak"] < end)]

    acc = in_window(seg["accels"])
    dec = in_window(seg["decels"])
    con = in_window(seg["contractions"])
    var = seg["variability"][start // (60 * FS): end // (60 * FS)]

    return {
        "missing_pct": 100 * np.isnan(fhr).mean(),
        "baseline": np.nanmean(seg["baseline"][start:end]),
        "variability": np.nanmedian(var) if np.any(~np.isnan(var)) else np.nan,
        "fhr_std": np.nanstd(fhr) if np.any(~np.isnan(fhr)) else np.nan,
        "n_accels": len(acc),
        "n_decels": len(dec),
        "n_late_decels": int(dec["late"].sum()),
        "decel_mean_depth": dec["depth_bpm"].mean() if len(dec) else 0,
        "decel_time_pct": 100 * dec["duration_s"].sum() / (minutes * 60),
        "n_contractions": len(con),
        "contractions_per_10min": 10 * len(con) / minutes,
    }
