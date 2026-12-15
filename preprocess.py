"""Preprocessing shared by training (Python) and the glove firmware (C).

Every formula here has a twin in the firmware's inference.cpp. If you change
one, change the other and regenerate preprocess_config.h with export.py.

Per-frame feature vector (NUM_FEATURES = 16 with the default config):
    analog  : clip((raw - calib_min) / (calib_max - calib_min), 0, 1)
              (a raw reading below dropout_raw is first replaced by the last good one)
    digital : 0.0 or 1.0   (pads in ignore_pads are always 0)
    accel   : clip(g / accel_range_g, -1, 1)
    gyro    : clip(dps / gyro_range_dps, -1, 1)

Session layout on disk (written by collect.py or synth.py):
    data/raw/<wearer>/<session>/recording.csv   columns: t_ms,label,segment,<channels...>
    data/raw/<wearer>/<session>/calib.json      {"min": [...], "max": [...]} per analog channel
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path: Path | str = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    ch = cfg["channels"]
    cfg["csv_columns"] = ch["analog"] + ch["digital"] + ch["accel"] + ch["gyro"]
    cfg["num_features"] = len(cfg["csv_columns"])
    cfg["adc_max"] = (1 << cfg["adc_bits"]) - 1
    return cfg


DERIVED_KEYS = ("csv_columns", "num_features", "adc_max")   # recomputed by load_config()


def save_config(cfg: dict, path: Path | str) -> None:
    """Write the settings a model was trained with (train.py saves config_used.yaml
    next to model.keras), so it can always be evaluated/exported with matching settings."""
    plain = {k: v for k, v in cfg.items() if k not in DERIVED_KEYS}
    with open(path, "w") as f:
        yaml.safe_dump(plain, f, sort_keys=False)


def load_model_config(model_dir: Path | str) -> dict:
    """The config a trained model was built with: model_dir/config_used.yaml if train.py
    wrote one, otherwise config.yaml (models trained before that file existed)."""
    used = Path(model_dir) / "config_used.yaml"
    return load_config(used) if used.exists() else load_config()


def default_calib(cfg: dict) -> dict:
    n = len(cfg["channels"]["analog"])
    return {"min": [0.0] * n, "max": [float(cfg["adc_max"])] * n}


def calib_from_frames(raw_analog: np.ndarray, cfg: dict) -> dict:
    """Min/max per analog channel from open-hand + fist frames (shape [N, n_analog]).

    Uses the 2nd/98th percentiles so a single noisy sample doesn't stretch the range.
    Readings below cfg['dropout_raw'] are skipped first: a near-zero reading means a
    flex wire lost contact for a moment (seen on the index sensor in s9), not a real
    bend, and one dropout during calibration skews that finger for the whole session.
    Same rule as calibFromReadings() in the firmware's glove_features.h.
    """
    raw_analog = np.asarray(raw_analog, dtype=float)
    dropout = cfg.get("dropout_raw", 0)
    lo, hi = [], []
    for col in raw_analog.T:                 # one finger at a time
        good = col[col >= dropout]
        if len(good) < 10:                   # almost all dropouts: keep everything
            good = col                       # (the small span below will flag it)
        lo.append(np.percentile(good, 2))
        hi.append(np.percentile(good, 98))
    lo, hi = np.array(lo), np.array(hi)
    # Guard against a dead/unwired channel (zero span would divide by zero).
    span = np.maximum(hi - lo, 1.0)
    return {"min": lo.round(1).tolist(), "max": (lo + span).round(1).tolist()}


def hold_dropouts(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Replace flex dropouts (raw reading below cfg['dropout_raw']) with that finger's
    last good reading, like the firmware does live (glove_inference.cpp, lastGoodAnalog).

    Without this, training sees "finger suddenly fully open" for a few frames whenever
    a wire flickers, but the glove never feeds the model those values. A dropout at the
    very start of a recording takes the first good reading after it instead.
    Returns the same DataFrame when there's nothing to fix, otherwise a copy.
    """
    dropout = cfg.get("dropout_raw", 0)      # 0 = off (models trained before 12-14)
    cols = cfg["channels"]["analog"]
    if not dropout or not (df[cols] < dropout).to_numpy().any():
        return df
    df = df.copy()
    df[cols] = df[cols].astype(float).mask(df[cols] < dropout).ffill().bfill()
    return df


def frames_to_features(df: pd.DataFrame, calib: dict, cfg: dict) -> np.ndarray:
    ch = cfg["channels"]
    df = hold_dropouts(df, cfg)
    a = df[ch["analog"]].to_numpy(np.float32)
    lo = np.asarray(calib["min"], np.float32)
    hi = np.asarray(calib["max"], np.float32)
    a = np.clip((a - lo) / np.maximum(hi - lo, 1.0), 0.0, 1.0)
    d = df[ch["digital"]].to_numpy(np.float32, copy=True)
    # Pads listed in config ignore_pads are always 0 ("not touching"), e.g. a pad whose
    # wire was broken in some sessions. The firmware's IGNORE_PAD must list the same pads.
    for pad in cfg.get("ignore_pads") or []:
        d[:, ch["digital"].index(pad)] = 0.0
    acc = np.clip(df[ch["accel"]].to_numpy(np.float32) / cfg["accel_range_g"], -1.0, 1.0)
    gyr = np.clip(df[ch["gyro"]].to_numpy(np.float32) / cfg["gyro_range_dps"], -1.0, 1.0)
    return np.concatenate([a, d, acc, gyr], axis=1)


def make_windows(features: np.ndarray, labels: np.ndarray, segments: np.ndarray, cfg: dict):
    """Slide a window over each labeled segment. Windows never cross segment boundaries,
    so every window has exactly one label.

    Letter segments are trimmed first (config trim_start_s / trim_end_s): right after
    "GO!" the hand is still moving INTO the sign, and at the end it may start relaxing
    early. Those frames are labeled as the letter but don't look like it, so we drop
    them.

    Some 'none' segments are trimmed too, because the signer's hand often keeps the
    letter's shape for a while after the RELAX prompt (see analyze_rest.py):
      - the relax period right after a letter loses its first trim_rest_start_s;
      - the 'none' segment after that (idle wait or NO SIGN block) loses its first
        trim_idle_after_rest_s.
    Other 'none' segments are kept whole. Trimming happens here (not at recording
    time), so it can be changed later without re-recording.
    """
    W, S = cfg["window_frames"], cfg["stride_frames"]
    rate = cfg["sample_rate_hz"]
    trim_start = int(round(cfg.get("trim_start_s", 0.0) * rate))
    trim_end = int(round(cfg.get("trim_end_s", 0.0) * rate))
    trim_rest = int(round(cfg.get("trim_rest_start_s", 0.0) * rate))
    trim_after_rest = int(round(cfg.get("trim_idle_after_rest_s", 0.0) * rate))
    # Label of each segment, so we can tell whether a 'none' segment is the relax
    # period right after a letter (collect.py always gives it the next segment id).
    seg_label = {s: labels[np.flatnonzero(segments == s)[0]] for s in np.unique(segments)}
    class_idx = {c: i for i, c in enumerate(cfg["classes"])}

    def is_letter(s):
        """True if segment id s exists and is a real letter (not 'none', '_calib', or a
        deleted id)."""
        return seg_label.get(s, "none") in class_idx and seg_label.get(s) != "none"

    X, y = [], []
    for seg in np.unique(segments):
        idx = np.flatnonzero(segments == seg)
        label = labels[idx[0]]
        if label not in class_idx:
            continue  # letter dropped from config.classes
        if label != "none":
            idx = idx[trim_start:len(idx) - trim_end]
        elif is_letter(seg - 1):
            # Relax period right after a letter: for the first moment the hand is
            # still in the letter's shape, so those frames would teach the model that
            # "K" and "none" look the same. Drop them.
            idx = idx[trim_rest:]
        elif is_letter(seg - 2):
            # The 'none' segment right after that relax period (segment ids go
            # letter, rest = letter + 1, this = letter + 2): the idle wait before
            # Enter, or a NO SIGN block. The hand is often still leaving the letter's
            # shape at its start, so drop that too. (An undone sign removes both the
            # letter and its rest, so this never trims after a deleted attempt.)
            idx = idx[trim_after_rest:]
        for start in range(0, len(idx) - W + 1, S):
            X.append(features[idx[start:start + W]])
            y.append(class_idx[label])
    if not X:
        return np.zeros((0, W, cfg["num_features"]), np.float32), np.zeros((0,), np.int64)
    return np.stack(X).astype(np.float32), np.asarray(y, np.int64)


@dataclass
class Session:
    wearer: str
    name: str
    path: Path
    df: pd.DataFrame
    calib: dict


def measured_rate_hz(df: pd.DataFrame) -> float:
    """Actual sample rate of a recording, from the board's own timestamps (t_ms).
    Uses the median gap inside segments, so pauses/undos between segments don't count."""
    gaps = df.groupby("segment")["t_ms"].diff().dropna()
    gaps = gaps[gaps > 0]
    return 1000.0 / float(gaps.median()) if len(gaps) else float("nan")


def resample_to_rate(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Re-time a recording to exactly cfg['sample_rate_hz'] using its t_ms timestamps.

    Why: the model's input is a fixed number of frames (window_frames), so every
    session must have the same frames-per-second or the same window would cover a
    different amount of time. Early sessions were streamed at ~33 Hz instead of 50
    (firmware Serial bottleneck); this makes them line up with 50 Hz sessions.

    Each segment is resampled on its own (never across segments, since undo/pause can
    leave gaps between them). Analog, accel and gyro are linearly interpolated; the
    digital contacts take the most recent real reading (they're on/off, never 0.5).
    """
    ch = cfg["channels"]
    # Fix flex dropouts BEFORE interpolating: otherwise a 0 reading gets blended with
    # its neighbors into values that look like a real half-bent finger.
    df = hold_dropouts(df, cfg)
    step_ms = 1000.0 / cfg["sample_rate_hz"]
    continuous = ch["analog"] + ch["accel"] + ch["gyro"]
    parts = []
    for seg, g in df.groupby("segment", sort=False):
        g = g.sort_values("t_ms").drop_duplicates("t_ms")
        t = g["t_ms"].to_numpy(float)
        if len(t) < 2:
            continue
        new_t = np.arange(t[0], t[-1] + 1e-9, step_ms)
        out = {"t_ms": np.round(new_t).astype(int), "segment": seg}
        if "label" in g:
            out["label"] = g["label"].iloc[0]
        for c in continuous:
            out[c] = np.interp(new_t, t, g[c].to_numpy(float))
        prev = np.clip(np.searchsorted(t, new_t, side="right") - 1, 0, len(t) - 1)
        for c in ch["digital"]:
            out[c] = g[c].to_numpy()[prev]
        parts.append(pd.DataFrame(out))
    if not parts:
        return df.iloc[0:0]
    return pd.concat(parts, ignore_index=True)[df.columns.tolist()]


def load_sessions(data_dir: Path | str, cfg: dict, verbose: bool = True) -> list[Session]:
    sessions = []
    target = cfg["sample_rate_hz"]
    for rec in sorted(Path(data_dir).glob("*/*/recording.csv")):
        calib_path = rec.parent / "calib.json"
        calib = json.loads(calib_path.read_text()) if calib_path.exists() else default_calib(cfg)
        df = pd.read_csv(rec)
        if df.empty:
            if verbose:
                print(f"  skipping {rec.parent}: no frames")
            continue
        missing = [c for c in cfg["csv_columns"] + ["label", "segment"] if c not in df.columns]
        if missing:
            raise ValueError(f"{rec}: missing columns {missing}; was it recorded with a different config?")
        rate = measured_rate_hz(df)
        if abs(rate - target) > 0.05 * target:   # more than 5% off -> re-time it
            df = resample_to_rate(df, cfg)
            if verbose:
                print(f"  {rec.parent.parent.name}/{rec.parent.name}: recorded at {rate:.1f} Hz, "
                      f"resampled to {target} Hz")
        sessions.append(Session(rec.parent.parent.name, rec.parent.name, rec.parent, df, calib))
    return sessions


def session_windows(s: Session, cfg: dict):
    feats = frames_to_features(s.df, s.calib, cfg)
    return make_windows(feats, s.df["label"].astype(str).to_numpy(), s.df["segment"].to_numpy(), cfg)


def _c_float_array(vals) -> str:
    return "{" + ", ".join(f"{float(v):.4f}f" for v in vals) + "}"


def emit_header(cfg: dict, path: Path | str, calib: dict | None = None,
                input_scale: float = 1.0, input_zero_point: int = 0) -> None:
    """Write preprocess_config.h for the firmware. Generated; do not hand-edit."""
    calib = calib or default_calib(cfg)
    ch = cfg["channels"]
    labels = "".join("-" if c == "none" else c for c in cfg["classes"])
    text = f"""// AUTO-GENERATED by asl-ml/export.py from config.yaml. Do not edit by hand.
// Regenerate: python export.py   (then copy into the firmware folder)
#pragma once

#define SAMPLE_RATE_HZ        {cfg['sample_rate_hz']}
#define WINDOW_FRAMES         {cfg['window_frames']}
#define NUM_FEATURES          {cfg['num_features']}
#define NUM_ANALOG            {len(ch['analog'])}
#define NUM_DIGITAL           {len(ch['digital'])}
#define ADC_BITS              {cfg['adc_bits']}
#define ACCEL_RANGE_G         {cfg['accel_range_g']:.1f}f
#define GYRO_RANGE_DPS        {cfg['gyro_range_dps']:.1f}f
#define NUM_CLASSES           {len(cfg['classes'])}
#define CONFIDENCE_THRESHOLD  {cfg['confidence_threshold']:.2f}f
#define AGREEMENT_WINDOWS     {cfg['agreement_windows']}
#define INFERENCE_EVERY       {cfg['inference_every_frames']}

// Model input quantization (int8). 1.0 / 0 means "no model exported yet".
#define INPUT_SCALE           {input_scale:.8f}f
#define INPUT_ZERO_POINT      {int(input_zero_point)}

// Class index -> character. '-' = none (no sign / transition).
static const char CLASS_LABELS[NUM_CLASSES + 1] = "{labels}";

// Default per-channel calibration (raw ADC counts). Replace per wearer.
static const float CALIB_MIN[NUM_ANALOG] = {_c_float_array(calib['min'])};
static const float CALIB_MAX[NUM_ANALOG] = {_c_float_array(calib['max'])};
"""
    Path(path).write_text(text)
