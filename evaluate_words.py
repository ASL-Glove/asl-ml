"""Replay continuous word takes with the saved letter model.

    python evaluate_words.py data/words/tom/w1 data/words/tom/w2
    python evaluate_words.py data/words/tom/w3 --trigger button        # takes recorded with --button
    python evaluate_words.py data/words/tom/w3 --trigger button --model artifacts/w25/model.keras
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import ROOT, frames_to_features, load_model_config, resample_to_rate


def decode(probabilities, cfg):
    """Emit a stable letter once. A different stable letter can emit directly."""
    labels = cfg["classes"]
    threshold = cfg["confidence_threshold"]
    agreement = cfg["agreement_windows"]
    candidate = stable = "none"
    streak = 0
    letters = []
    for row in probabilities:
        best = int(np.argmax(row))
        label = labels[best] if row[best] >= threshold else "none"
        streak = streak + 1 if label == candidate else 1
        candidate = label
        if streak >= agreement and label != stable:
            stable = label
            if stable != "none":
                letters.append(stable)
    return "".join(letters)


def decode_presses(frames, features, presses, model, cfg, offset_ms=0):
    """Button trigger: one letter per press (collect.py --words --button).

    For each press, take the window of frames that ENDS at the press time (plus
    offset_ms; negative = read a little before the press) and output the most likely
    letter. 'none' is ignored here: a press means the signer intends a letter.
    Returns (decoded string, list of confidences), with one entry per letter read."""
    window = cfg["window_frames"]
    t = frames["t_ms"].to_numpy()
    windows = []
    for press in presses:
        end = int(np.searchsorted(t, press + offset_ms, side="right"))  # frames up to the press
        if end >= window:                 # a press in the first window_frames is skipped
            windows.append(features[end - window:end])
    if not windows:
        return "", []
    probs = model(np.stack(windows).astype(np.float32), training=False).numpy()
    probs[:, cfg["classes"].index("none")] = 0.0     # a letter was meant
    best = probs.argmax(1)
    return "".join(cfg["classes"][b] for b in best), [float(p[b]) for p, b in zip(probs, best)]


def count_edits(expected, decoded):
    """Return insertions, deletions and substitutions for a minimum-edit alignment."""
    previous = [(i, 0, 0) for i in range(len(decoded) + 1)]
    for i, letter in enumerate(expected, start=1):
        current = [(0, i, 0)]
        for j, predicted in enumerate(decoded, start=1):
            ins, delete, sub = previous[j - 1]
            diagonal = (ins, delete, sub + (letter != predicted))
            ins, delete, sub = previous[j]
            removed = (ins, delete + 1, sub)
            ins, delete, sub = current[j - 1]
            inserted = (ins + 1, delete, sub)
            current.append(min((diagonal, removed, inserted), key=sum))
        previous = current
    return previous[-1]


def evaluate(session, model, cfg, trigger="auto", offset_ms=0):
    meta = json.loads((session / "meta.json").read_text())
    calib = json.loads((session / "calib.json").read_text())
    df = pd.read_csv(session / "recording.csv")
    if meta.get("mode") != "words" or any(
        meta["config"][key] != cfg[key] for key in ("csv_columns", "adc_bits")
    ):
        raise ValueError(f"{session}: expected a word session with matching sensor channels and ADC resolution")

    # Use board timestamps so the rolling windows have the same duration as at training.
    groups = dict(tuple(resample_to_rate(df, cfg).groupby("segment", sort=False)))
    window = cfg["window_frames"]
    stride = cfg["inference_every_frames"]
    if trigger == "button" and not all("presses" in take for take in meta["takes"]):
        raise ValueError(f"{session}: no button presses saved; record it with collect.py --words --button")
    exact_count = expected_letters = insertions = deletions = substitutions = 0
    confidences = []
    print(f"\n{session.parent.name}/{session.name}  (trigger: {trigger})")
    for take in meta["takes"]:
        expected = take["expected"]
        frames = groups.get(take["segment"])
        decoded, detail = "", ""
        if frames is not None and len(frames) >= window:
            features = frames_to_features(frames, calib, cfg)
            if trigger == "button":
                decoded, conf = decode_presses(frames, features, take["presses"], model, cfg, offset_ms)
                confidences += conf
                detail = "  " + " ".join(f"{c:.0%}" for c in conf)
            else:
                batch = np.stack([
                    features[start:start + window]
                    for start in range(0, len(features) - window + 1, stride)
                ])
                decoded = decode(model(batch, training=False).numpy(), cfg)
        print(f"  {take['segment']:>3}  {expected:<12} -> {decoded or '(quiet)':<12}{detail}")
        ins, delete, sub = count_edits(expected, decoded)
        exact_count += expected == decoded
        expected_letters += len(expected)
        insertions += ins
        deletions += delete
        substitutions += sub

    print(f"Exact matches: {exact_count}/{len(meta['takes'])}")
    if expected_letters:
        error_rate = (insertions + deletions + substitutions) / expected_letters
        print(f"Letter error rate: {error_rate:.1%} on {expected_letters} expected letters")
    print(f"Extra: {insertions}, missed: {deletions}, wrong: {substitutions}")
    if confidences:
        low = sum(c < cfg["confidence_threshold"] for c in confidences)
        print(f"Presses read below the {cfg['confidence_threshold']:.0%} threshold: {low}/{len(confidences)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, nargs="+", help="word session folders")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "model.keras")
    parser.add_argument("--trigger", choices=["auto", "button"], default="auto",
                        help="auto: emit a letter once predictions are stable (default). "
                             "button: one letter per b press saved by collect.py --words --button")
    parser.add_argument("--press-offset-ms", type=int, default=0,
                        help="button mode: read the window ending this many ms after each press "
                             "(negative = before the press)")
    args = parser.parse_args()

    import tensorflow as tf

    cfg = load_model_config(args.model.parent)   # settings the model was trained with
    model = tf.keras.models.load_model(args.model, compile=False)
    if model.input_shape[1:] != (cfg["window_frames"], cfg["num_features"]) or (
        model.output_shape[-1] != len(cfg["classes"])
    ):
        parser.error("model shape does not match its config (config_used.yaml or config.yaml)")
    for session in args.sessions:
        evaluate(session, model, cfg, args.trigger, args.press_offset_ms)


if __name__ == "__main__":
    main()
