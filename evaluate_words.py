"""Replay continuous word takes with the saved letter model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import ROOT, frames_to_features, load_config, resample_to_rate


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


def evaluate(session, model, cfg):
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
    exact_count = expected_letters = insertions = deletions = substitutions = 0
    print(f"\n{session.parent.name}/{session.name}")
    for take in meta["takes"]:
        expected = take["expected"]
        frames = groups.get(take["segment"])
        decoded = ""
        if frames is not None and len(frames) >= window:
            features = frames_to_features(frames, calib, cfg)
            batch = np.stack([
                features[start:start + window]
                for start in range(0, len(features) - window + 1, stride)
            ])
            decoded = decode(model(batch, training=False).numpy(), cfg)
        print(f"  {take['segment']:>3}  {expected:<12} -> {decoded or '(quiet)'}")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, nargs="+", help="word session folders")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts" / "model.keras")
    args = parser.parse_args()

    import tensorflow as tf

    cfg = load_config()
    model = tf.keras.models.load_model(args.model, compile=False)
    if model.input_shape[1:] != (cfg["window_frames"], cfg["num_features"]) or (
        model.output_shape[-1] != len(cfg["classes"])
    ):
        parser.error("model shape does not match config.yaml")
    for session in args.sessions:
        evaluate(session, model, cfg)


if __name__ == "__main__":
    main()
