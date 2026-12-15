"""
word_report.py: detailed results for word-spelling takes (collect.py --words [--button]).

For every take it shows what each decoder produced, classifies it as
  EXACT      every letter right
  NEAR MISS  one letter off (one missing, one extra, or one wrong), e.g. CAT -> CT
  MISS       two or more letters off
explains the difference in words ("missed A", "C read as O"), checks double letters
(BOOK -> BOK means the double O collapsed), and measures signing speed.

Two decoders are compared on the SAME recording:
  auto    letters appear when the model is confident 3 predictions in a row (no button).
          It can't produce a double letter: the same letter twice in a row needs a
          'none' in between, which a signer doesn't do.
  button  one letter per 'b' press, read from the 1 s of frames just before the press
          (prototype of the push/commit gesture). Double letter = press twice.

Run from inside Code/ML/asl-ml:
  .venv/bin/python word_report.py data/words/tom/fs-normal data/words/tom/fs-slow
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))  # use the asl-ml modules
from evaluate_words import decode, decode_presses
from preprocess import frames_to_features, load_model_config, resample_to_rate


def align(expected: str, decoded: str):
    """Minimum-edit alignment with a backtrace, so we can say WHICH letters went wrong.
    Returns a list of ("ok"|"wrong"|"missed"|"extra", expected_letter, decoded_letter)."""
    n, m = len(expected), len(decoded)
    cost = np.zeros((n + 1, m + 1), int)
    cost[:, 0] = range(n + 1)
    cost[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (expected[i - 1] != decoded[j - 1]),
                             cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:  # walk back from the end, preferring matches/substitutions
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (expected[i - 1] != decoded[j - 1]):
            ops.append(("ok" if expected[i - 1] == decoded[j - 1] else "wrong",
                        expected[i - 1], decoded[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            ops.append(("missed", expected[i - 1], ""))
            i -= 1
        else:
            ops.append(("extra", "", decoded[j - 1]))
            j -= 1
    return ops[::-1]


def describe(expected: str, decoded: str):
    """(category, number of errors, plain-English explanation)."""
    ops = align(expected, decoded)
    errs = [o for o in ops if o[0] != "ok"]
    words = []
    for kind, e, d in errs:
        words.append({"wrong": f"{e} read as {d}", "missed": f"missed {e}",
                      "extra": f"extra {d}"}[kind])
    cat = "EXACT" if not errs else "NEAR MISS" if len(errs) == 1 else "MISS"
    return cat, len(errs), ", ".join(words)


def double_letter_check(expected: str, decoded: str):
    """For words with a double letter (BOOK, HELLO...): did the pair come out doubled?"""
    pairs = [expected[i] for i in range(len(expected) - 1) if expected[i] == expected[i + 1]]
    if not pairs:
        return None
    return all(p * 2 in decoded for p in pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", type=Path, nargs="+")
    ap.add_argument("--model", type=Path, default=Path("artifacts/model.keras"))
    args = ap.parse_args()

    import tensorflow as tf
    cfg = load_model_config(args.model.parent)
    model = tf.keras.models.load_model(args.model, compile=False)
    window, stride = cfg["window_frames"], cfg["inference_every_frames"]

    rows = []
    for session in args.sessions:
        meta = json.loads((session / "meta.json").read_text())
        calib = json.loads((session / "calib.json").read_text())
        df = pd.read_csv(session / "recording.csv")
        groups = dict(tuple(resample_to_rate(df, cfg).groupby("segment", sort=False)))
        for take in meta["takes"]:
            frames = groups.get(take["segment"])
            exp = take["expected"]
            if frames is None or len(frames) < window:
                continue
            feats = frames_to_features(frames, calib, cfg)
            # auto decoder: sliding window every 0.2 s, as on the glove.
            batch = np.stack([feats[s:s + window] for s in range(0, len(feats) - window + 1, stride)])
            auto = decode(model(batch, training=False).numpy(), cfg)
            presses = take.get("presses")
            button = conf = None
            if presses:
                button, conf = decode_presses(frames, feats, presses, model, cfg)
            # Speed. With presses: average time between presses = seconds per letter.
            # Without: take length minus ~2 s of relaxed start/end, divided by letters.
            if presses and len(presses) >= 2:
                spl = (presses[-1] - presses[0]) / 1000 / (len(presses) - 1)
            else:
                dur = (frames["t_ms"].iloc[-1] - frames["t_ms"].iloc[0]) / 1000
                spl = max(dur - 2.0, 0.1) / len(exp)
            rows.append(dict(session=session.name, word=exp, auto=auto, button=button,
                             conf=conf, presses=len(presses) if presses is not None else None,
                             spl=spl))

    have_button = any(r["button"] is not None for r in rows)
    decoders = ["auto"] + (["button"] if have_button else [])

    # ---- per-take table ----
    for sess in dict.fromkeys(r["session"] for r in rows):
        print(f"\n=== {sess} ===")
        for r in [r for r in rows if r["session"] == sess]:
            print(f"\n  {r['word']}   ({r['spl']:.2f} s/letter"
                  + (f", {r['presses']} presses" if r["presses"] is not None else "") + ")")
            for d in decoders:
                out = r[d]
                if out is None:
                    continue
                cat, _, why = describe(r["word"], out)
                dbl = double_letter_check(r["word"], out)
                notes = [why] if why else []
                if dbl is not None:
                    notes.append("double letter OK" if dbl else "double letter collapsed")
                note = "; ".join(notes)
                extra = ""
                if d == "button" and r["conf"]:
                    extra = "  conf " + " ".join(f"{c:.0%}" for c in r["conf"])
                print(f"    {d:6s} -> {out or '(nothing)':<10} {cat:9s} {note}{extra}")

    # ---- summary ----
    print("\n================ SUMMARY ================")
    for sess in list(dict.fromkeys(r["session"] for r in rows)) + ["ALL"]:
        rs = rows if sess == "ALL" else [r for r in rows if r["session"] == sess]
        print(f"\n{sess}: {len(rs)} takes, median speed {np.median([r['spl'] for r in rs]):.2f} s/letter")
        for d in decoders:
            rd = [r for r in rs if r[d] is not None]
            if not rd:
                continue
            res = [describe(r["word"], r[d]) for r in rd]
            letters = sum(len(r["word"]) for r in rd)
            errors = sum(x[1] for x in res)
            cats = [x[0] for x in res]
            dbl = [double_letter_check(r["word"], r[d]) for r in rd]
            dbl = [x for x in dbl if x is not None]
            print(f"  {d:6s}: exact {cats.count('EXACT')}/{len(rd)}, near miss {cats.count('NEAR MISS')}, "
                  f"miss {cats.count('MISS')} | letter error {errors / letters:.1%} "
                  f"({errors}/{letters})"
                  + (f" | double letters right {sum(dbl)}/{len(dbl)}" if dbl else ""))
            # Which letters cause trouble, across all takes for this decoder.
            trouble = {}
            for r in rd:
                for kind, e, o in align(r["word"], r[d]):
                    if kind != "ok":
                        k = {"wrong": f"{e}->{o}", "missed": f"missed {e}", "extra": f"extra {o}"}[kind]
                        trouble[k] = trouble.get(k, 0) + 1
            if trouble:
                top = sorted(trouble.items(), key=lambda kv: -kv[1])[:6]
                print("          most common errors: " + ", ".join(f"{k} x{v}" for k, v in top))


if __name__ == "__main__":
    main()
