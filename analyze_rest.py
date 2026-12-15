"""Which rest ('none') moments does the model get wrong, and why?

    python analyze_rest.py tom/s7                  # uses artifacts/model.keras
    python analyze_rest.py tom/s7 --model other.keras

Run it on a session the model was NOT trained on (the held-out session that
train.py prints). It answers two questions:

1. Model errors by kind of rest. Every rest segment is labeled 'none', but
   collect.py records three different kinds, which can be told apart by the order
   of the segments:
     post-sign rest : the 'none' segment right after a letter (the RELAX prompt)
     no-sign block  : a 'none' segment that is not after a letter and is ~8 s long
     idle wait      : any other 'none' segment (waiting before pressing Enter)
   For each kind it prints how many windows become a letter at the confidence
   threshold, whether that letter is the one just signed, and where in the rest
   the errors happen.

2. Is the hand actually relaxed? Using only the 5 flex sensors, it checks every
   frame after RELAX: is it closer to the shape of the letter that was just signed,
   or to a truly relaxed hand (the no-sign blocks, after their first 2 s)? If the
   hand is still in the letter's shape, a "wrong" letter prediction there is a
   labeling problem, not a model problem.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

from preprocess import ROOT, frames_to_features, load_model_config, load_sessions

NOT_LETTERS = ("none", "_calib")
BLOCK_SECONDS = 8.0          # collect.py --none-block default


def classify_rests(order, seg_label, seg_frames, rate):
    """Map each 'none' segment id to 'post-sign rest', 'no-sign block' or 'idle wait'."""
    kinds = {}
    for i, seg in enumerate(order):
        if seg_label[seg] != "none":
            continue
        prev = seg_label[order[i - 1]] if i > 0 else None
        if prev is not None and prev not in NOT_LETTERS:
            kinds[seg] = "post-sign rest"
        elif abs(len(seg_frames[seg]) / rate - BLOCK_SECONDS) < 0.6:
            kinds[seg] = "no-sign block"
        else:
            kinds[seg] = "idle wait"
    return kinds


def neighbor_letter(order, seg_label, i, step):
    """Closest letter before (step=-1) or after (step=+1) position i in the recording."""
    i += step
    while 0 <= i < len(order):
        if seg_label[order[i]] not in NOT_LETTERS:
            return seg_label[order[i]]
        i += step
    return None


def model_errors(model, feats, order, seg_label, seg_frames, kinds, cfg):
    """Part 1: run the model over every rest window, exactly like train.py's report does."""
    W, S, rate = cfg["window_frames"], cfg["stride_frames"], cfg["sample_rate_hz"]
    trim_rest = int(round(cfg.get("trim_rest_start_s", 0.0) * rate))
    thr, agree, classes = cfg["confidence_threshold"], cfg["agreement_windows"], cfg["classes"]

    rows = []            # one per window
    sent_by_kind = defaultdict(lambda: [0, 0])   # kind -> [segments that sent a letter, segments]
    for i, seg in enumerate(order):
        if seg not in kinds:
            continue
        idx = seg_frames[seg]
        if kinds[seg] == "post-sign rest":
            idx = idx[trim_rest:]                 # same trim as preprocess.make_windows()
        starts = list(range(0, len(idx) - W + 1, S))
        if not starts:
            continue
        X = np.stack([feats[idx[a:a + W]] for a in starts]).astype(np.float32)
        probs = model(X, training=False).numpy()
        # Below the confidence threshold the glove reports 'none' (index 0).
        out = np.where(probs.max(1) >= thr, probs.argmax(1), 0)
        prev, nxt = neighbor_letter(order, seg_label, i, -1), neighbor_letter(order, seg_label, i, +1)
        for k, o in enumerate(out):
            rows.append(dict(kind=kinds[seg], pos=k, pred=classes[o], prev=prev, next=nxt))
        # Would the glove actually SEND a letter here? (same letter N windows in a row)
        run, last, sent = 0, None, False
        for o in out:
            run = run + 1 if o == last else 1
            last = o
            sent |= bool(o != 0 and run >= agree)
        sent_by_kind[kinds[seg]][0] += sent
        sent_by_kind[kinds[seg]][1] += 1

    print(f"\n1) Model errors on rest windows (threshold {thr:.0%}, {len(rows)} windows)\n")
    print(f"   {'kind':<16}{'windows':>8}{'wrong':>7}{'rate':>7}    rest periods that would SEND a letter")
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    for kind, rs in by_kind.items():
        wrong = sum(r["pred"] != "none" for r in rs)
        sent, n = sent_by_kind[kind]
        print(f"   {kind:<16}{len(rs):>8}{wrong:>7}{wrong / len(rs):>7.0%}    {sent}/{n} ({sent / max(n, 1):.0%})")
    wrong = sum(r["pred"] != "none" for r in rows)
    print(f"   {'ALL':<16}{len(rows):>8}{wrong:>7}{wrong / max(len(rows), 1):>7.0%}")

    print("\n   Wrong windows: is the predicted letter the one signed BEFORE, the one AFTER, or neither?")
    for kind, rs in by_kind.items():
        bad = [r for r in rs if r["pred"] != "none"]
        if bad:
            c = Counter("previous" if r["pred"] == r["prev"] else
                        "next" if r["pred"] == r["next"] else "other" for r in bad)
            print(f"   {kind:<16}" + ", ".join(f"{k} {v} ({v / len(bad):.0%})" for k, v in c.most_common()))

    print("\n   Error rate by position inside the rest:")
    stride_s = S / rate
    for kind, rs in by_kind.items():
        buckets = defaultdict(lambda: [0, 0])
        for r in rs:
            # Post-sign rests are short: show each window. Others: group by second.
            b = r["pos"] if kind == "post-sign rest" else min(int(r["pos"] * stride_s), 4)
            buckets[b][0] += r["pred"] != "none"
            buckets[b][1] += 1
        parts = []
        for b in sorted(buckets):
            w, n = buckets[b]
            name = f"window {b}" if kind == "post-sign rest" else (f"{b}-{b + 1}s" if b < 4 else "4s+")
            parts.append(f"{name}: {w / n:.0%}")
        print(f"   {kind:<16}" + "   ".join(parts))


def hand_shape_after_relax(feats, order, seg_label, seg_frames, kinds, cfg):
    """Part 2: how long after RELAX does the hand still look like the letter? (flex only)"""
    rate = cfg["sample_rate_hz"]
    flex = feats[:, :len(cfg["channels"]["analog"])]       # analog channels come first
    blocks = [s for s, k in kinds.items() if k == "no-sign block"]
    if not blocks:
        print("\n2) No no-sign blocks in this session, so there is no relaxed-hand reference.")
        return
    relaxed = np.concatenate([flex[seg_frames[s][2 * rate:]] for s in blocks]).mean(0)

    bins = np.zeros((20, 2))          # 0.25 s bins covering the first 5 s after RELAX
    skipped = 0
    for i, seg in enumerate(order[:-1]):
        if seg_label[seg] in NOT_LETTERS or kinds.get(order[i + 1]) != "post-sign rest":
            continue
        letter_shape = flex[seg_frames[seg][int(0.25 * rate):]].mean(0)
        # A letter whose shape is close to a relaxed hand can't tell the two apart.
        if np.linalg.norm(letter_shape - relaxed) < 0.25:
            skipped += 1
            continue
        rest = seg_frames[order[i + 1]]
        if i + 2 < len(order) and kinds.get(order[i + 2]) == "idle wait":
            rest = np.concatenate([rest, seg_frames[order[i + 2]]])   # the rest continues
        for k, fr in enumerate(rest[:5 * rate]):
            closer_to_letter = (np.linalg.norm(flex[fr] - letter_shape)
                                < np.linalg.norm(flex[fr] - relaxed))
            bins[k * 4 // rate] += (closer_to_letter, 1)

    print("\n2) Fraction of 'rest' frames whose flex sensors are closer to the JUST-SIGNED")
    print(f"   letter than to a relaxed hand ({skipped} letters skipped: too close to relaxed)\n")
    for b in range(20):
        if bins[b, 1]:
            frac = bins[b, 0] / bins[b, 1]
            print(f"   {b / 4:4.2f}-{(b + 1) / 4:4.2f} s after RELAX: {frac:5.0%}  " + "#" * int(40 * frac))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="wearer/session, e.g. tom/s7 (use the held-out one)")
    ap.add_argument("--model", default=str(ROOT / "artifacts" / "model.keras"))
    args = ap.parse_args()

    import tensorflow as tf     # imported here so --help is instant

    cfg = load_model_config(Path(args.model).parent)   # the model's own settings
    matches = [s for s in load_sessions(ROOT / "data" / "raw", cfg, verbose=False)
               if f"{s.wearer}/{s.name}" == args.session]
    if not matches:
        raise SystemExit(f"No session {args.session} under data/raw/")
    s = matches[0]
    model = tf.keras.models.load_model(args.model, compile=False)

    feats = frames_to_features(s.df, s.calib, cfg)
    labels = s.df["label"].astype(str).to_numpy()
    segs = s.df["segment"].to_numpy()
    order = list(dict.fromkeys(segs))                     # segment ids in recording order
    seg_frames = {g: np.flatnonzero(segs == g) for g in order}
    seg_label = {g: labels[seg_frames[g][0]] for g in order}
    kinds = classify_rests(order, seg_label, seg_frames, cfg["sample_rate_hz"])

    print(f"Session {args.session}, model {args.model}")
    model_errors(model, feats, order, seg_label, seg_frames, kinds, cfg)
    hand_shape_after_relax(feats, order, seg_label, seg_frames, kinds, cfg)


if __name__ == "__main__":
    main()
