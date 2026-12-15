"""Record labeled training data from the glove over USB serial.

The firmware must be built with DATA_COLLECTION_MODE set to 1.

    python collect.py --list-ports
    python collect.py --port /dev/cu.usbmodem14101 --wearer cayden --session s1
    python collect.py --port /dev/cu.usbmodem14101 --wearer cayden --session s1 --self-paced
    python collect.py --port /dev/cu.usbmodem14101 --wearer cayden --session s1 --letters A B C --reps 3
    python collect.py --port /dev/cu.usbmodem14101 --wearer tom --session w1 --words CO OC CAT BOOK JAZZ --reps 3
    python collect.py --port /dev/cu.usbmodem14101 --wearer tom --session w3 --words CAT BOOK --reps 3 --button
    python collect.py --port fake --wearer test --session s0      # no glove: synthetic stream

Each session:
  1. Calibration: hold hand OPEN (3 s), then make a FIST (3 s) -> calib.json.
     You see the result and can redo it before continuing.
  2. For each letter x reps (shuffled): countdown, hold the sign, then relax.
     The relax period is recorded as the 'none' class.
  3. Every --none-every signs (and at the start and end), an 8 s "no sign" block:
     rest, shake out, move naturally... also recorded as 'none'. With --self-paced,
     the time spent waiting to press Enter is recorded as 'none' too.

Keys while recording (no Enter needed):
    u      undo: throw away the most recent sign and redo it next.
           Press again to go further back. Works mid-sign too (discards that attempt).
    space  pause / resume (a sign in progress is discarded and redone after resuming)
    q      quit and save everything kept so far (Ctrl+C also works)
    Enter  (only with --self-paced) start the next sign when you're ready
           (use --auto-advance instead to move on automatically, no Enter needed)

Output: data/raw/<wearer>/<session>/recording.csv + calib.json + meta.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import ROOT, calib_from_frames, load_config

# Below this many ADC counts between open hand and fist, a flex channel is probably
# unplugged or badly placed (12-bit ADC: 0..4095).
MIN_CALIB_SPAN = 100


# ----------------------------------------------------------------------------
# Reading frames from the glove
# ----------------------------------------------------------------------------
class Recorder:
    """Reads frames continuously on a background thread (so the serial buffer never
    overflows while the main thread is waiting on the user), and tags every frame with
    the segment currently being recorded. A segment = one attempt at one sign, or one
    relax period. Keeping segments separate is what makes undo exact: we delete whole
    segments, never a slice of time that could cut a sign in half."""

    def __init__(self, source, cfg):
        self.source = source
        self.n = cfg["num_features"]
        self.rows = []                 # [t_ms, label, segment, ...channels]
        self.bad_lines = 0
        self.good_lines = 0
        self._label, self._seg, self._active = None, None, False
        self._next_seg = 0
        self._lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            line = self.source.readline()
            if not line or line.startswith("#"):
                continue  # firmware comment/header lines start with '#'
            parts = line.strip().split(",")
            if len(parts) != self.n + 1:  # t_ms + channels
                self.bad_lines += 1
                continue
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                self.bad_lines += 1
                continue
            self.good_lines += 1
            with self._lock:
                if self._active:
                    self.rows.append([int(vals[0]), self._label, self._seg] + vals[1:])

    def start(self, label) -> int:
        """Begin tagging incoming frames with `label`; returns the new segment id."""
        with self._lock:
            self._label, self._seg, self._active = label, self._next_seg, True
            self._next_seg += 1
            return self._seg

    def stop(self) -> int:
        """Stop recording; returns how many frames the segment got."""
        with self._lock:
            self._active = False
            return sum(1 for r in self.rows if r[2] == self._seg)

    def drop_tail(self, segment, seconds):
        """Remove the last `seconds` of a segment (by the board's timestamps)."""
        with self._lock:
            ts = [r[0] for r in self.rows if r[2] == segment]
            if not ts:
                return
            cutoff = max(ts) - seconds * 1000
            self.rows = [r for r in self.rows if r[2] != segment or r[0] <= cutoff]

    def discard(self, segments):
        segs = set(segments)
        with self._lock:
            self.rows = [r for r in self.rows if r[2] not in segs]

    def last_t_ms(self):
        """The board timestamp (t_ms) of the newest recorded frame, or None. Used to
        stamp button presses on the glove's own clock, so they line up with the data."""
        with self._lock:
            return self.rows[-1][0] if self.rows else None

    def frames(self, segment):
        with self._lock:
            return [r for r in self.rows if r[2] == segment]


class SerialSource:
    def __init__(self, port, baud):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.ser.reset_input_buffer()

    def readline(self):
        return self.ser.readline().decode("ascii", errors="replace")


class FakeSource:
    """Synthetic 50 Hz stream so the collection flow can be tried without the glove."""

    def __init__(self, cfg):
        self.cfg, self.t0 = cfg, time.time()
        self.rng = np.random.default_rng()

    def readline(self):
        time.sleep(1 / self.cfg["sample_rate_hz"])
        ch = self.cfg["channels"]
        a = self.rng.integers(800, 3000, len(ch["analog"]))
        d = self.rng.integers(0, 2, len(ch["digital"]))
        rest = self.rng.normal(0, 0.5, 6)
        t = int((time.time() - self.t0) * 1000)
        return ",".join(map(str, [t, *a, *d, *rest.round(3)])) + "\n"


# ----------------------------------------------------------------------------
# Single-key input (no Enter) on macOS/Linux and Windows
# ----------------------------------------------------------------------------
class Keys:
    """Puts the terminal in 'cbreak' mode so single key presses arrive immediately
    and aren't echoed. Always restores the terminal on exit, even after a crash."""

    def __enter__(self):
        self._old = None
        self._win = os.name == "nt"
        if not self._win and sys.stdin.isatty():
            import termios
            import tty
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc):
        if self._old is not None:
            import termios
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def _get(self, timeout):
        """One key, or None if nothing was pressed within `timeout` seconds."""
        if self._win:
            import msvcrt
            end = time.time() + timeout
            while time.time() < end:
                if msvcrt.kbhit():
                    return msvcrt.getwch()
                time.sleep(0.02)
            return None
        import select
        r, _, _ = select.select([sys.stdin], [], [], max(timeout, 0))
        if not r:
            return None
        ch = os.read(sys.stdin.fileno(), 1).decode(errors="ignore")
        if ch == "":                    # stdin closed (e.g. piped input ran out)
            time.sleep(timeout)
            return None
        return ch

    def wait(self, seconds, accept):
        """Wait up to `seconds`; return the first key in `accept`, or None on timeout."""
        end = time.time() + seconds
        while (left := end - time.time()) > 0:
            ch = self._get(left)
            if ch is None:
                continue
            ch = "\n" if ch == "\r" else ch.lower()
            if ch in accept:
                return ch
        return None

    def wait_forever(self, accept):
        while True:
            ch = self.wait(3600, accept)
            if ch:
                return ch


# ----------------------------------------------------------------------------
# Session steps
# ----------------------------------------------------------------------------
def calibrate(rec, cfg):
    """Open hand + fist -> per-channel min/max. Shows the result and offers a redo,
    and warns about any flex channel that barely moved (unplugged / misplaced sensor)."""
    names = cfg["channels"]["analog"]
    n_a = len(names)
    while True:
        print("\n== Calibration ==")
        input("Press Enter, then hold your hand OPEN and flat.")
        simple_countdown("Open hand")
        seg_open = rec.start("_calib"); time.sleep(3.0); rec.stop()
        input("Press Enter, then make a tight FIST.")
        simple_countdown("Fist")
        seg_fist = rec.start("_calib"); time.sleep(3.0); rec.stop()

        rows = rec.frames(seg_open) + rec.frames(seg_fist)
        rec.discard([seg_open, seg_fist])  # calibration frames aren't training data
        if len(rows) < cfg["sample_rate_hz"]:
            sys.exit(f"Only {len(rows)} frames during calibration; check the port and that the "
                     f"firmware has DATA_COLLECTION_MODE 1.")
        calib = calib_from_frames(np.array([r[3:3 + n_a] for r in rows], dtype=float), cfg)

        fingers = cfg.get("finger_names", {})
        print("\n  channel  finger      min     max    span")
        weak = []
        for name, lo, hi in zip(names, calib["min"], calib["max"]):
            span = hi - lo
            finger = fingers.get(name, "?")
            flag = "   <-- barely moved: sensor connected?" if span < MIN_CALIB_SPAN else ""
            if flag:
                weak.append(f"{name} ({finger})")
            print(f"  {name:>6}   {finger:<8} {lo:7.0f} {hi:7.0f} {span:7.0f}{flag}")
        if weak:
            print(f"\n  Warning: {', '.join(weak)} changed very little between open hand and fist.")
        if input("\nEnter = accept, r + Enter = redo calibration: ").strip().lower() != "r":
            return calib


def simple_countdown(msg, secs=2):
    for i in range(secs, 0, -1):
        print(f"\r  {msg} in {i}...  ", end="", flush=True)
        time.sleep(1)
    print(f"\r  {msg} -- GO!        ", flush=True)


class Quit(Exception):
    pass


# What to do during a "no sign" block. Rotated so the model sees many different
# kinds of not-signing, not just "hand relaxing right after a letter".
NONE_PROMPTS = [
    "rest your hand in your lap or on the table",
    "shake your hand out and wiggle your fingers",
    "move your hand around naturally, like you're talking",
    "let your arm hang at your side",
    "raise your hand to signing height, but keep it relaxed (don't sign)",
    "touch your face or adjust your shirt, then rest",
]


def record_signs(rec, keys, cfg, plan, args):
    """The main loop. `queue` holds the letters still to record; `history` holds the
    kept signs (newest last) so undo can pop them off in reverse order."""
    queue = deque(plan)
    history = []                  # [(letter, [sign_segment, relax_segment]), ...]
    redone = Counter()
    total = len(plan)
    CONTROL = {"u", " ", "q"}
    none_stats = {"blocks": 0, "idle_waits": 0}
    signs_since_block = [args.none_every]   # >= none_every -> a block runs before the first sign

    def undo_last():
        if not history:
            print("  (nothing to undo yet)")
            return
        letter, segs = history.pop()
        rec.discard(segs)
        queue.appendleft(letter)  # redo it next
        redone[letter] += 1
        print(f"  UNDO: removed the last '{letter}'. You'll redo it next.")

    def pause():
        print("\n  PAUSED. space = resume, u = undo last sign, q = quit and save")
        while True:
            k = keys.wait_forever(CONTROL)
            if k == " ":
                print("  Resuming...")
                return
            if k == "u":
                undo_last()
            if k == "q":
                raise Quit

    def handle(key):
        """React to a control key pressed between signs."""
        if key == "u":
            undo_last()
        elif key == " ":
            pause()
        elif key == "q":
            raise Quit

    def none_block():
        """Record `args.none_block` seconds of deliberately NOT signing, labeled 'none'.
        Any key interrupts it; the partial block is thrown away and redone after."""
        prompt = NONE_PROMPTS[none_stats["blocks"] % len(NONE_PROMPTS)]
        print(f"\n== NO SIGN for {args.none_block:g} s: {prompt} ==")
        for i in range(2, 0, -1):
            print(f"\r  Starting in {i}...  ", end="", flush=True)
            k = keys.wait(1.0, CONTROL)
            if k:
                print()
                handle(k)
                return False
        print("\r  Go (don't sign anything)        ", flush=True)
        seg = rec.start("none")
        k = keys.wait(args.none_block, CONTROL)
        rec.stop()
        if k:
            rec.discard([seg])
            print("  (no-sign block interrupted; it will be redone)")
            handle(k)
            return False
        none_stats["blocks"] += 1
        print("  Done.")
        return True

    try:
        while True:
            if not queue:
                # All letters done: one last no-sign block, then finish. (If that
                # block is interrupted by an undo, the undone letter is back in the
                # queue and the loop simply continues.)
                if args.none_every > 0 and signs_since_block[0] > 0:
                    if not none_block():
                        continue
                    signs_since_block[0] = 0
                break

            # --- periodic "no sign" block -----------------------------------
            if args.none_every > 0 and signs_since_block[0] >= args.none_every:
                if not none_block():
                    continue
                signs_since_block[0] = 0

            letter = queue[0]
            print(f"\n[{len(history) + 1}/{total}] Next sign: {letter}")

            # --- get ready --------------------------------------------------
            if args.self_paced or args.auto_advance is not None:
                # Show the letter, then wait: for Enter (--self-paced) or for a fixed
                # time (--auto-advance). Everything else is the same in both modes.
                # The time spent waiting is real "not signing" data, so it's
                # recorded as 'none'. The last second is dropped because that's when
                # people start forming the next letter.
                idle = rec.start("none")
                if args.auto_advance is not None:
                    print("  Get ready...  (u = undo, space = pause, q = quit)")
                    key = keys.wait(args.auto_advance, CONTROL)     # None = time is up
                else:
                    print("  Keep your hand relaxed, then press Enter when ready.  "
                          "(u = undo, space = pause, q = quit)")
                    key = keys.wait_forever(CONTROL | {"\n"})
                rec.stop()
                rec.drop_tail(idle, 1.0)
                none_stats["idle_waits"] += 1
                if key in CONTROL:
                    handle(key)
                    continue
            key = None
            for i in range(2, 0, -1):
                print(f"\r  Sign {letter} in {i}...  ", end="", flush=True)
                key = keys.wait(1.0, CONTROL)
                if key:
                    break
            if key:
                print()
                handle(key)
                continue      # whatever happened, re-read the front of the queue
            print(f"\r  Sign {letter} -- GO!        ", flush=True)

            # --- hold the sign ---------------------------------------------
            hold = args.hold + (0.5 if letter in cfg["motion_classes"] else 0)
            seg = rec.start(letter)
            key = keys.wait(hold, CONTROL)
            n = rec.stop()
            if key:
                # Interrupted mid-sign: that attempt is incomplete, never keep it.
                rec.discard([seg])
                if key == "q":
                    raise Quit
                redone[letter] += 1
                print(f"  Discarded this '{letter}' attempt. Redoing it.")
                if key == " ":
                    pause()
                continue

            # --- relax (recorded as 'none') ---------------------------------
            print(f"  RELAX  ({n} frames)")
            rest_seg = rec.start("none")
            key = keys.wait(args.rest, CONTROL)
            rec.stop()
            queue.popleft()
            history.append((letter, [seg, rest_seg]))
            signs_since_block[0] += 1
            if key:
                handle(key)
    except (Quit, KeyboardInterrupt):
        print("\n\nStopped early; saving everything kept so far.")
    return history, redone, none_stats


def record_words(rec, keys, plan, button=False):
    """Capture each word as one segment with relaxed frames on both ends.

    button=True (collect.py --button) prototypes the "commit button" idea without any
    hardware: while spelling, the signer presses `b` with the other hand each time a
    letter is formed. Each press is saved as the glove's t_ms in the take's "presses"
    list in meta.json, and evaluate_words.py --trigger button reads the letter there."""
    queue = deque(plan)
    takes = []
    control = {"\n", "u", "q"}
    active = None
    try:
        while queue:
            word = queue[0]
            print(f"\n[{len(takes) + 1}/{len(plan)}] Next sequence: {word}")
            print("  Start relaxed. Enter = start, u = undo previous take, q = save and quit", flush=True)
            key = keys.wait_forever(control)
            if key == "q":
                break
            if key == "u":
                if takes:
                    undone = takes.pop()
                    rec.discard([undone["segment"]])
                    queue.appendleft(undone["expected"])
                continue

            active = rec.start("_word")
            print("  Stay relaxed until GO!", flush=True)
            key = keys.wait(1, {"u", "q"})
            presses = []
            if key is None:
                if button:
                    print(f"  {word} -- GO! Press b each time a letter is formed. "
                          "Relax, then press Enter to finish.", flush=True)
                else:
                    print(f"  {word} -- GO! Spell continuously. Relax, then press Enter to finish.", flush=True)
                while True:
                    key = keys.wait_forever(control | {"b"} if button else control)
                    if key != "b":
                        break
                    t = rec.last_t_ms()
                    if t is not None:
                        presses.append(t)
                    print(f"\r  presses: {len(presses)}/{len(word)}  ", end="", flush=True)
                if presses:
                    print()
                if key == "\n":
                    print("  Stay relaxed for one more second.", flush=True)
                    key = keys.wait(1, {"u", "q"})
            frames = rec.stop()
            if key is None and frames:
                take = {"segment": active, "expected": word, "frames": frames}
                if button:
                    take["presses"] = presses
                takes.append(take)
                queue.popleft()
                extra = f", {len(presses)} presses" if button else ""
                print(f"  Kept {word} ({frames} frames{extra}).")
                if button and len(presses) != len(word):
                    print(f"  Note: {len(presses)} presses for {len(word)} letters. "
                          "Press u to redo it if that wasn't intended.")
            else:
                rec.discard([active])
                print("  Discarded this take.")
            active = None
            if key == "q":
                break
    except KeyboardInterrupt:
        print("\nStopped early; saving completed takes.")
    finally:
        if active is not None:
            rec.stop()
            rec.discard([active])
    return takes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port, or 'fake' for a synthetic stream")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--wearer")
    ap.add_argument("--session")
    prompts = ap.add_mutually_exclusive_group()
    prompts.add_argument("--letters", nargs="*", help="subset of letters (default: all in config.yaml)")
    prompts.add_argument("--words", nargs="+", help="continuous sequences for offline evaluation; Enter starts and ends each take")
    ap.add_argument("--button", action="store_true",
                    help="word mode only: press b with your other hand each time a letter is formed "
                         "(prototype of a commit button; see evaluate_words.py --trigger button)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--hold", type=float, default=2.5, help="seconds per static sign (+0.5 for J/Z)")
    ap.add_argument("--rest", type=float, default=2.0, help="seconds of 'none' after each sign")
    pacing = ap.add_mutually_exclusive_group()
    pacing.add_argument("--self-paced", action="store_true", help="press Enter to start each sign")
    # 1.5 s is about how long Tom waited before pressing Enter in s10-s11c, so the
    # total time between signs (2 s relax + 1.5 s + 2 s countdown) stays about the same.
    pacing.add_argument("--auto-advance", type=float, nargs="?", const=1.5, metavar="SECONDS",
                        help="hands-free: show the next letter, wait SECONDS (default 1.5), then "
                             "count down automatically instead of waiting for Enter")
    ap.add_argument("--none-every", type=int, default=10,
                    help="record a no-sign block every N signs (0 = never)")
    ap.add_argument("--none-block", type=float, default=8.0, help="seconds per no-sign block")
    ap.add_argument("--list-ports", action="store_true")
    args = ap.parse_args()

    if args.list_ports:
        from serial.tools import list_ports
        for p in list_ports.comports():
            print(p.device, "-", p.description)
        return
    if not (args.port and args.wearer and args.session):
        ap.error("--port, --wearer and --session are required")

    cfg = load_config()
    if args.words and any(Path(part).name != part or part in {".", "..", ""} or "\\" in part
                          for part in (args.wearer, args.session)):
        ap.error("--wearer and --session must be single folder names in word mode")
    out = ROOT / "data" / ("words" if args.words else "raw") / args.wearer / args.session
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already exists; pick a new --session name so nothing is overwritten.")
    letters = args.letters or [c for c in cfg["classes"] if c != "none"]
    unknown = set(letters) - set(cfg["classes"])
    if unknown:
        sys.exit(f"Letters not in config.yaml classes: {sorted(unknown)}")
    words = [word.upper() for word in args.words] if args.words else []
    if args.button and not args.words:
        ap.error("--button only works with --words")
    if args.words:
        if args.reps < 1:
            ap.error("--reps must be positive in word mode")
        if any(not word or set(word) - (set(cfg["classes"]) - {"none"}) for word in words):
            ap.error("--words must contain only letters supported by config.yaml")

    src = FakeSource(cfg) if args.port == "fake" else SerialSource(args.port, args.baud)
    rec = Recorder(src, cfg)
    time.sleep(1.0)
    if rec.good_lines == 0:
        print(f"Warning: no valid data lines yet ({rec.bad_lines} unreadable). "
              f"Is the firmware built with DATA_COLLECTION_MODE 1?")

    print("Put the glove on.")
    calib = calibrate(rec, cfg)

    plan = [prompt for prompt in (words or letters) for _ in range(args.reps)]
    random.shuffle(plan)
    if words:
        print(f"\n== Recording {len(plan)} continuous takes ==")
        print("Go directly from one letter to the next at your usual pace.")
        if args.button:
            print("Button mode: press b with your other hand each time a letter is formed")
            print("(twice for a double letter, e.g. the OO in BOOK).")
        print("While recording, u discards the current take and q saves completed takes and quits.")
        with Keys() as keys:
            takes = record_words(rec, keys, plan, button=args.button)
    else:
        if args.auto_advance is not None:
            pace = f"automatic, {args.auto_advance:g} s to get ready before each countdown"
        else:
            pace = "press Enter before each sign" if args.self_paced else f"{args.hold:g} s per sign"
        print(f"\n== Recording {len(plan)} signs ({len(letters)} letters x {args.reps}, {pace}) ==")
        print("Hold each sign until it says RELAX.")
        print("Keys: u = undo last sign   space = pause   q = quit and save")
        with Keys() as keys:
            history, redone, none_stats = record_signs(rec, keys, cfg, plan, args)
    rec.running = False

    # --- save ------------------------------------------------------------------
    if words and not takes:
        print("No completed takes to save.")
        return
    cols = ["t_ms", "label", "segment"] + cfg["csv_columns"]
    df = pd.DataFrame(rec.rows, columns=cols)
    for c in cfg["channels"]["analog"] + cfg["channels"]["digital"]:
        df[c] = df[c].astype(int)
    if words:
        df = df.drop(columns="label")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "recording.csv", index=False)
    (out / "calib.json").write_text(json.dumps(calib, indent=2))
    if words:
        (out / "meta.json").write_text(json.dumps({
            "mode": "words", "wearer": args.wearer, "session": args.session,
            "recorded": datetime.now().isoformat(timespec="seconds"), "port": args.port,
            "words": words, "reps_planned": args.reps, "button": args.button, "takes": takes,
            "frames": len(df), "bad_lines": rec.bad_lines,
            "config": {k: cfg[k] for k in ("sample_rate_hz", "adc_bits", "csv_columns")},
        }, indent=2))
        print(f"\nSaved {len(df)} frames to {out}")
        print(f"Takes kept: {len(takes)}/{len(plan)}")
        return
    kept = Counter(letter for letter, _ in history)
    (out / "meta.json").write_text(json.dumps({
        "wearer": args.wearer, "session": args.session,
        "recorded": datetime.now().isoformat(timespec="seconds"),
        "port": args.port, "letters": letters, "reps_planned": args.reps,
        "hold_s": args.hold, "rest_s": args.rest, "self_paced": args.self_paced,
        "auto_advance_s": args.auto_advance,
        "kept": dict(kept), "redone": dict(redone), "none_every": args.none_every,
        "none_block_s": args.none_block, "none_stats": none_stats, "frames": len(df), "bad_lines": rec.bad_lines,
        "config": {k: cfg[k] for k in ("sample_rate_hz", "adc_bits", "csv_columns")},
    }, indent=2))

    # --- summary ---------------------------------------------------------------
    print(f"\nSaved {len(df)} frames to {out}")
    print(f"Signs kept: {sum(kept.values())}/{len(plan)}")
    short = {l: kept[l] for l in letters if kept[l] < args.reps}
    if short:
        print("Fewer reps than planned:", ", ".join(f"{l} {n}/{args.reps}" for l, n in short.items()))
    n_none = int((df["label"] == "none").sum()) if len(df) else 0
    print(f"'none' data: {n_none / cfg['sample_rate_hz']:.0f} s "
          f"({none_stats['blocks']} no-sign blocks, {none_stats['idle_waits']} idle waits)")
    if redone:
        print("Redone (undo or interrupted):", ", ".join(f"{l} x{n}" for l, n in redone.most_common()))
        print("  Letters redone often may be hard to sign consistently; watch them in the confusion matrix.")


if __name__ == "__main__":
    main()
