"""
glove_check.py: quick hardware + model check for the ASL glove after a rebuild.

The glove must be running firmware with DATA_COLLECTION_MODE 1 (it streams CSV:
t_ms,a0,a1,a2,a3,a6,d2..d6,ax,ay,az,gx,gy,gz). Close the Arduino Serial Monitor
first: only one program can open the port at a time.

Run from inside Code/ML/asl-ml (so it can import preprocess.py and find artifacts/):

  Step 1, sensors only (no model):
    .venv/bin/python glove_check.py sensors
  Step 2, live letter predictions with the current trained model:
    .venv/bin/python glove_check.py model [--model artifacts/next_w25]

Ctrl+C to stop either mode.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import serial
import serial.tools.list_ports

sys.path.insert(0, str(Path.cwd()))  # use preprocess.py from the asl-ml folder
from preprocess import calib_from_frames, frames_to_features, load_model_config

COLS = ["t_ms", "a0", "a1", "a2", "a3", "a6", "d2", "d3", "d4", "d5", "d6",
        "ax", "ay", "az", "gx", "gy", "gz"]


def find_port() -> str:
    """Pick the first Arduino-looking USB serial port (cu.usbmodem* on a Mac)."""
    for p in serial.tools.list_ports.comports():
        if "usbmodem" in p.device or "ACM" in p.device or "COM" in p.device:
            return p.device
    sys.exit("No glove found. Plug it in, or pass --port.")


def read_frames(ser):
    """Yield one parsed frame (list of 17 floats) per CSV line; skip '#' comments."""
    while True:
        line = ser.readline().decode(errors="replace").strip()
        if not line or line.startswith("#"):
            if line.startswith("# actual rate"):
                print("\n" + line)
            continue
        parts = line.split(",")
        if len(parts) != len(COLS):
            continue  # half line at startup, or wrong firmware mode
        try:
            yield [float(x) for x in parts]
        except ValueError:
            continue


def collect(frames, seconds: float) -> np.ndarray:
    """Read frames for `seconds` and return them as an array [N, 17]."""
    out, t0 = [], time.time()
    for f in frames:
        out.append(f)
        if time.time() - t0 >= seconds:
            return np.array(out)


def countdown(msg: str, n: int = 3):
    print(msg)
    for i in range(n, 0, -1):
        print(f"  {i}...", end="", flush=True)
        time.sleep(1)
    print("  GO")


def calibrate(frames, ser, cfg) -> dict:
    """Same idea as collect.py: 3 s open hand, then 3 s fist -> per-finger min/max."""
    countdown("\nCalibration: hold your hand OPEN and flat.")
    ser.reset_input_buffer()
    open_ = collect(frames, 3.0)
    countdown("Now make a FIST.")
    ser.reset_input_buffer()
    fist = collect(frames, 3.0)
    raw = np.vstack([open_, fist])[:, 1:6]
    calib = calib_from_frames(raw, cfg)
    print("\nFinger    open   fist   span")
    for i, name in enumerate(cfg["finger_names"].values()):
        o, f = open_[:, 1 + i].mean(), fist[:, 1 + i].mean()
        warn = "   <-- small span, check this sensor" if abs(f - o) < 100 else ""
        print(f"{name:8s} {o:6.0f} {f:6.0f} {f - o:+6.0f}{warn}")
    return calib


def sensors_mode(frames, ser, cfg):
    """Live one-line readout: flex % (after calibration), pads, gravity and rotation."""
    calib = calibrate(frames, ser, cfg)
    lo, hi = np.array(calib["min"]), np.array(calib["max"])
    names = [n[:5] for n in cfg["finger_names"].values()]
    print("\nLive view. Bend each finger alone, touch each pad, tilt/rotate the hand.")
    print("flex: 100% = straight, 0% = fully bent | pads: 1 = touching | acc in g | gyro in deg/s\n")
    rate_t, rate_n = time.time(), 0
    hz = 0.0
    for f in frames:
        rate_n += 1
        if time.time() - rate_t >= 2:
            hz, rate_t, rate_n = rate_n / (time.time() - rate_t), time.time(), 0
        flex = np.clip((np.array(f[1:6]) - lo) / np.maximum(hi - lo, 1), 0, 1) * 100
        flex_s = " ".join(f"{n}:{v:3.0f}%" for n, v in zip(names, flex))
        pads = "".join(str(int(x)) for x in f[6:11])
        print(f"\r{flex_s} | pads d2-d6:{pads} | acc {f[11]:+.2f} {f[12]:+.2f} {f[13]:+.2f}"
              f" | gyro {f[14]:+6.0f} {f[15]:+6.0f} {f[16]:+6.0f} | {hz:4.1f} Hz  ",
              end="", flush=True)


def model_mode(frames, ser, model_dir: Path):
    """Run the trained Keras model on a sliding 1 s window, like the glove will."""
    cfg = load_model_config(model_dir)
    import tensorflow as tf  # slow import (~10 s), so only in this mode
    print("Loading model...")
    model = tf.keras.models.load_model(model_dir / "model.keras")
    classes = cfg["classes"]
    rate = cfg["sample_rate_hz"]
    n = cfg["window_frames"]                 # frames per window at 50 Hz
    win_ms = n * 1000.0 / rate               # window length in ms
    thr, agree = cfg["confidence_threshold"], cfg["agreement_windows"]

    calib = calibrate(frames, ser, cfg)
    print(f"\nSign letters and hold each ~2 s. Window {win_ms / 1000:.1f} s, "
          f"threshold {thr:.2f}, needs {agree} agreeing predictions.")
    print("Top 3 guesses -> what the glove would send | pads touching | "
          "flex % (thumb index middle ring pinky)\n")

    buf = deque()                            # raw frames from the last window + margin
    recent = deque(maxlen=agree)
    last_pred_t = 0.0
    sent = "-"
    ser.reset_input_buffer()
    for f in frames:
        buf.append(f)
        # Keep slightly more than one window of board time in the buffer.
        while buf and buf[-1][0] - buf[0][0] > win_ms + 200:
            buf.popleft()
        # Predict as often as the glove does (inference_every_frames).
        now = time.time()
        if now - last_pred_t < cfg["inference_every_frames"] / rate or buf[-1][0] - buf[0][0] < win_ms:
            continue
        last_pred_t = now
        # Resample the last 1 s to exactly 50 Hz, the same way preprocess.resample_to_rate does
        # (the board may stream at ~33 Hz): interpolate continuous channels, take the most recent
        # reading for the on/off pads.
        raw = np.array(buf)
        t = raw[:, 0]
        new_t = t[-1] - win_ms + (np.arange(n) + 1) * (1000.0 / rate)
        df = pd.DataFrame({c: np.interp(new_t, t, raw[:, i]) for i, c in enumerate(COLS)})
        prev = np.clip(np.searchsorted(t, new_t, side="right") - 1, 0, len(t) - 1)
        for i in range(6, 11):
            df[COLS[i]] = raw[prev, i]
        x = frames_to_features(df, calib, cfg)[None].astype(np.float32)
        probs = model(x, training=False).numpy()[0]
        k = int(probs.argmax())
        guess = classes[k] if probs[k] >= thr else "none"
        recent.append(guess)
        if len(recent) == agree and len(set(recent)) == 1:
            sent = recent[0]
        top3 = np.argsort(probs)[::-1][:3]
        top_s = "  ".join(f"{classes[j]:>4s} {probs[j]:.2f}" for j in top3)
        # Show the sensors next to the guess, so a wrong letter can be traced to a pad or
        # finger: pads that touched at any point in this window, and the latest flex %
        # (thumb index middle ring pinky; 100 = straight, 0 = fully bent).
        pads = " ".join(COLS[i] for i in range(6, 11) if raw[:, i].any()) or "none"
        flex = " ".join(f"{100 * v:3.0f}" for v in x[0, -1, :5])
        print(f"\r{top_s} -> {sent:>4s} | pads: {pads:<14s} | flex%: {flex}  ", end="", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["sensors", "model"])
    ap.add_argument("--port")
    ap.add_argument("--model", default="artifacts", help="folder with model.keras (default artifacts)")
    args = ap.parse_args()

    port = args.port or find_port()
    print(f"Opening {port}")
    ser = serial.Serial(port, 115200, timeout=1)
    frames = read_frames(ser)
    first = next(frames)  # waits until real CSV frames arrive
    print("Receiving CSV frames. Firmware is in data-collection mode.")
    try:
        if args.mode == "sensors":
            sensors_mode(frames, ser, load_model_config(Path(args.model)))
        else:
            model_mode(frames, ser, Path(args.model))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
