# asl-ml

Training pipeline for the ASL glove's letter classifier.

The model is trained here on a laptop with TensorFlow. It's then converted to a small int8 model that runs on the Arduino Nano 33 BLE Sense Rev2 with **LiteRT for Microcontrollers** (TensorFlow Lite Micro).

```
glove (DATA_COLLECTION_MODE 1) --USB--> collect.py --> data/raw/
data/raw/ --> train.py --> artifacts/model.keras --> export.py --> model_data.h --> firmware
```

## Setup

Needs Python 3.10–3.12.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Try it without the glove

```bash
.venv/bin/python synth.py       # fake sessions -> data/synthetic/
.venv/bin/python train.py --data data/synthetic
.venv/bin/python export.py      # -> artifacts/firmware/model_data.h
```

Accuracy on the fake data is meaningless. It only proves the pipeline works.

## Recording real data

1. In `glove-firmware.ino`, set `#define DATA_COLLECTION_MODE 1` and upload.
2. Find the port: `.venv/bin/python collect.py --list-ports`
3. Record a session:
   ```bash
   .venv/bin/python collect.py --port <port> --wearer <name> --session s1
   ```
   - The script first calibrates: you hold your hand open, then make a fist. Then it prompts each letter in random order.
   - Hold each sign until it says **RELAX**.
   - Add `--self-paced` to press Enter before each sign instead of following a timer.
   - Or add `--auto-advance` to go hands-free: it shows the next letter, waits 1.5 s (`--auto-advance 3` waits 3 s), then counts down. Undo, pause and quit work the same.
   - Every 10 signs (and at the start and end) there's an 8 s **NO SIGN** block. Do what it says (rest, shake out, move naturally) **without signing**. These teach the model what "not signing" looks like.
     With `--self-paced`, keep your hand relaxed while waiting to press Enter; that time is recorded as "not signing" too.
4. Take the glove off, put it back on, and record `s2`, `s3`, and so on.
   - Training needs **at least 2 sessions**, because one is held out to test on.
   - More sessions and more wearers give a better model.

Keys while recording (no Enter needed):

| Key | Action |
|---|---|
| `u` | Undo the last sign and redo it. Press again to go further back. |
| `space` | Pause / resume |
| `q` | Quit and save |

Recordings go in `data/raw/<wearer>/<session>/` and **are committed to git**, so pull to get everyone's sessions and push to share yours.

- **Use your own name for `--wearer`** (`tom`, `cayden`, ...), never a shared name like `me`. Each person then only ever adds files under their own folder, so recordings never clash.
- `collect.py` refuses to overwrite an existing session, so just number your sessions `s1`, `s2`, ...
- `data/synthetic/` and `artifacts/` (trained models and reports) are **not** tracked. They're regenerated locally and would otherwise conflict every time someone trains.

## Recording continuous fingerspelling

After uploading the data-collection firmware, close Serial Monitor and run:

```bash
python collect.py --port /dev/cu.usbmodem101 --wearer tom --session w1 --words CO OC CAT DOG BOOK JAZZ --reps 3
```

Use the port shown by `python collect.py --list-ports`. Calibrate as usual. Start
each take with your hand relaxed and press Enter. At **GO!**, fingerspell the full
sequence at your natural pace, moving directly from one letter to the next. Relax
after the last letter, press Enter, and stay relaxed for the final second.

Press `u` during a take to retry it, or between takes to undo the previous one.
Press `q` to quit and save completed takes. Re-seat the glove and use `--session w2`
for a second session you can hold out when evaluating the decoder.

Takes are saved locally under `data/words/<wearer>/<session>/`. Each take has one
segment ID in `recording.csv`. The expected sequence is stored once per take in
`meta.json`, and the session calibration is in `calib.json`. These recordings are
for offline evaluation. The isolated-letter trainer reads from `data/raw/`.

With a trained `artifacts/model.keras`, replay word takes locally:

```bash
python evaluate_words.py data/words/tom/w1 data/words/tom/w2
```

To try the **commit button** idea without any hardware, add `--button` when
recording. While spelling, press `b` with your other hand each time a letter is
formed (twice for a double letter). Then score it with `--trigger button`:

```bash
python collect.py --port /dev/cu.usbmodem101 --wearer tom --session w3 --words CAT BOOK JAZZ --reps 3 --button
python evaluate_words.py data/words/tom/w3 --trigger button
```

The evaluator uses the window, confidence, and agreement settings the model was
trained with (`config_used.yaml` next to the model, written by `train.py`). It prints the decoded string for each take, then exact matches
and letter edits for each session. Use `w1` to refine the decoder and reserve
`w2` for comparing the resulting setup.

## Training and exporting

Choose the held-out session with `--val` so results stay comparable as sessions are
added, and try other window lengths with `--window` (no re-recording needed):

```bash
python train.py --val tom/s7
python train.py --val tom/s7 --window 35 --out artifacts/w35   # 0.7 s window
```

```bash
.venv/bin/python train.py                  # uses data/raw/
.venv/bin/python export.py --calib data/raw/<wearer>/<session>/calib.json
```

- `train.py` writes `artifacts/report.txt` (accuracy and the most common mix-ups) and `artifacts/confusion.png`.
- `export.py` writes `artifacts/firmware/model_data.h` and `preprocess_config.h` for the firmware.

## Files

| File | Purpose |
|---|---|
| `config.yaml` | Settings shared by every script: sample rate, window length, channels, letters, finger mapping. Changing the sample rate, window, or channels means re-recording. |
| `collect.py` | Records labeled sessions from the glove. |
| `preprocess.py` | Turns raw readings into model inputs. **The firmware must use the same math.** |
| `train.py` | Defines, trains, and evaluates the model (a small 1D CNN). |
| `export.py` | Converts the trained model to int8 LiteRT and generates the C headers. |
| `synth.py` | Generates fake sessions for testing. |

## Inputs (16 per reading, 50 readings per second)

| Columns | Sensor | Scaled to |
|---|---|---|
| `a0 a1 a2 a3 a6` | Flex: thumb, index, middle, ring, pinky | 0–1, using that session's calibration |
| `d2`–`d6` | Contact pads | 0 or 1 |
| `ax ay az` | Accelerometer, g (hand orientation) | ÷ 4 |
| `gx gy gz` | Gyroscope, deg/s (hand rotation) | ÷ 2000 |
