# Recording more letter sessions on the finished glove (December 14, 2026)

**For Tom, and for the agent Tom asks.** This replaces the recording steps in `HANDOFF.md` and `NEXT_STEPS.md`. Go through it top to bottom. Steps marked **(Tom)** need the glove or Tom's hands. The agent can run everything else.

## Why we need more sessions

- The model on the glove now (`final_w25`, 0.5 s window) was trained on **s3–s6 (old glove) plus s8 and s9 (finished glove)**. In the word test it got 7% of letters wrong (with a button).
- **s8 and s9 stay in the training set.** They're good data. Their only flaw is that pad **d3 was dead** (broken wire): it reads 0 in every frame. On the old glove, d3 only ever touched during **N**, so N is the one letter that lost a clue.
- Now that every pad works, new sessions give the model the finished glove **with d3 working**, and more examples of every letter. More sessions from the same glove is the biggest accuracy gain left.

## 1. Flash the data-collection firmware (Tom)

In the `glove-firmware` repo, on branch `cayden/on-glove-inference`. The clone folder must be named `glove_firmware`:

1. In `glove_firmware.ino`, set `#define DATA_COLLECTION_MODE 1`. **Don't commit this change.**
2. Flash it: `make upload PORT=/dev/cu.usbmodem101` (Mac). Find your port with `ls /dev/cu.usbmodem*`; on Windows use the COM port.

## 2. Check every sensor before each session (Tom)

From this folder, with every serial monitor closed:

```bash
.venv/bin/python glove_check.py sensors
```

Calibrate when it asks (open hand, then fist). Then check:

- [ ] Each finger goes from about 0% (open) to about 100% (fist) on its own.
- [ ] **Each pad d2–d6 shows 1 when touched and 0 when released. Check d3 especially.**
- [ ] The index finger never drops to about 0% or jumps while bending. A loose wire did this in s9.
- [ ] The rate shows about 45 Hz. Anything from 40 to 50 is fine.

If something fails, fix the glove before recording. A session with a dead sensor teaches the model the wrong thing.

**Don't move the Arduino or the sensors again.** Even a slight shift changes the readings and costs accuracy. Secure the board (tape or a strap) if it can slide.

## 3. Record the sessions (Tom)

Use the same settings as s8 and s9. Name new sessions **s10, s11, s12, …** and never reuse a name:

```bash
.venv/bin/python collect.py --port /dev/cu.usbmodem101 --wearer tom --session s10 --self-paced
```

- That's 26 letters × 5 reps, about 20–35 minutes per session.
- **Aim for at least 3 sessions (s10–s12).** More is better.
- **Take the glove off and put it back on between sessions.** This teaches the model to handle a glove that sits a little differently each time.
- At each RELAX prompt, **drop or shake the hand out fully.** Holding the letter's shape after RELAX gets labeled "no sign" and confuses the model.
- Look at the calibration spans `collect.py` prints at the start. If any finger warns about a small span, redo the calibration (it offers to).

**Optional but useful: one word session with d3 working.** It checks the new model on real spelling and adds words with N, M, S and T (the letters most likely to be confused):

```bash
.venv/bin/python collect.py --port /dev/cu.usbmodem101 --wearer tom --session fs-final --button --reps 2 \
  --words CAT CO DOG HELLO BOOK BALL SEE GOOD JAZZ NOT MAN SUN
```

Press `b` at the moment each letter is formed. Press it twice for a double letter.

## 4. Share the data

Commit the new folders under `data/raw/tom/` and push them:

```bash
git add data/raw/tom/s10 data/raw/tom/s11 data/raw/tom/s12
git commit -m "Add letter sessions s10-s12 (finished glove, all pads working)"
git push
```

Word sessions are saved in `data/words/`, which git ignores. Send those to Cayden some other way, or ask before changing `.gitignore`.

## 5. Retrain (agent or Cayden; no glove needed)

Hold out one **new** session for testing, and train on everything else. That includes s3–s9, **s8 and s9 too**, and s7, which used to be held out:

```bash
.venv/bin/python train.py --val tom/s12 --window 25 --out artifacts/next_w25
```

- `train.py` uses every session in `data/raw/` unless you pass `--sessions`. Leave that flag off so s8 and s9 stay in.
- Check `artifacts/next_w25/report.txt`: letter-only accuracy, and the **N, M, S, T** rows.
- **Optional d3 comparison:** set `ignore_pads: [d3]` in `config.yaml`, train again with `--out artifacts/next_w25_nod3`, then compare the two reports. Keep whichever is better (most likely d3 on), and set `config.yaml` back.
- Word test (if there's a word session): `.venv/bin/python word_report.py data/words/tom/fs-final --model artifacts/next_w25/model.keras`

## 6. Put the new model on the glove (Tom, with the agent)

```bash
.venv/bin/python export.py --artifacts artifacts/next_w25 --calib data/raw/tom/s12/calib.json
```

1. Copy `artifacts/next_w25/firmware/model_data.h` and `preprocess_config.h` into the `glove_firmware` folder.
2. **Set `IGNORE_PAD` in `glove_inference.cpp` to the line `export.py` prints.** The current firmware ignores d3, which was right while d3 was broken. A model trained with d3 needs the glove to send d3.
3. Set `DATA_COLLECTION_MODE 0`, then `make upload PORT=...`, and test letters in the serial monitor (`now:` and `>> AUTO-COMMIT` lines) or in the app.

## Preprocessing changes made for these sessions (12-14)

- **Flex dropouts:** a raw flex reading below 500 (`dropout_raw` in `config.yaml`) is a wire losing contact. It's now skipped during calibration and replaced by the last good reading in training, matching what the firmware already did. Without this, one dropout during calibration skews that finger for the whole session, which happened to s9's index finger.
- **`ignore_pads`** in `config.yaml` sets which pads are forced to 0 in training. It's empty by default, so every pad is used.
- Check: retraining the current model's sessions with these changes gave the same results as before (93.5% letters on s7, 7.8% letter error on the word test).
