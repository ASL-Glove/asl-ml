# Next steps: group work session plan (written Dec 4, 2026)

**Goal:** the glove spells words. The signer forms each letter and commits it with a small **push** (hand forward and back). J and Z commit with their own movement. Letters appear in Owen's app.

Each step has an owner (a suggestion; change as needed), what it needs, and a **done when** condition we can check.
- 🧤 = needs the glove and Tom.
- 💻 = laptop only.

For the reasoning behind the design, see `HANDOFF.md` (Tom's step-by-step) and `docs/HANDOFF-2026-12-02.md` (full background).

---

## Where we are (Dec 4)

| Piece | Status |
|---|---|
| Letter model | Trained on Tom's data and tested on a held-out session: **98.4% of letters correct**, relaxed hand read as a letter **~4%**. Laptop only. |
| Word spelling | Fully automatic decoding missed most letters (59–93% letter error). A **button prototype** (laptop key) is built but untested on real signing. The **push detector isn't built yet**. |
| Firmware | Still a placeholder: no model on the glove. Normal mode samples at 5 Hz with no accelerometer, but the model expects 50 Hz with the accelerometer. |
| Data rate | Every recording so far is ~33 Hz; the fix (glove-firmware PR #2) has never been flashed. |
| App | Receives one letter at a time over BLE (Owen, Dec 2). No format change needed for this plan. |

---

## Before the session (each person, ~30 min)

| # | Task | Owner | Done when |
|---|---|---|---|
| P1 | Merge asl-ml PRs **#2, then #3** into `tom/continuous-fingerspelling` | Tom | Tom's branch has `HANDOFF.md` and `NEXT_STEPS.md` |
| P2 | **Fix the firmware build.** `main` renamed the sketch to `glove_firmware.ino`, but Arduino requires the sketch to match its folder, and a normal clone is named `glove-firmware`, so **it fails to compile** ("main file missing from sketch"). Pick one: rename the file back, or everyone clones into a folder named `glove_firmware`. | Owen + Cayden | A fresh clone compiles with `make build` / `arduino-cli compile` |
| P3 | Update firmware PR #2 (50 Hz serial fix) so it merges with the new `main` | Cayden | GitHub shows PR #2 as mergeable |
| P4 | Get a **TensorFlow Lite Micro** library compiling in the firmware with our exported model (`python export.py` → `artifacts/firmware/*.h`) | Cayden | The firmware compiles with the model included; flash and RAM use are written down (budget: ~600 KB flash, ~190 KB RAM) |

---

## During the session (in order; some tracks run in parallel)

### Track A: data (Tom, 🧤, ~45 min). Do this first; Track C depends on it.

| # | Task | Done when |
|---|---|---|
| A1 | Flash PR #2 with `DATA_COLLECTION_MODE 1` and read the rate in the Serial Monitor (`HANDOFF.md` step 2) | Rate reads **~50 Hz** (or the actual number is written down) |
| A2 | Record **w3**: button session (`HANDOFF.md` step 3) | `data/words/tom/w3/` exists, about 15 takes |
| A3 | Record **w4**: push session, pressing `b` at each push (`HANDOFF.md` step 3b). J and Z: no push. | `data/words/tom/w4/` exists, about 15 takes |
| A4 | Share w3/w4 with the group (commit `data/words/` or copy the files over) | The laptop doing Track C has the files |

### Track B: model on the glove (Cayden + Owen, 💻, then 🧤 to test). Can start right away.

| # | Task | Done when |
|---|---|---|
| B1 | Normal mode samples exactly like data collection: **50 Hz**, same channels in the same order, 12-bit ADC, accelerometer included | Compiles in both modes; the serial rate check reads ~50 Hz on the glove |
| B2 | Port the preprocessing to C (`preprocess_config.h`: calibration min/max, scaling, clipping) | For one recorded window, C output = Python output (checked on the laptop) |
| B3 | Ring buffer of the last 1 s (50 frames); run the model every 10 frames (5 times a second) | On the glove, holding a letter prints the right letter over serial; inference time is measured (must be well under 200 ms) |
| B4 | Calibration: bake Tom's calibration into the firmware (`export.py --calib data/raw/tom/s7/calib.json`) | The glove reads letters for Tom without a laptop |

### Track C: push detector (Cayden, 💻, needs w4 from A3)

| # | Task | Done when |
|---|---|---|
| C1 | Score w3 with the button: `python evaluate_words.py data/words/tom/w3 --trigger button` | We know the best case for "read the letter at the commit moment" |
| C2 | Build the push detector (`evaluate_words.py --trigger push`): a short out-and-back burst of movement, low wrist rotation, a cooldown between pushes; read the letter from just **before** the push | **Proposed target:** detects ≥ 95% of pushes (checked against the `b` presses) with ≤ 1 false push per word |
| C3 | J/Z path: the model emits J/Z directly when confident; pushes during a J/Z movement are ignored; ZZ = two traces | JAZZ decodes correctly in most w4 takes |
| C4 | Score w4 end to end and compare with the button (w3) | Letter error rate written down for both |

### Track D: put it together (everyone, 🧤)

| # | Task | Done when |
|---|---|---|
| D1 | Port the push detector and J/Z rule into the firmware (after B3 and C2) | Pushing after a letter sends exactly one letter over BLE |
| D2 | App check (Owen) | Letters appear in the app as they're committed |
| D3 | **End-to-end test:** Tom spells CAT, DOG, BOOK, JAZZ, HELLO × 3 on the glove | Letter error rate measured on the glove. **Proposed target: ≤ 10%** |

---

## After the session (if time allows)

- **Spaces between words:** a pause or a hand drop inserts a space.
- **Autocorrect** against a word list in the app.
- **On-glove calibration** (open hand + fist) for other wearers.
- More training data: a second signer, and recordings at a real 50 Hz.

## Rules

- Work on branches and open PRs; never push to `main` or force-push.
- Committed firmware has `DATA_COLLECTION_MODE 0`.
- Don't change the sample rate, channels, or ADC bits without the team agreeing: that means re-recording everything.
- If the BLE format needs to change, agree with Owen first.
