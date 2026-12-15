# HANDOFF: next steps for Tom (December 3, 2026)

> **Update, December 14:** the current task is recording more letter sessions on the finished glove. Follow **`RECORDING.md`** instead of the steps below. Everything below is older background.

**For the agent reading this:** Tom will ask you what he should be doing. Use this file to answer.

1. Work out which step Tom is on, using the checks in **"Where is Tom?"**. Run them yourself; don't ask Tom to.
2. Tell Tom the **next unfinished step only**, in plain words: what to do, why, and the exact commands. Then wait for him to finish it before moving on.
3. **Run the commands yourself** when they don't need the glove (git, training, evaluation, compiling). Steps that need the glove plugged in, or Tom's hands, are Tom's. Tell him exactly what to do and what to look for.

This was written by Cayden, working with Claude Code. Cayden can't record training data (Tom is the one who knows ASL), so these steps are mostly Tom's.

---

## Background (tell Tom this if he asks "what changed?")

- Cayden reviewed Tom's `tom/continuous-fingerspelling` branch and built on it in two PRs: asl-ml **#2** and **#3**.
- **The old "25% false letters" was mostly a labeling problem.**
  - After the RELAX prompt, Tom's hand stays in the letter's shape for a second or two, but those frames were labeled "no sign".
  - Training now skips them. Letter accuracy rose to **98.4%** (held-out session s7). False letters on a truly relaxed hand are about **4%**.
- **The automatic word decoder is unlikely to get good enough in time.** It needs each letter held about 1.4 s, and it missed most letters in Tom's w1/w2 word takes.
  - So there's now a **commit-button prototype**: Tom signs a letter, and his other hand presses `b` on the laptop to say "this one". The model only has to recognize the handshape at that moment, which it does well.
  - It's a laptop key for now, to test the idea before any hardware is added.
- **The likely final design is a push gesture, not a button** (Cayden, Dec 4). After forming a static letter, the signer moves the hand **forward and back**. The glove detects that with the motion sensor and reads the handshape from just *before* the push. Two pushes = a double letter.
  - **J and Z don't use a push.** Their own movement is the commit, and the model recognizes them directly.
  - The button test still matters: it shows whether "read the letter at the commit moment" works, before push detection is added.
- **Every recording so far (s6, s7, w1, w2) was made at ~33 Hz instead of 50 Hz.** The firmware fix (glove-firmware PR #2) has never been flashed.
- Full details, numbers, and reasoning: the "Update: review and next steps" section at the end of `docs/HANDOFF-2026-12-02.md`. Read it if Tom asks "why" questions.

---

## Where is Tom? (run these checks, in order)

Run them from the `asl-ml` folder. The first step whose check fails is the one to give Tom.

| Step | Check | Done when |
|---|---|---|
| 1. PRs merged | `git fetch -q && git merge-base --is-ancestor e6a2b8e origin/tom/continuous-fingerspelling && echo merged` | prints `merged` |
| 2. Firmware at 50 Hz | `gh pr view 2 --repo ASL-Glove/glove-firmware --json state -q .state` | `MERGED`, or Tom says he flashed it and saw ~50 Hz |
| 3. Button session recorded | `cat data/words/tom/w3/meta.json \| grep '"button": true'` | the file exists and contains `"button": true` |
| 3b. Push session recorded | `cat data/words/tom/w4/meta.json \| grep '"button": true'` | the file exists and contains `"button": true` |
| 4. Trained and scored | `ls artifacts/config_used.yaml artifacts/w35/config_used.yaml` | both exist, and you've run both evaluations in step 4 |
| 5. Reported to Cayden | ask Tom | Tom has sent Cayden the results and answers |

If `gh` isn't logged in, ask Tom whether glove-firmware PR #2 is merged, and whether he saw `# actual rate: 50.0 Hz` on the board.

---

## Step 1: merge the two asl-ml PRs into Tom's branch

**Why:** they contain the label fix, the button prototype, and the training options the later steps use.

1. Merge on GitHub, in this order (#3 builds on #2). **Ask Tom before merging; he reviews and merges.**
   - https://github.com/ASL-Glove/asl-ml/pull/2: rest-label fix and review notes
   - https://github.com/ASL-Glove/asl-ml/pull/3: button prototype, `train.py --val/--window`, and this file
2. Then update Tom's local copy:
   ```bash
   git switch tom/continuous-fingerspelling
   git pull
   ```
   Before pulling, check `git status`. If Tom has uncommitted changes, ask him what to do with them; don't discard anything.

## Step 2: flash the 50 Hz firmware and check the rate (needs Tom and the glove)

**Why:** recordings should come in at the 50 Hz the model expects. The training code can stretch 33 Hz data to fit, but real 50 Hz data is better, and this fix has never been confirmed on the board.

1. In the `glove-firmware` repo: `git fetch && git switch cayden/fast-serial` (this is glove-firmware PR #2).
2. In `glove-firmware.ino`, set `#define DATA_COLLECTION_MODE 1`.
3. You can check that it compiles: `arduino-cli compile -b arduino:mbed_nano:nano33ble <path-to>/glove-firmware`
4. **Tom** uploads it to the glove. If the upload fails, double-tap the board's reset button and upload again.
5. **Tom** opens the Serial Monitor at **115200** baud. Every 5 seconds a line like `# actual rate: 50.0 Hz` should appear among the CSV lines.
   - **About 50 Hz:** the fix works. Tom can approve and merge glove-firmware PR #2. Ask him first.
   - **Still about 33 Hz, or another value:** tell Tom to send the number to Cayden. Recording can still go ahead (step 3), because the training code resamples it.
   - Note: since Dec 2, glove-firmware `main` has Owen's changes, including the sketch renamed to `glove_firmware.ino` and a `Makefile`. GitHub may show PR #2 as conflicting until Cayden updates it. **Flash the `cayden/fast-serial` branch as it is** for this check; the conflict doesn't affect the test.
6. **Tom must close the Serial Monitor before step 3**, because only one program can use the port. The board must stay in `DATA_COLLECTION_MODE 1` for recording.
7. Don't commit the `.ino` with mode 1. Committed firmware must have `DATA_COLLECTION_MODE 0`.

## Step 3: record one button session (needs Tom and the glove)

**Why:** this tests the commit-button idea on real signing.

**Tom must run this in his own terminal, not through you.** The recorder reads single key presses from a real terminal, which an agent's command tool can't provide. Give him the commands:

```bash
python collect.py --list-ports
python collect.py --port <port from the list> --wearer tom --session w3 --words CAT DOG BOOK JAZZ HELLO --reps 3 --button
```

What to tell Tom:
- **Calibration** comes first: open hand, then a fist, as usual.
- **For each take:** start with your hand relaxed and press Enter. At **GO!**, spell the word at your normal pace.
- **Each time a letter is formed, press `b` with your other hand.** For a double letter (the OO in BOOK, the LL in HELLO), press `b` twice.
- When the word is done, **fully drop or shake out your hand**, then press Enter, and stay relaxed for one more second.
- The screen counts presses. **If he missed or added a press, he presses `u` to redo that take.** `q` saves and quits early.
- It takes about 15 takes and roughly 10 minutes.

When it finishes, check that `data/words/tom/w3/meta.json` exists and that each take has a `"presses"` list.

## Step 3b: record one push session (needs Tom and the glove; same sitting as step 3)

**Why:** this is data for building the **push detector**, the likely final design. Cayden and Claude will write the detector and tune it on these takes. Pressing `b` at each push tells us exactly when each push happened, so the detector can be checked against it.

Tom runs this in his own terminal:
```bash
python collect.py --port <port> --wearer tom --session w4 --words CAT DOG BOOK JAZZ HELLO --reps 3 --button
```

What to tell Tom:
- **After forming each static letter, push your hand forward and back** (small and quick), **and press `b` at the same moment** with your other hand.
- **Double letters:** two pushes (and two `b` presses).
- **J and Z: no push and no `b`.** Just sign their normal movement. For the ZZ in JAZZ, trace Z twice.
- Because J and Z get no press, the press count shown for JAZZ will be **2 for 4 letters**, and that's correct. For the other words, the count should equal the number of letters.
- Same as before: relax fully at the end of each take, and use `u` to redo a take.

You can't score w4 yet; the push detector doesn't exist. Just check that `data/words/tom/w4/meta.json` exists.

## Step 4: train and score (you can run all of this)

**Why:** this measures how well "sign + press" works, and compares a 1.0 s window with a shorter 0.7 s window. The shorter one lets Tom press sooner after forming a letter.

```bash
python train.py --val tom/s7
python evaluate_words.py data/words/tom/w3 --trigger button

python train.py --val tom/s7 --window 35 --out artifacts/w35
python evaluate_words.py data/words/tom/w3 --trigger button --model artifacts/w35/model.keras
```

Each training run takes about a minute. Use Tom's usual Python environment; his earlier handoff mentions a Conda env named `asl-glove`.

**How to read the output:**
- One line per take: the expected word, what was read, and the confidence of each press.
- At the end: exact matches, letter error rate, and counts of extra, missed, and wrong letters.

For comparison, the old automatic decoder had a 59% letter error rate on w1 and 93% on w2. If many presses read the *previous* letter, try `--press-offset-ms 150`, which reads a little after the press. If the hand jolts when pressing, try `--press-offset-ms -150`, which reads a little before. Report what helped.

`artifacts/` isn't tracked by git, so a fresh checkout always needs these training runs before evaluating.

## Step 5: report back to Cayden

Help Tom write a short message to Cayden with:

1. **The final summary lines of both evaluations:** exact matches, letter error rate, extra/missed/wrong. Also any offset that helped.
2. **The 50 Hz result** from step 2.
3. **Roughly how long Tom held each letter before pressing**, and whether pressing felt workable.
4. **Tom's decisions:**
   - **Push gesture:** did forward-and-back feel natural and quick enough to use for every letter? Any letters where it felt awkward (for example ones where the hand points down or sideways, like P, Q, G, H)?
   - **Double letters:** are two pushes OK, or does something else feel more natural in ASL?
   - **J and Z:** confirm that signing them with no push felt right.
   - **Can word recordings be committed to git?** `data/words/` is currently ignored, so Cayden can't rerun the w1/w2/w3 results. If Tom says yes, remove `data/words/` from `.gitignore` and commit the folders on a branch with a PR.

---

## Rules (also in section 7 of `docs/HANDOFF-2026-12-01.md`)

- **Work on a branch and open a PR. Never push to `main` and never force-push.**
- **Ask Tom before:** merging anything; changing the BLE format (it affects Owen's app); changing `sample_rate_hz`, channels, or `adc_bits` (that forces re-recording); deleting or rewriting any recording; committing `data/words/`.
- Window, stride, trims, thresholds, and the model can change without re-recording.
- The core on-glove work (TFLite Micro library, 50 Hz sampling in normal mode, the C port of the preprocessing; Phase 2 in `docs/HANDOFF-2026-12-01.md`) is needed whatever trigger is chosen, so it can start anytime. Only the commit logic (push or button) waits for step 5. Coordinate with Cayden so the two of you don't both build it.

## After step 5

The whole team plan (who does what, in what order, and when each step counts as done) is in `NEXT_STEPS.md`.

Next, Cayden builds the push detector offline on w4 (`evaluate_words.py --trigger push`) and compares it with the button results on w3. Then the model, the decoder, and the push detector go onto the glove. `docs/HANDOFF-2026-12-02.md` has more background.
