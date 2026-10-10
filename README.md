# CONVURL audit

A reproducible audit of the **CONVURL** Urdu conversational speech dataset (38 recordings, 24.26 h,
8 kHz telephone audio, RTTM "who spoke when" annotations). The audit measures what is in the data
and checks the annotations by listening to a small, statistically chosen sample. It does **not** change
the dataset: the original release in `Conversations in the wild/` is never modified.

Full specification and verified dataset facts: [`CLAUDE.md`](CLAUDE.md).

There are two roles:

- **Perceptual Reviewer** – listens to short clips and answers multiple-choice questions.
- **Audit Engineer** – runs the pipeline, checks the clips, does a blind double review, imports results.

---

## Perceptual Reviewer guide

### Quick version

1. **One-time setup:** install Python 3, then run `python -m pip install streamlit pandas`.
2. **Start:** double-click `handoff_reviewer\review_app\run_review.bat`. A browser tab opens.
3. **In the sidebar:** choose **Perceptual Reviewer**, then a queue.
4. **For each clip:** listen, answer about the **orange TARGET** part, save. The next clip loads by itself.
5. **When finished:** zip the `handoff_reviewer\review_data` folder and send it to the Audit Engineer.

The rest of this section explains every step in detail.

### What you are doing, and why

CONVURL comes with annotations that say *who speaks when* in each recording, including where two or
three people talk at the same time ("overlap"). A computer has already measured everything that can be
measured from those files. What a computer **cannot** tell is whether the annotations match what a
person actually hears. That is your job.

You will listen to about **300 short clips** (most are 2–20 seconds) picked by the computer from the 24
hours of audio, and answer a few multiple-choice questions about each one. Your answers let the team
report, with real numbers, how reliable the annotations are, how much overlap is really audible, and
what the recordings sound like (quality, background, language mix).

You do **not** need to open the original recordings, look up timestamps, read annotation files, rename
anything or use a spreadsheet. Everything is prepared for you.

### Before you start (one time, about 10 minutes)

1. **Install Python 3** from <https://www.python.org/downloads/> if it is not already installed. On
   Windows, tick **"Add python.exe to PATH"** on the first installer screen.
2. **Install the two packages the app needs.** Open *Command Prompt* (press the Windows key, type
   `cmd`, Enter) and run:

   ```text
   python -m pip install streamlit pandas
   ```

3. **Unzip the folder** the Audit Engineer sent you (`handoff_reviewer.zip`) somewhere easy to find,
   for example your Desktop. Keep everything inside it together. Don't move or rename the files.
4. **Use headphones** in a quiet room, with the volume at a comfortable level. You'll hear more
   overlap and background detail with headphones than with laptop speakers.

### Starting the app

1. Open the `handoff_reviewer` folder, then `review_app`, and double-click **`run_review.bat`**.
2. A black window opens and, a few seconds later, a browser tab with **"CONVURL listening review"**.
   **Leave the black window open** while you work; closing it stops the app.
3. If no browser tab opens, open your browser and go to <http://localhost:8501>.
4. The first time, the browser may block automatic playback. Press the play button once and it will
   work from then on.

(On a Mac or Linux, or if the `.bat` file doesn't work: open a terminal in the `review_app` folder and run
`python -m streamlit run app.py`.)

### The screen

**Left sidebar**

| Item | What it does |
|---|---|
| **Who is reviewing?** | Choose **Perceptual Reviewer**. Always pick this; your answers are stored under this role. |
| **Queue** | Choose which set of clips to work on. Each shows your progress, e.g. `Quick Scan (12/114)`. |
| **Progress bar** | How many items in this queue you've finished. |
| **This session: N min** | A timer. After 60 minutes it reminds you to take a break. |
| **Revise a previous answer** | Opens a list of items you've already saved, so you can correct one (see below). |

**Main area, for each clip**

- The position in the queue and the **recording name** (e.g. `Recording scholar(3)`).
- A line such as *"target 3.20–6.10 s within a 9.1 s clip"*, plus where the clip sits in the full recording.
- A coloured bar: **grey = context**, **orange = TARGET**. Context is a little audio before and after
  the target so you can follow the conversation. **Answer about the TARGET only.**
- The **audio player**. It plays automatically; replay as often as you like and drag the slider to
  jump back.
- The **questions**. Nothing is pre-selected; you choose every answer yourself.
- **Notes** (optional) and the **Save** button.

Every clip shows the same label, `STANDARD_AUDIT_SAMPLE`. It is deliberately neutral and tells you
nothing about why the clip was chosen. Some clips are completely ordinary; that is on purpose.

### Suggested order of work

| Order | Queue | Items | What you judge | Rough time |
|---|---|---|---|---|
| 1 | **Quick scan** | 114 clips of 15 s (3 per recording) | Recording quality, background, language | ~1.5 h |
| 2 | **Overlap validation** | 90 short clips | Is overlapping speech audible, how many voices at once | ~45 min |
| 3 | **Deep audit** | 100 clips | Speakers and overlap first, then whether the annotation looks right | ~1.5–2 h |

Starting with the quick scan gets you used to the telephone-quality sound before the harder queues.
You can switch between queues at any time; each one remembers where you stopped.

### Queue 1 – Quick scan

Listen to the whole 15-second clip, then answer:

| Question | Choices | How to decide |
|---|---|---|
| **Recording quality** | CLEAN / MODERATE / DIFFICULT / UNCERTAIN | **Clean**: easy to follow. **Moderate**: you need some effort (some noise, a quiet or distant voice). **Difficult**: hard to follow (strong noise, distortion, voices hard to make out). |
| **Language heard** | URDU DOMINANT / URDU ENGLISH MIXED / ENGLISH DOMINANT / OTHER / UNCERTAIN | **Urdu dominant**: Urdu with at most a few English words ("system", "okay"). **Mixed**: frequent switching, whole English phrases or sentences. **English dominant**: mostly English. **Other**: another language (e.g. Punjabi, Arabic recitation). |
| **Background sounds** | NONE / MUSIC / NOISE / CROWD OR APPLAUSE / MULTIPLE / UNCERTAIN | Only count sounds that are **clearly present**. **Multiple**: more than one kind. |
| **How confident are you?** | HIGH / MEDIUM / LOW | How sure you are about this clip's answers. |

**Important:** all audio is **8 kHz telephone quality**, so every clip sounds a bit muffled and
"phone-like". That alone does **not** make a clip Difficult. Judge clarity, noise and distortion
instead.

### Queue 2 – Overlap validation

Listen to the TARGET (replay it if the overlap is quick), then answer:

| Question | Choices | How to decide |
|---|---|---|
| **Is overlapping speech audible in the TARGET?** | YES / NO / UNCERTAIN | **Yes** if at any moment two or more people speak at the same time. Short backchannels such as "haan", "ji", "acha" **count** if you can hear them over another voice. Laughter alone does not count as speech. |
| **How many speakers are clearly audible AT THE SAME TIME?** | 0 / 1 / 2 / 3+ / UNCERTAIN | The largest number of voices you hear **simultaneously**, not the total number of people in the clip. If only one person talks at a time, answer 1. |
| **How confident are you?** | HIGH / MEDIUM / LOW | |

### Queue 3 – Deep audit (two steps)

**Step 1 of 2 – listen only.** Answer from the audio alone:

| Question | Choices | How to decide |
|---|---|---|
| **How many different speakers do you hear in the TARGET?** | 0 / 1 / 2 / 3+ / UNCERTAIN | Count **distinct voices** in the target, even if they take turns. 0 = nobody speaks. |
| **Is overlapping speech audible in the TARGET?** | YES / NO / UNCERTAIN | Same rule as in the overlap queue. |
| **How confident are you?** | HIGH / MEDIUM / LOW | |

Press **Save**. Only now does the app show a **timeline picture** of the existing annotation for this
clip:

- one row per annotated speaker (`speaker_1`, `speaker_2`, …), where a bar means "the annotation says this
  person is talking here";
- the **shaded area** is the TARGET;
- bars on two rows at the same time mean the annotation says those people **overlap**.

Speaker names are just numbers within each recording; you don't need to know who is who. Compare the
picture with what you heard.

**Step 2 of 2 – judge the annotation.** Listen again if you like, then answer:

| Choice | Use it when… |
|---|---|
| **CORRECT** | The speakers and timing look right. |
| **MINOR BOUNDARY ERROR** | Right speakers, but a bar starts or ends a little early or late. |
| **WRONG SPEAKER** | Speech is given to the wrong person (e.g. one voice, but two different rows). |
| **MISSED SPEECH** | Someone audibly speaks where there is no bar. |
| **FALSE SPEECH** | There is a bar but nobody is speaking. |
| **MISSED OVERLAP** | People talk at once, but only one row has a bar. |
| **FALSE OVERLAP** | Two rows overlap in the picture, but you hear only one person at a time. |
| **UNCERTAIN** | You can't tell. |

Then choose your confidence, optionally add a note, and **Save**. If several problems apply, pick the
one that matters most and mention the others in the note.

Step 1 can't be skipped, and the picture only appears after Step 1 is saved. That way your first
answers come from your ears alone, not from what the annotation suggests.

### Saving, keyboard and notes

- Save with the button, **Ctrl+Enter**, or Enter in a text box. If a question is unanswered, the app
  tells you which one and saves nothing.
- **Tab** and the **arrow keys** move between choices, so you can answer without the mouse.
- Notes are optional and short, e.g. *"phone caller"*, *"laughter"*, *"echo"*, *"TV in background"*.
- After saving, the next item loads automatically with empty answers.

### Good practice

- **Use UNCERTAIN and LOW confidence freely.** An honest "unsure" is more useful than a guess. There
  are no expected answers and no score.
- **Answer about the target only.** Use the context just to follow the conversation.
- **Work in sessions of at most 60 minutes**, then take a break. Listening fatigue makes answers worse.
- **Don't** look at the original annotation files or search the recordings. The questions are about
  what *you* hear.
- **Don't** discuss specific clips with the Audit Engineer until both of you have finished. They
  review some of the same clips independently, and the team measures how often you agree.
- The clips are research data. Don't share them outside the project.

### Changing an answer

Open **Revise a previous answer** in the sidebar, pick the item, press **Open for revision**, answer
again, and give a short reason (e.g. *"mis-click"*, *"re-listened"*). The old answer is kept and the new
one is used. For deep-audit items you'll be warned that you've already seen the annotation, so only
fix clear mistakes in Step 1. **Never edit the files in `review_data\` by hand.**

### If something goes wrong

| Problem | What to do |
|---|---|
| No browser tab opens | Go to <http://localhost:8501> in your browser. |
| "Streamlit or pandas is not installed" | Run `python -m pip install streamlit pandas` again. |
| A clip is missing or won't play | Use **Skip this item for now** (the item comes back later) and tell the Audit Engineer. |
| A yellow warning that the queue file differs from the locked version | Stop and tell the Audit Engineer. |
| "No queue assigned to Perceptual Reviewer" | Check you unzipped the whole folder; otherwise tell the Audit Engineer. |
| The app, browser or computer crashed | Start `run_review.bat` again. Everything you saved is still there and the app reopens at the next unfinished item. |

### When you are finished

When all three queues show *Queue finished*, close the black window, then zip the
**`handoff_reviewer\review_data`** folder and send it to the Audit Engineer. It contains one file,
`review_results__perceptual_reviewer.jsonl`, with all your answers. You can also send partial results
if asked; nothing is lost.

The same guide ships inside the reviewer's zip as
[`handoff_reviewer/README_FOR_REVIEWER.md`](handoff_reviewer/README_FOR_REVIEWER.md)
(generated from this section; keep the two in sync if you edit either).

---

## Audit Engineer

### Setup (once)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest -q          # all tests should pass
```

The data location is set in `configs/audit.yaml` (`data_root`). Override it per machine with
`configs/local.yaml` or the `CONVURL_DATA_ROOT` environment variable. No ffmpeg is needed.

### Workflow

**1. Run the pipeline on the 3-recording slice first** (politics(17), scholar(1), scholar(4)):

```powershell
.venv\Scripts\python.exe -m convurl_audit run --stages inventory,audio_qc,annotations,overlap,speakers,sampling,clips --subset slice --run-name slice
```

Runs with `--run-name X` go to `outputs\_runs\X\` and never touch the real handoff folder.
`python -m convurl_audit list-stages` shows all stages.

**2. Try the app on the slice:**

```powershell
$env:CONVURL_HANDOFF_DIR = "D:\speech-fyp\outputs\_runs\slice\handoff_reviewer"
.venv\Scripts\python.exe -m streamlit run handoff_reviewer\review_app\app.py
```

**3. Full-corpus draft + sanity listen (H2, ~10 clips).** Run step 1 again with `--subset all --run-name full_draft`
(~30 s). Then open `outputs\_runs\full_draft\data\01_intermediate\sampling\h2_sanity_sample.csv`. It lists each
clip with what it *should* contain (overlap, speaker change, scholar(4) tail, quick scan, controls). Play the
clips from `outputs\_runs\full_draft\handoff_reviewer\clips\` and confirm the timing matches.
Any misalignment blocks delivery. `sampling_report.md` in the same folder shows the pool and selection per stratum.

**4. Build the real queues** for all 38 recordings (writes to `handoff_reviewer\queues` and `\clips`):

```powershell
.venv\Scripts\python.exe -m convurl_audit run --stages inventory,audio_qc,annotations,overlap,speakers,sampling,clips,review_import,reporting --subset all
```

The queues and clips are byte-identical to the `full_draft` ones you listened to (same seed, same data).
**Never re-run `sampling`/`clips` on the main run after the zip has been sent**: the app warns the reviewer
if a queue file no longer matches `queues\queue_lock.json`.

**5. Package and send.**

```powershell
.venv\Scripts\python.exe scripts\package_handoff.py
```

This writes `outputs\handoff\handoff_reviewer.zip` (~42 MB: app, README, labels, the three reviewer queues,
304 clips, an empty `review_data\` folder) and `handoff_manifest.json` (sha256 of every file). It leaves out
`double_review_queue.csv` and any saved answers. The zip is too big for most e-mail attachments: share it via
Google Drive / OneDrive and tell the reviewer to start with `README_FOR_REVIEWER.md` inside it. Keep the manifest.

**6. Blind double review (H6, ~1 h).** On your own machine, from the repo:

```powershell
.venv\Scripts\python.exe -m streamlit run handoff_reviewer\review_app\app.py
```

Choose **Audit Engineer**; you see only the `double_review` queue (45 items). Do it without looking at the
reviewer's answers, the sampling tables or the H2 list for those items. Your answers go to
`handoff_reviewer\review_data\review_results__audit_engineer.jsonl`.

**7. Import results.** When the reviewer sends back their `review_data` zip, copy
`review_results__perceptual_reviewer.jsonl` into `handoff_reviewer\review_data\` (next to your own file; never
overwrite or edit either). Then run:

```powershell
.venv\Scripts\python.exe -m convurl_audit run --stages review_import,reporting --subset all
```

This fills `outputs/tables/manual_audit_findings.parquet`, the agreement and observed-findings CSVs, and
section B of `outputs/reports/audit_summary.md`. Invalid answer lines go to
`data/01_intermediate/review_import/quarantine.jsonl` instead of failing the run; check
`data/01_intermediate/review_import/import_summary.json` for the counts. Partial files can be imported at any
time as a smoke test.

**8. Finish.** Commit the two `review_results__*.jsonl` files and the regenerated `outputs/`, and tag the
release `audit-v1`.

### Status and what is left

| Step | Status |
|---|---|
| Automated pipeline, QA checkpoints C1–C4, reproducibility gate | Done |
| Real queues and clips in `handoff_reviewer\` (step 4) | Done; identical to `full_draft` |
| Reviewer zip (step 5) | Built: `outputs\handoff\handoff_reviewer.zip` |
| **H2 sanity listen** (step 3) | **Audit Engineer, before sending** |
| **Send the zip** (step 5) | **Audit Engineer** |
| **H3–H5 reviews** (~4 h of listening) | Perceptual Reviewer |
| **H6 blind double review** (step 6, ~1 h) | **Audit Engineer** |
| **Import, final report, tag `audit-v1`** (steps 7–8) | **Audit Engineer** |
| Optional H7 repeated-speaker check | Not run (needs a decision; P2) |

### Where things are

| Path | What it holds |
|---|---|
| `data/01_intermediate/<stage>/` | Machine-readable results per stage (Parquet) + `run_manifest.json` (inputs, outputs, hashes) |
| `data/01_intermediate/inventory`, `audio_qc` | One row per recording: duration, format, sha256, zip check, audio levels, QC flags |
| `data/01_intermediate/annotations` | Every RTTM segment, structural flags, per-recording annotation summary, UEM windows |
| `data/01_intermediate/overlap` | Exact overlap timeline, overlap events, speaker-pair overlap, per-recording overlap summary |
| `data/01_intermediate/speakers` | Merged turns, per-speaker clean/overlap exposure, turn-merge sensitivity |
| `data/01_intermediate/sampling` | Internal queue table with selection reasons (never sent to the reviewer), sampling report, H2 list |
| `handoff_reviewer/` | Everything the reviewer gets: app, README, queues, clips, saved answers |
| `outputs/logs/qa/` | Independent QA report, oracle results, original-file hash baseline |
| `tests/` | Unit, fixture, real-data and integration tests |

`data/` and `handoff_reviewer/clips/` are regenerated by the pipeline and not committed.

### Rules

- Never edit files under `Conversations in the wild/`.
- Never tell the reviewer why a clip was chosen.
- Never edit `review_data/*.jsonl` by hand; corrections go through "Revise a previous answer" in the app.
