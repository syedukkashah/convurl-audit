# CONVURL listening review: guide for the Perceptual Reviewer

This folder is everything you need. Unzip it anywhere (for example your Desktop), keep the files together, and follow the steps below.

## Quick version

1. **One-time setup:** install Python 3, then run `python -m pip install streamlit pandas`.
2. **Start:** double-click `handoff_reviewer\review_app\run_review.bat`. A browser tab opens.
3. **In the sidebar:** choose **Perceptual Reviewer**, then a queue.
4. **For each clip:** listen, answer about the **orange TARGET** part, save. The next clip loads by itself.
5. **When finished:** zip the `handoff_reviewer\review_data` folder and send it to the Audit Engineer.

The rest of this section explains every step in detail.

## What you are doing, and why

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

## Before you start (one time, about 10 minutes)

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

## Starting the app

1. Open the `handoff_reviewer` folder, then `review_app`, and double-click **`run_review.bat`**.
2. A black window opens and, a few seconds later, a browser tab with **"CONVURL listening review"**.
   **Leave the black window open** while you work; closing it stops the app.
3. If no browser tab opens, open your browser and go to <http://localhost:8501>.
4. The first time, the browser may block automatic playback. Press the play button once and it will
   work from then on.

(On a Mac or Linux, or if the `.bat` file doesn't work: open a terminal in the `review_app` folder and run
`python -m streamlit run app.py`.)

## The screen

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

## Suggested order of work

| Order | Queue | Items | What you judge | Rough time |
|---|---|---|---|---|
| 1 | **Quick scan** | 114 clips of 15 s (3 per recording) | Recording quality, background, language | ~1.5 h |
| 2 | **Overlap validation** | 90 short clips | Is overlapping speech audible, how many voices at once | ~45 min |
| 3 | **Deep audit** | 100 clips | Speakers and overlap first, then whether the annotation looks right | ~1.5–2 h |

Starting with the quick scan gets you used to the telephone-quality sound before the harder queues.
You can switch between queues at any time; each one remembers where you stopped.

## Queue 1 – Quick scan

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

## Queue 2 – Overlap validation

Listen to the TARGET (replay it if the overlap is quick), then answer:

| Question | Choices | How to decide |
|---|---|---|
| **Is overlapping speech audible in the TARGET?** | YES / NO / UNCERTAIN | **Yes** if at any moment two or more people speak at the same time. Short backchannels such as "haan", "ji", "acha" **count** if you can hear them over another voice. Laughter alone does not count as speech. |
| **How many speakers are clearly audible AT THE SAME TIME?** | 0 / 1 / 2 / 3+ / UNCERTAIN | The largest number of voices you hear **simultaneously**, not the total number of people in the clip. If only one person talks at a time, answer 1. |
| **How confident are you?** | HIGH / MEDIUM / LOW | |

## Queue 3 – Deep audit (two steps)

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

## Saving, keyboard and notes

- Save with the button, **Ctrl+Enter**, or Enter in a text box. If a question is unanswered, the app
  tells you which one and saves nothing.
- **Tab** and the **arrow keys** move between choices, so you can answer without the mouse.
- Notes are optional and short, e.g. *"phone caller"*, *"laughter"*, *"echo"*, *"TV in background"*.
- After saving, the next item loads automatically with empty answers.

## Good practice

- **Use UNCERTAIN and LOW confidence freely.** An honest "unsure" is more useful than a guess. There
  are no expected answers and no score.
- **Answer about the target only.** Use the context just to follow the conversation.
- **Work in sessions of at most 60 minutes**, then take a break. Listening fatigue makes answers worse.
- **Don't** look at the original annotation files or search the recordings. The questions are about
  what *you* hear.
- **Don't** discuss specific clips with the Audit Engineer until both of you have finished. They
  review some of the same clips independently, and the team measures how often you agree.
- The clips are research data. Don't share them outside the project.

## Changing an answer

Open **Revise a previous answer** in the sidebar, pick the item, press **Open for revision**, answer
again, and give a short reason (e.g. *"mis-click"*, *"re-listened"*). The old answer is kept and the new
one is used. For deep-audit items you'll be warned that you've already seen the annotation, so only
fix clear mistakes in Step 1. **Never edit the files in `review_data\` by hand.**

## If something goes wrong

| Problem | What to do |
|---|---|
| No browser tab opens | Go to <http://localhost:8501> in your browser. |
| "Streamlit or pandas is not installed" | Run `python -m pip install streamlit pandas` again. |
| A clip is missing or won't play | Use **Skip this item for now** (the item comes back later) and tell the Audit Engineer. |
| A yellow warning that the queue file differs from the locked version | Stop and tell the Audit Engineer. |
| "No queue assigned to Perceptual Reviewer" | Check you unzipped the whole folder; otherwise tell the Audit Engineer. |
| The app, browser or computer crashed | Start `run_review.bat` again. Everything you saved is still there and the app reopens at the next unfinished item. |

## When you are finished

When all three queues show *Queue finished*, close the black window, then zip the
**`handoff_reviewer\review_data`** folder and send it to the Audit Engineer. It contains one file,
`review_results__perceptual_reviewer.jsonl`, with all your answers. You can also send partial results
if asked; nothing is lost.
