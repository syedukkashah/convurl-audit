# CONVURL listening review: how to do it

You will listen to short clips (usually under 20 seconds) and answer a few multiple-choice
questions about each one. You never need to open the original recordings, look up
timestamps or edit any spreadsheet. Everything is prepared for you.

## Quick start

1. Double-click `review_app\run_review.bat`.
2. In the sidebar choose **Perceptual Reviewer**, then a queue.
3. Listen, answer about the **orange TARGET** part, save. The next clip loads by itself.
4. Stop whenever you like; progress is saved after every clip.
5. When all queues are done, zip the `review_data` folder and send it to the Audit Engineer.

The rest of this page explains each step and every answer.

## Starting

1. One-time setup: install Python, then in a terminal run `python -m pip install streamlit pandas`.
2. Double-click `review_app\run_review.bat`. A browser tab opens with the review app.
   Keep the black window open while you work. Close it when you are done.
3. In the left sidebar, choose **Perceptual Reviewer** and pick a queue. The app opens at
   the first item you have not finished. Your progress is saved after every item, so you can
   stop at any time and pick up where you left off.

## The loop for every item

**Play → answer → save → the next item loads by itself.**

- The clip starts playing automatically (press play if your browser blocks it). Replay as often as you like.
- The bar under the title shows the clip: grey = context, **orange = TARGET**.
  **Answer about the TARGET only.** The context is there so you can follow what is going on.
- Nothing is pre-selected. Click one answer per question (or use Tab and the arrow keys).
- Save with the button, **Ctrl+Enter**, or Enter in the notes box. If you missed a question,
  the app tells you which one and saves nothing.
- Every clip has the same neutral label, `STANDARD_AUDIT_SAMPLE`. That label tells you nothing about the clip.

**Deep audit items have two steps.** In step 1 you answer from the audio alone. When you
save, the existing annotation picture appears and you judge it in step 2. Step 1 can't be
skipped, and the picture only appears after step 1 is saved. That way your first answers
come from your own ears.

## What the answers mean

| Question | Answers |
|---|---|
| Recording quality | **Clean**: easy to follow. **Moderate**: needs some effort. **Difficult**: hard to follow (noise, distortion, distant or very quiet voices). **Uncertain**. |
| Language heard | **Urdu dominant**: Urdu, maybe a few English words. **Urdu English mixed**: frequent switching. **English dominant**: mostly English. **Other**: another language. **Uncertain**. |
| Background sounds | **None**: only voices. **Music**, **Noise**, **Crowd or applause**: clearly present. **Multiple**: more than one of these. **Uncertain**. |
| Is overlapping speech audible? | **Yes**: at some point two or more people talk at the same time (short "haan"/"ji" over another voice counts). **No**. **Uncertain**. |
| How many speakers? | **0 / 1 / 2 / 3+ / Uncertain**. In overlap items, count voices heard *at the same time*. In deep audit items, count the *different* voices in the target. |
| Does the existing annotation look right? | **Correct**: speakers and timing look right. **Minor boundary error**: right speakers, edges a bit off. **Wrong speaker**: speech given to the wrong person. **Missed speech**: audible speech that isn't annotated. **False speech**: annotated speech where nobody talks. **Missed overlap**: people talk at once but only one is annotated. **False overlap**: annotated as simultaneous but it isn't. **Uncertain**. |
| Confidence | **High / Medium / Low**: how sure you are of this item's answers. |
| Notes | Optional. Keep them short, e.g. "phone caller", "laughter", "echo". |

**Important:** all audio is 8 kHz telephone-band, so every clip sounds a bit "phone-like" and muffled.
That alone does **not** make a clip Difficult. Judge clarity, noise and distortion instead.

**Use Uncertain and Low confidence freely.** An honest "unsure" is more useful than a guess.
There are no expected answers.

## Sessions

Work in sessions of **at most 60 minutes**, then take a break. Listening fatigue makes the
answers worse. The sidebar shows how long the current session has lasted.

## Changing an answer

Open **Revise a previous answer** in the sidebar, pick the item, answer again, and give a short
reason (e.g. "mis-click", "re-listened"). The old answer is kept and the new one replaces it.
Please **never edit the files in `review_data\` by hand.**

## If something goes wrong

- A clip is missing or won't play: tell the Audit Engineer. Use the **Skip this item for now** button (the item comes back later).
- A yellow warning about the queue file: stop and tell the Audit Engineer.
- The app or computer crashed: just start it again. Everything you saved is still there.

## When you are finished

Send the whole **`review_data`** folder (zip it) to the Audit Engineer.
