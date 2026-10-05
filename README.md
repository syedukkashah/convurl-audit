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

## Perceptual Reviewer

You only need the `handoff_reviewer` folder (the Audit Engineer sends it to you as a zip).

1. **One-time setup:** install Python 3, then run `python -m pip install streamlit pandas`.
2. **Start:** double-click `handoff_reviewer\review_app\run_review.bat`. A browser tab opens.
3. **In the sidebar:** choose **Perceptual Reviewer**, then a queue.
4. **For each clip:** listen → answer about the **orange TARGET** part → save. The next clip loads by itself.
5. **When finished:** zip the `handoff_reviewer\review_data` folder and send it back.

Your progress is saved after every clip, so you can stop at any time. Work in sessions of at most 60
minutes. Use "Uncertain" and "Low" confidence whenever you are unsure; there are no expected answers.
What every answer means: [`handoff_reviewer/README_FOR_REVIEWER.md`](handoff_reviewer/README_FOR_REVIEWER.md).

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
.venv\Scripts\python.exe -m convurl_audit run --stages inventory,audio_qc,annotations,overlap,speakers,sampling,clips --subset all
```

**5. Send** the `handoff_reviewer` folder to the Perceptual Reviewer as a zip (clips included).

**6. Blind double review (H6).** Open the app, choose **Audit Engineer**. You only see the
`double_review` queue (~45 items). Don't look at the reviewer's answers first.

**7. Import results.** Put the returned `review_data` files into `handoff_reviewer\review_data\`
(one `review_results__<reviewer>.jsonl` per reviewer), then run the import/reporting stages
(`review_import`, `reporting`; being built next) to get agreement statistics and the final report.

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
