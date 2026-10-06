# QA report: checkpoint C4 + reproducibility gate (independent QA agent)

Date: 2026-10-06. Scope: the whole automated pipeline (inventory → reporting), A7's `review_import/` and
`reporting/`, the hardening fixes (L1, L2, L4, L5, L6, N1, N2), and the §28 definition of done. All reviews were
read-only. I wrote only:
- `tests/integration/test_reproducibility.py` and `tests/integration/test_reporting_vs_oracle.py`
- this report
- three run folders: `outputs/_runs/repro_a`, `outputs/_runs/repro_b` (fresh full runs), and
  `outputs/_runs/qa_import` (a scratch copy of repro_a with **SIMULATED** review records)

Nothing was written to the main `handoff_reviewer/`, and nothing under `Conversations in the wild/`.
Severity scale: BLOCKER / HIGH / MEDIUM / LOW.

Full test suite: `.venv\Scripts\python.exe -m pytest -q` gives **682 passed, 61 skipped, 2 xfailed in 181 s**. The
2 xfails are findings R1 and R2 below, written as strict-variant tests.

## 1. Checks

| # | Check | Result | Numbers |
|---|---|---|---|
| G1 | Two from-scratch full runs (all 9 stages, `--subset all`) | PASS | repro_a 37.3 s, repro_b 33.6 s wall-clock (first to last log line, plus about 1 s interpreter start). Both exit 0. Each run hashes everything from scratch (its own sha256 cache) |
| G2 | repro_a vs repro_b, every file | PASS (2 LOW) | 475 files in each run, same file set. **464 byte-identical**; `pipeline.log` skipped (timestamps); 9 run manifests equal after removing `timing` once the run name and `config_sha256` are normalised (R2); `clips_manifest.parquet` differs only by the run folder name in `clip_path`/`timeline_path` (R1). **0 other mismatches** |
| G3 | Reviewer-facing artifacts, no tolerance | PASS | All 409 handoff files (4 queue CSVs + `queue_lock.json` + 304 WAV + 100 timeline PNG) byte-identical, as are 9 report files and 8 figures (PNG bytes identical, so no pixel fallback was needed). The 10 `outputs/tables` Parquet files have equal `frame_content_hash` |
| G4 | repro_a vs existing `full_draft` | PASS | 409/409 handoff files byte-identical. `queue_internal` content hash equal. `sampling_report.csv/.md` and `h2_sanity_sample.csv` byte-identical. `clips_manifest` differs only by run name (R1) |
| G5 | repro_a vs main run (`data/01_intermediate`, `outputs/tables`) | PASS | 25/25 tables content-hash equal. The main run has no `sampling`/`clips` yet (not promoted), so those 2 were not compared. `measured_findings.csv`, `research_readiness.md`, the 5 agreement CSVs and all 8 figures are byte-identical to main. `audit_summary.md` / `observed_findings.csv` differ only by the queue-size line and the queue-completion rows (main has no queues yet), which is expected |
| O1 | Original release unchanged | PASS | 48/48 files re-hashed: sha256 and size equal `original_hashes.json`, no extra files. `git status -- "Conversations in the wild"` is clean (the files are tracked) |
| M1 | `measured_findings.csv` vs bitmap oracle, row by row | PASS | **126 of 133 rows recomputed independently, 0 mismatches**. Covers inventory, audio format, zip CRC (zlib on all 38 WAVs), provenance, segments, identical groups, flags (incl. RTTM_BEYOND_UEM severities LOW 18 / MEDIUM 15), UEM/tail/gap ranges, speakers, exposure buckets, imbalance, turns at 0/0.1/0.25/0.5 s with the inclusive ≤ rule, overlap FULL+UEM, bins, 12 per-cell counts, pairwise (247 of 780), top pair. The 7 rows the oracle cannot derive (audio-QC verdicts, header-frame match, invalid-segment count, DIGITAL_SILENCE) are checked against the tables / §0. One half-way rounding (politics(16) UEM gap 0.055 s → 0.05 vs 0.06) is float noise, so ranges are compared within ±0.01 |
| M2 | Report markdown | PASS (LOW R4) | Every `MEAS-xxx` cited in both reports exists. Sections A/B/C are separate, every C item is tagged INFERRED with its evidence, B says "pending", every `[OBSERVED …]` tag in research_readiness says "pending", and no OBS id appears while NO_REVIEWS. All §24 questions (diarization 6, transcription 5, unlearning 6, extension 6) are answered. Provenance gaps (missing `CONVURL.zip`, no licence/README/transcripts, empty `Speaker Profiles/`) are stated in both reports |
| M3 | 6 required figures (§23), read visually and recomputed | PASS | Recording-duration histogram (politics 4/7/2/6/1, scholar 1/12/4/…/1 per 5-min bin), speaker-duration medians 5.4 / 6.6 min (131/115 occurrences), speakers-per-recording counts, overlap-ratio lollipop (scholar(1) 19.17 % → scholar(11) 0.42 %, corpus line 7.52 %), event-duration bars (2spk 0/17/216/757/902/239, 3spk 0/0/0/18/51/34), exactly-k hours (politics 10.60/0.99/0.03 h, scholar 11.14/0.66/0.08 h). All match the oracle. Axes are labelled and the half-open bins are stated |
| M4 | `outputs/tables` has every §23 table and validates against `schemas.py` | PASS | recordings, segments, annotation_flags, speaker_occurrences, overlap_events, pairwise_overlap, manual_audit_findings (plus turns, overlap_recording_summary, audio_qc_flags). Headline sums agree with the oracle |
| H1 | Human-path round trip (SIMULATED, `outputs/_runs/qa_import`) | PASS | See §3 |
| K1 | Hardening fixes | PASS | See §4 |

## 2. Findings

No BLOCKER, HIGH or MEDIUM findings. The pipeline is deterministic, the measured report agrees with the oracle,
and the import, agreement and observed-finding path computes correctly.

**R1 (LOW). The run folder name leaks into `clips_manifest.parquet`.**
`src/convurl_audit/clips/stage.py:143-145` stores `clip_path` / `timeline_path` (and `source_audio_path`) through
`paths.rel_to_repo`. The repo-first rule in `common/paths.py:53-58` gives
`outputs/_runs/<run>/handoff_reviewer/clips/...` for a run inside the repo. The run name therefore sits in a
table, not relative to `<output_root>`.
- *Scenario:* `frame_content_hash` of the same clips differs between runs (repro_a ≠ repro_b ≠ full_draft). The
  `clips` and `reporting` manifests' hashes differ with it. A run folder copied or promoted elsewhere carries
  clip paths that point back to the old run folder. Nothing reads these paths today: the app uses the CSV
  `clip_file`, and the clips stage only uses them for skip-if-unchanged. So there is no wrong output.
- *Fix:* store clip and timeline paths relative to the handoff dir (e.g. `clips/deep/D0001__....wav`, as in
  the queue CSV), or relative to the effective run root `paths.output_root(cfg)`. Then drop the xfail in
  `test_reproducibility.py::test_clips_manifest_strictly_identical`.

**R2 (LOW). `config_sha256` depends on `run_name`.**
`src/convurl_audit/common/config.py:69` hashes the merged config with only `data_root` normalised. `--run-name`
is an override, so repro_a and repro_b have different config hashes (808ca069… vs 5fbf1934…) for identical
analysis settings.
- *Scenario:* you cannot use "same config hash" to show that the main run and a draft run used the same
  settings, which is exactly the comparison the H2 → promotion step relies on.
- *Fix:* also replace `run_name` (and `output_root`) with tokens in the canonical JSON. Both are recorded
  separately in every manifest. Then drop the xfail `test_config_hash_run_invariant`.

**R3 (LOW, cosmetic). The `observed_findings.csv` value type flips.**
In `src/convurl_audit/reporting/observed.py:128`, OBS-001 prints `0` when there are no queues and `0.0` when
queue-completion rows (floats) are present. This makes the main and run reports differ by more than the
expected rows.
- *Fix:* cast the `value` column to float in `_Obs.frame`, or keep item counts as Int64.

**R4 (LOW). Report traceability nits** (the numbers are correct, the citations are not):
- `reporting/reports.py:185`: the scholar range "UEM ends 1.79-23.67 s before the WAV end" cites
  [MEAS-046, MEAS-048]. It should cite MEAS-050, and MEAS-047 for the politics range in the same line.
- `reports.py:195`: the "Structural flags …" line cites no IDs (MEAS-039 to MEAS-045).
- `reports.py:355`: "Highest overlap ratios: politics(12)/speaker_4 64 %, politics(20)/speaker_8 55 %,
  scholar(1)/speaker_3 49 %" has no measured-finding row of its own; it cites MEAS-119. The oracle confirms
  63.7 / 54.7 / 49.0 %. *Fix:* add `top_speaker_overlap_ratio_{1..3}` rows, or cite
  `speaker_occurrences.parquet` explicitly.
- `reports.py:368`: "Is 3+ speaker overlap rare? **Yes**" is a judgement tagged only [MEASURED]. Add [INFERRED],
  as the "domains narrow" line already does.

**R5 (LOW, housekeeping). Stale and simulated run folders.** `outputs/_runs/report_demo` (A7's SIMULATED demo,
with an older 121-row measured_findings layout) and my `outputs/_runs/qa_import` (SIMULATED) both sit in
`outputs/_runs`. Both are clearly labelled "SIMULATED REVIEW DATA - DEMO ONLY", and the tests handle them.
Don't zip `outputs/_runs` for anyone. Delete both after C4 if you like.

### Still-open earlier LOW items
- **L3** `schemas._dtype_ok` still rejects float64-with-NaN for nullable int64 columns. Stages cast to Int64, so
  this is harmless.
- **L9** `io.write_csv` has no BOM, so Excel garbles non-ASCII in reviewer CSVs. None are present today.
- **L10** There is no UNANNOTATED_HEAD check. The largest head is 3.06 s, so this is harmless.
- **N3** Random-speech inclusion probability is approximately self-weighting.
- **N4** The double-review prefix reveals the origin queue. This is inherent.
- **N6** Very short control targets (min 0.11 s), unchanged from C3. The queues are byte-identical to full_draft.

Resolved since C3:
- **L7**: CLAUDE.md §12/§23 now name `review_results__{reviewer_id}.jsonl`.
- **M2 (C3)**: README step 4 builds the real queues with a `main` run into `handoff_reviewer/`, which has the app
  and README.

## 3. Human-path round trip (SIMULATED)

`outputs/_runs/qa_import` is a copy of repro_a with a `review_data/SIMULATED` marker and two JSONL files written
by `make_sim_reviews.py` (seed 4242, in my scratchpad). I then ran `review_import,reporting` on that run.

| Input constructed | Expected | Imported result |
|---|---|---|
| PR: 30 deep (BLIND+FINAL), 15 overlap, 6 quick; AE: 45 double_review (30 BLIND+FINAL, 15 SINGLE) | 51 PR rows + 45 AE rows | 96 rows; schema-valid |
| FINAL revision chain orig → rev1 (WRONG_SPEAKER) → rev2 (MISSED_OVERLAP) | effective = rev2, num_revisions 2 | `final_record_id` = rev2, MISSED_OVERLAP, 2 |
| BLIND revision with `POST_REVEAL:` reason that flips overlap NO → YES | effective YES; agreement uses the original NO; flagged | `overlap_present` YES, `agree_overlap_present` NO, `blind_original_record_id` = original, `blind_revised_post_reveal` True |
| 1 torn JSON line + 1 garbage line | quarantined | 2 × "malformed JSON line" |
| AE record in `deep_audit` | quarantined | "audit_engineer is not assigned to queue deep_audit" |
| PR FINAL revision pointing to a BLIND record | quarantined | "supersedes record … of a different item/stage" |
| 1 exact duplicate line | ignored and counted | `exact_duplicate_lines` 1 |
| Totals | 164 lines read / 159 valid / 4 quarantined | 164 / 159 / 4; `simulated: true` |

- **Cohen's kappa, recomputed by me**: overlap_present, full variant, from the raw JSONL, using the PR's first
  non-revision BLIND/SINGLE against the AE double_review answers. n = 45, p_o = 0.844444, **κ = 0.705882**.
  `agreement_summary.csv` gives n 45, 0.844444, 0.705882 (bootstrap CI 0.513 to 0.873). This is an exact match.
- **Wilson interval, recomputed by me**: headline error rate (random_speech_control, UNCERTAIN excluded), k = 3,
  n = 10, p = 0.300000, **95 % CI [0.107791, 0.603222]**. `observed_findings.csv` OBS-006 gives the same values,
  an exact match.
- **Labelling**: `audit_summary.md` shows "Human-evidence status: **SIMULATED**" and the banner "SIMULATED REVIEW
  DATA - DEMO ONLY" twice. `observed_findings.csv` `data_status` = SIMULATED. Empty overlap cells report "no
  items", never a rate, and borrowed items are reported under their own bin (N1).

## 4. Hardening verification

| Item | Check | Result |
|---|---|---|
| L1 | `rel_to_repo` with data_root outside the repo gives `<data_root>/wav/wav/a.wav`, and `resolve_stored` inverts it. Output_root outside the repo gives `<output_root>/handoff_reviewer/q.csv`. No absolute paths in the repro tables or manifests | FIXED (but see R1 for in-repo runs) |
| L1/N2-config | `config_sha256` is equal for two different `data_root` values. Manifests record `data_root` | FIXED (but see R2 for run_name) |
| L2 | `assert_injective(["politics(17)","politics-17"])` raises ValueError, and it is called in `inventory/stage.py:65` | FIXED |
| L4 | `test_all_malformed_rows_are_not_missing_rttm` passes: `rttm_seen` (`checks.py:303`) includes unparseable rows | FIXED |
| L5 | `test_flag_id_collision_is_disambiguated` passes. Disambiguation is deterministic (`checks.py:141-152`) | FIXED |
| L6 | Monkeypatched `os.replace` raising PermissionError twice: `write_json` succeeds on attempt 3. The final failure message says "close it and re-run" (`io.py:49-60`) | FIXED |
| N1 | 12 per-cell event counts (MEAS-122 to MEAS-133) mark the empty 3spk < 1 s cells. Observed findings never compute a rate on an empty cell | FIXED |
| N2 | "merged when gap ≤ g" appears in every turn row note, in the summary table header, and in INFERRED item 5 | FIXED |

## 5. Definition of done (§28)

| §28 item | Status | Evidence |
|---|---|---|
| Pipeline runs from the original CONVURL files | DONE | One command runs all 9 stages in about 35 s. The original release is unchanged (O1) |
| Full corpus characterization | DONE | `recordings`/`segments`/`audio_qc_flags`; 126 of the 133 measured findings verified against the oracle (M1) |
| Speaker / turn statistics | DONE | `speaker_occurrences` (246), `turns` (8,479 at g = 0), turn sensitivity (C3 S1–S6, C4 M1) |
| RTTM-derived overlap analysis | DONE | `overlap_events` (2,234), `pairwise_overlap` (247 pairs), FULL+UEM summaries, exact cs |
| Structural annotation flags | DONE | `annotation_flags` (OUT_OF_BOUNDS 1, RTTM_BEYOND_UEM 33, …); different-speaker overlap not flagged |
| Perceptual Reviewer queues | DONE (draft) → PENDING-HUMAN (H2) | 114/100/90 + 45 double review in full_draft = repro_a = repro_b. Promotion to the main `handoff_reviewer/` (README step 4) waits for the AE's H2 listen |
| Short pre-generated review clips | DONE (draft) | 304 WAV + 100 timelines, byte-identical across 3 runs, sample-exact (C3 K1) |
| Fast review application | DONE | `handoff_reviewer/review_app/` (Streamlit, resume, append-only, blind-then-reveal); loads the draft handoff (C3 A1) |
| Imported human findings | PENDING-HUMAN | Import path verified end to end with SIMULATED data (§3); main `manual_audit_findings` is empty (NO_REVIEWS) |
| Agreement results | PENDING-HUMAN | κ / percent agreement / bootstrap verified (§3); needs the AE's blind double review (H6) and the PR's answers |
| Final tables / figures / report inputs | DONE (measured) / PENDING-HUMAN (observed) | All §23 tables, 6+2 figures and 5 report files exist and are oracle-consistent; sections B and OBSERVED are pending reviews |
| PR works without navigating the raw dataset | DONE (by design) | Neutral `STANDARD_AUDIT_SAMPLE` label, pre-cut clips, no stratum leakage (C3 L1–L3) |
| AE workflow: run, inspect QC, send, double review, import, regenerate | DONE except the human steps | Run/inspect/import/regenerate verified. Send (after H2) and double review (H6) are human |

## 6. Go / no-go

**GO** for promoting the queues to the main handoff **after the Audit Engineer's H2 sanity listen** of the 10
clips in `outputs/_runs/full_draft/data/01_intermediate/sampling/h2_sanity_sample.csv`. The H2 list does not
overlap the double-review set (C3 H1).

Reproducibility is proven: two fresh runs and full_draft produce byte-identical queues, `queue_lock.json`, clips and
timelines. So the clips the AE listens to in full_draft are exactly what README step 4 (a `main` run) will write
into `handoff_reviewer/`. After promotion:
1. Run `review_import,reporting` once, so the main `audit_summary.md` shows the queue sizes.
2. Check that `handoff_reviewer/queues/queue_lock.json` equals full_draft's.

R1 to R5 are LOW and do not block delivery. R1 and R2 are worth fixing before the final report, so that the run
manifests are run-name independent.
