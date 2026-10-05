# QA report — checkpoint C3 (independent QA agent)

Date: 2026-10-05. Scope: A3 `speakers/`, A5 `sampling/` + `clips/` (run folder `outputs/_runs/full_draft/`, and the
3-recording `slice` run), the review app's `review_core.py` against the full_draft handoff, and a re-check of the Day-1
findings. All reviews were read-only. The only things I wrote were my own tests, this report, and a
reproduction run in `outputs/_runs/qa_repro/`.
Severity scale: BLOCKER / HIGH / MEDIUM / LOW.

Test run: `.venv\Scripts\python.exe -m pytest tests/oracle tests/integration -q` gives **181 passed, 29 skipped in
27 s**. The skips are tables without `*_cs/*_sec` pairs, plus "no invalid segments".

## 1. Checks

| # | Check | Result | Numbers |
|---|---|---|---|
| S1 | A3 per-speaker total / clean / overlap vs bitmap oracle, exact cs, 246 occurrences | PASS | 0 mismatches. Σ 91,384.92 / 78,246.22 / 13,138.70 s |
| S2 | 2-speaker vs 3+ exposure per speaker | PASS | 0 mismatches. 2spk + 3plus = overlap for every speaker |
| S3 | turns.parquet at gap 0 vs oracle runs (exact intervals) | PASS | 8,479 turns, every segment in exactly one turn |
| S4 | Turn counts at sensitivity gaps 0 / 0.1 / 0.25 / 0.5 s, QA's own merging | PASS | 8,479 / 6,237 / 5,634 / 5,314 (A3's claim confirmed); per-recording num/short/long turns match |
| S5 | num_overlap_events, num_unique_co_speakers, dominance rank, speech share, mean/median turn | PASS | 0 mismatches. Identity fields all null |
| S6 | Same checks on the slice and full_draft speaker tables | PASS | slice (3 rec) and full_draft identical to oracle |
| D1 | Determinism: full pipeline rerun `qa_repro` vs `full_draft` | PASS | 4 queue CSVs + queue_lock byte-identical; queue_internal byte-identical; 304 WAV + 100 PNG byte-identical; sampling_report / h2 list identical |
| Q1 | Strata and stated counts | PASS | quick 3×38; deep 30/5/8/12/8/12/8/8/9 = 100; overlap 48 (2spk) + 30 (3spk) + 6 + 6 = 90 |
| Q2 | Controls in every rate-estimating queue | PASS | deep 35 controls, overlap 12. Quick scan is a characterization queue with no annotation-error rate, so it has no controls |
| Q3 | review_ids unique and contiguous | PASS | 304 unique; Q0001–Q0114, D0001–D0100, O0001–O0090 |
| Q4 | double_review ⊂ deep ∪ overlap | PASS | deep 30 (10 controls), overlap 15 (3 controls); DR CSV rows identical to originating rows |
| L1 | Leakage: stratum/reason words in handoff file names, CSV/JSON content, PNG bytes | PASS | 0 hits over 47 word list × 409 files; CSV columns = HANDOFF_QUEUE exactly |
| L2 | PNG titles (3 read visually) | PASS | title = recording + clip time only; timeline shown only after the blind answer |
| L3 | review_id order vs stratum | PASS | first 10 deep IDs span 6 strata (max 4 random_speech); Spearman(order, stratum code) 0.009 deep / 0.067 overlap / −0.017 quick; vs is_control −0.02 / 0.10 |
| C1 | Overlap targets inside one oracle event, right speaker count and bin, target = event start..min(end, +6 s) | PASS | 78/78. 3spk targets are 100 % 3-active (min 115 cs) |
| C2 | Speaker-change and clean controls contain no overlap; clean = 1 speaker throughout; change has ≥ 2 speakers | PASS | 12/12 overlap queue, 12/12 deep speaker-change |
| C3 | Quick-scan windows ≥ 80 % speech, inside their third, 1-s grid, after the 60 s intro | PASS | min speech fraction 85.7 %, 0 fallbacks; inclusion_prob = 1/#qualifying windows recomputed exactly |
| C4 | scholar(4) / scholar(18) tails in deep, inside the tail | PASS | D0030, D0062 (0 speech cs) |
| C5 | Random speech controls in speech; non-speech controls and gap/tail items silent | PASS | speech coverage 0.83–1.00; 5 + 8 items with 0 speech cs |
| C6 | Pool sizes + inclusion_prob recomputed per cell (domain × overlap tertile / domain) | PASS | all overlap bins (17/216/757/902/239; 18/51/34), deep overlap 2131/103, speaker change 1718 (±1.5 s) / 1608 (±2 s), clean 3122, short/long turns 1059/803, non-speech gaps 482; every item's prob exact |
| K1 | Clip samples vs source WAV slice (seeded 36 in the test + 45 in exploration) | PASS | int16 arrays equal, 8 kHz mono PCM_16, sha256 = manifest, frames = cs×80 |
| K2 | Clip/target times CSV ↔ manifest ↔ queue_internal; target_in_clip offsets | PASS | context exactly 2.0 s deep (4 sides clamped at audio start/end), 1.5 s overlap, 0 quick |
| K3 | Every clip_file/timeline_file exists; no orphan files | PASS | 304 WAV + 100 PNG, set equal to CSV references |
| A1 | review_core loads full_draft handoff (env CONVURL_HANDOFF_DIR) | PASS | 114/100/90/45 items parse; PR sees 3 queues, AE sees double_review |
| A2 | queue_lock hashes | PASS | all 4 present and matching (`queue_lock_mismatch` False) |
| W1 | Reviewer workload vs plan | PASS (estimate) | see §3: PR ≈ 3.6–4.1 h vs 4.5 h plan; AE ≈ 0.7 h blind + H2 vs 1.3 h |
| R1 | Day-1 contract + immutability tests | PASS | contracts extended to all run folders and the handoff CSVs; 48 original files unchanged |

## 2. Findings

No BLOCKER. Every number checked against the oracle is correct, and every check in §1 passes.

### HIGH

**H1. The H2 sanity-listen list un-blinds the Audit Engineer on 3 double-review items.**
`src/convurl_audit/sampling/report.py:118-124` (`h2_sample`) picks from all of `internal` with no
`in_double_review` filter. In full_draft, `h2_sanity_sample.csv` contains **D0002 (random speech control), D0004
(speaker-change item) and D0030 (scholar(4) tail)**, and all three are in the double-review subset. The H2 list shows
the stratum, a "what to check" hint and the RTTM activity line-up.
*Scenario:* the Audit Engineer does H2 first (as §17/§28 order it) and later reviews those same 3 clips "blind" for H6.
That is 3/45 = 6.7 % of the agreement subset, including one of the 10 deep controls, answered with knowledge of
the stratum and the RTTM. This breaks §13.4 ("neither reviewer should see the other's decision first") in spirit and
biases the agreement estimate.
*Fix:* in `h2_sample`, filter with `srt = srt[~srt["in_double_review"]]`. Add a test asserting
`set(h2.review_id) ∩ set(double_review) = ∅`. Regenerate the full_draft sampling outputs: queues and clips do
not change, because h2 is computed after selection. Until this is fixed, the AE must not listen to D0002/D0004/D0030 in
H2. Alternatively, A7 drops them from the agreement statistics and says so.

### MEDIUM

**M1. Target duration is a side channel for the controls in the overlap queue (and partly in deep).**
`src/convurl_audit/sampling/queues.py:30` (`SPK_CHANGE_HALF_CS` gives fixed 3.00 s / 4.00 s targets) and
`pools.py` `clean_regions` (6.00 s cap). Target start/end are shown in the CSV, the clip file name and the app.
- Overlap queue: all 6 `control_speaker_change` targets are exactly 3.00 s. Only one other item (out of 84) is
  3.00 s, so a 3.00 s target means P(control) = 6/7. In addition, 5/6 `control_clean` targets are exactly 6.00 s, a
  value they share only with the 9 capped ≥5 s events.
- Deep: all 12 `speaker_change_no_overlap` targets are exactly 4.00 s (shared with 4 LONG_INTERNAL_GAP edge items).
  All 30 random-speech controls are exactly 8.00 s (shared with long_turn and gap/tail items, so this is less
  informative).

*Scenario:* over 90 items the reviewer notices that "the 3-second ones never have overlap", and their answers to
those (and to the real 3 s overlap item) become expectation-driven. This is the bias §14 tries to avoid. No word
leaks, but the blinding is weaker than the review_id shuffle suggests.
*Fix:* draw control target lengths from the empirical length distribution of the non-control targets of the same
queue, seeded per candidate. For speaker-change targets, use asymmetric seeded half-widths, e.g. 0.8–2.5 s each
side, so the change is not always at the exact centre. Alternatively, round all displayed target times to 0.1 s and
add a small seeded jitter (±0.3 s) to the context padding. Document the remaining channel in the sampling report.

**M2. The delivery path is not yet a self-contained handoff.**
`outputs/_runs/full_draft/handoff_reviewer/` contains only `queues/` and `clips/`. There is no `review_app/`,
`README_FOR_REVIEWER.md` or `review_data/`. The repo's `handoff_reviewer/` has the app and README but no queues or
clips. `run_review.bat` does not set `CONVURL_HANDOFF_DIR`, so double-clicking it opens the empty main handoff.
*Scenario:* the full_draft folder is zipped and sent, and the reviewer has no app. Or the app is started from the repo
and shows no queues.
*Fix:* for delivery, either rerun `sampling,clips` with run_name `main` (writing into `handoff_reviewer/`), or add a
documented copy step that copies `review_app/` and the README into the run's handoff folder. Re-verify
`queue_lock.json` afterwards (my `test_app_loads_full_draft_handoff` can be pointed at the delivered folder).

### LOW

**N1. 3+ speaker overlap has no events shorter than 1 s, so the "very short / short" 3spk cells are filled from the
1–2 s bin.** All 18 events in that bin are selected (inclusion_prob 1.0), plus 7 from 2–5 s and 5 from ≥ 5 s. Borrows
are logged in the sampling report with `borrowed_for:` in selection_reason. The same happens for 2spk <0.25 s, where
16 of the 17 events in 0.25–0.50 are taken. *Fix (A7 / report):* never report per-bin plausibility for empty bins,
weight by inclusion_prob, and state the "3spk events ≥ 1 s only" fact as a measured finding. That fact is itself
relevant to research readiness.

**N2. Turn counts depend on the inclusive gap rule.** 196 same-speaker gaps are exactly 0.10 s, 25 are exactly
0.25 s, and 17 are exactly 0.50 s. With `<` instead of `≤`, the 0.1 s count would be 6,433 instead of 6,237.
`speakers/compute.py:35` uses `s - end <= gap`, which is reasonable. *Fix:* state "merged when gap ≤ g" next to the
sensitivity table in the report, as was done for the bins.

**N3. Random-speech inclusion probability is approximate.** `queues.py:200-225` resamples on self-collision and
clamps windows at the annotated-span edges, so `n·L/total` is only nominal. With 30 × 8 s in 84,604 s the effect is
negligible. *Fix:* document it as "approximately self-weighting".

**N4. The double-review queue reveals the origin queue** (prefix D/O and `clips/deep` vs `clips/overlap`). This is
inherent and harmless: the AE learns the task type, not the stratum. Mention it in the AE instructions.

**N5. Day-1 LOW items L1, L2, L3, L5, L6, L9 and L10 are still open, and none affects current outputs.** L1:
`paths.py:43` still falls back to an absolute path. L2: `assert_injective` is defined in `ids.py:18` but never called.
L6: no PermissionError retry in `io.py`. L9: CSV is written without a BOM. L10: there is no UNANNOTATED_HEAD check,
although sampling now has an `unannotated_head` pool (D0022, scholar(2), 0–2.11 s). L4 is unchanged in logic (it is
harmless on the real data). L7: CLAUDE.md §12/§23 still says `review_results.jsonl`; A7 should emit the merged
file. L8 is addressed by A7: `review_import/core.py` takes the earliest non-revision BLIND.

## 3. Reviewer workload estimate

Audio (clip incl. context): quick 28.5 min, deep 15.4 min, overlap 8.3 min (52.2 min total); double review 6.1 min.

| Queue | Items | Assumed time per item | Minutes |
|---|---|---|---|
| quick_scan | 114 | 15 s clip + ~25 s answering | ≈ 76 |
| deep_audit (BLIND + reveal + FINAL) | 100 | 9.2 s × 1.5 replays + ~50 s | ≈ 107 |
| overlap_validation | 90 | 5.5 s × 1.5 + ~12 s | ≈ 30 |
| **Perceptual Reviewer** | 304 | | **≈ 213 min = 3.6 h (+15 % breaks ≈ 4.1 h)**, within the 4.5 h plan |
| double_review (AE, blind) | 45 | 30 deep × 64 s + 15 overlap × 20 s | ≈ 37 min |
| H2 sanity listen (AE) | 10 | ~2 min each with the activity line-up | ≈ 20 min |
| **Audit Engineer** | | | **≈ 1.0 h**, within the 1.3 h plan |

## 4. Day-1 MEDIUM findings — status

| Day-1 | Status |
|---|---|
| M1 orphan recording → non-nullable split | RESOLVED: `schemas.py:214,292` nullable split (SEGMENTS.split stays non-null, which is correct because orphans have no segments) |
| M2 `uem.parquet` without frozen schema | RESOLVED: `S.UEM` frozen, A2 writes with it, contract test validates it. Residual: `overlap/stage.py:67` reads it with `io.read_table(path)` and no schema, so a column rename would not be caught there (LOW) |
| M3 placeholder `audio_qc_status="PASS"` | RESOLVED: inventory writes `NOT_RUN`; sampling/clips read the audio_qc copy |
| M4 double_review in MANUAL_AUDIT_FINDINGS | RESOLVED: enum accepts double_review; agreement joins on review_id (A7 implements this) |
| M5 boundary conventions in CLAUDE.md | RESOLVED: §0 now has politics(1) +0.103 s, 2,234 events, half-open bins, 9 × 0.25 s segments |

## 5. Tests added / changed (QA-owned)

- `tests/integration/test_speakers_vs_oracle.py` (real_data): S1–S6 for the main run and every run folder, the
  goldens, and a merge-helper unit test.
- `tests/integration/test_sampling_audit.py` (real_data, skips without `outputs/_runs/full_draft`): Q1–Q4, L1, L3,
  C1–C6, K1–K3, D1 (skips without `qa_repro`), A1–A2.
- `tests/integration/test_contracts.py`: schema validation and cs/sec consistency now also cover
  `outputs/_runs/*/data/01_intermediate/*.parquet` (queue_internal, clips_manifest, turns, speaker_occurrences), and
  every handoff queue CSV is validated against HANDOFF_QUEUE.

## 6. Recommendation

The full_draft queues and clips are correct, deterministic, oracle-consistent and free of word leakage. **I recommend
them for the Audit Engineer's H2 sanity listen once H1 is fixed** (one-line filter, then regenerate the sampling
outputs; the queues and clips stay byte-identical). If the listen happens before the fix, the AE must skip
D0002/D0004/D0030. **For delivery to the Perceptual Reviewer**, I also recommend addressing M1 (control target-length
side channel, which would change the queues, so it should be done before delivery and before H2 if it is adopted)
and M2 (self-contained handoff folder or a `main` run). After those changes, rerun
`tests/integration/test_sampling_audit.py` against the regenerated run.

## 7. C3 re-check (after A5's fixes for H1 and M1; slice, full_draft and qa_repro regenerated)

I re-derived the new rules from the oracle, without using A5's numbers. Tests: `tests/oracle tests/integration` gives
**217 passed, 37 skipped**; the full suite gives **542 passed, 37 skipped** (2 min 30 s).

| Check | Result | Numbers |
|---|---|---|
| H1: H2 list ∩ double_review = ∅ | PASS | H2 = O0003, O0002, D0006, O0019, D0061, D0012, Q0001, Q0002, D0005, O0001; none is in the 45 double-review items |
| M1: no single length > 50 % of any control/resized group | PASS | largest share 0.37 (random speech, 11/30 at 8.00 s); OV clean 0.33, OV speaker change 0.17, deep speaker change 0.17, non-speech 0.20 |
| M1: group medians within the non-control q10–q90 | PASS | OV reference q10/q90 = 0.40/6.00 s: clean median 1.76 s, speaker change 1.275 s. Deep reference 0.53/8.00 s: random speech 3.45 s, speaker change 3.775 s (non-speech is exempt because the gaps cap its length; its median is 2.71 s) |
| Speaker-change pool, new rule (consecutive single-speaker stretches, silence ≤ 0.2 s, ≥ 0.5 s each side of the midpoint, capped at max target) | PASS | QA recomputes **1,551** for both the overlap queue (6 s cap) and deep (8 s cap); A5's report says 1,551 / 1,551. The cap does not change the count. Every region is overlap-free (asserted). Per-cell inclusion_prob is exact |
| Speaker-change targets (18): 2 speakers, A entirely before B, silence ≤ 0.2 s, no overlap, change at 20–80 % | PASS | change fractions 0.20–0.76 |
| Random-speech inclusion_prob = Σ drawn target length / corpus speech time | PASS | exact |
| All earlier C1–C6, K1–K3, Q1–Q4, L1/L3, A1–A2 checks on the regenerated run | PASS | 304 items (114/100/90; DR 30 (10 controls) + 15 (3 controls)); audio 28.5 / 13.7 / 7.9 min, DR 5.3 min |
| Determinism: full_draft vs qa_repro, with run-folder names in clips_manifest paths normalised | PASS | queue CSVs, lock, clips, PNGs byte-identical; manifest equal on all columns after normalisation |

New observations (LOW):
- **N6.** The length draw can produce very short control targets. The shortest random-speech target is 0.11 s, the
  shortest OV speaker-change target is 0.45 s, and one speaker-change target holds only 0.19 s of one speaker. The
  controls are still valid (no overlap / speech present) but harder to judge. *Optional fix:* floor control lengths at
  about 1 s, or draw only from reference lengths ≥ 1 s. The floor would be a new tell only if non-control items never
  go below it, so check the length overlap again after changing it.
- **M2 (still open).** `outputs/_runs/full_draft/handoff_reviewer/` still has only `clips/` and `queues/`, and
  `run_review.bat` does not set `CONVURL_HANDOFF_DIR`. Delivery needs a `main` run or a documented copy step.

**Recommendation (updated):** H1 and M1 are resolved and verified. I **recommend the full_draft queues and clips for
the Audit Engineer's H2 sanity listen now.** For **delivery to the Perceptual Reviewer**, I recommend them once M2 is
handled, i.e. a `main` run or a self-contained handoff folder with `review_app/` + README. After that, point
`test_app_loads_full_draft_handoff` at the delivered folder and re-run it. N6 is optional.
