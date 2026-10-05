# QA report — day 1 (independent QA agent)

Date: 2026-10-05. Scope: the code each agent had written by the end of this run (P0 common, A1 inventory/audio_qc,
A2 annotations, A4 overlap, A6 review app) plus the intermediate outputs under `data/01_intermediate/`.
All reviews were read-only. Severity scale: BLOCKER / HIGH / MEDIUM / LOW.

## 1. Independent oracle vs CLAUDE.md §0 golden values

`tests/oracle/bitmap_oracle.py` parses RTTM/UEM/LST on its own (Decimal → integer cs, whitespace tokens). It uses only
`convurl_audit.common.config`/`paths` to find the data, and computes everything on dense per-centisecond count
arrays, which is a different method from the pipeline's sweep lines. **Every golden value reproduces exactly.**
Outputs: `oracle_real_data.json` and `oracle_per_recording.csv`.

| Golden value (CLAUDE.md / brief) | Oracle | Match |
|---|---|---|
| recordings 38 (20 politics / 18 scholar), splits 31/3/4, dev/test IDs | 38, 20/18, 31/3/4, same IDs | yes |
| ID sets equal across lst/uem/rttm/wav; no multi-split recording | equal; none | yes |
| audio 8 kHz mono 16-bit; 24.26 h | (8000,1,2) only; 24.258 h | yes |
| segments 9,573 | 9,573 | yes |
| every RTTM time has exactly 2 decimals | 19,146 / 19,146 values | yes |
| duration min / median / max 0.03 / 2.87 / 310.85 s | 0.03 / 2.87 / 310.85 | yes |
| segments < 0.25 s: 15 | 15 | yes |
| no zero/negative durations, duplicate rows or self-overlap | 0 / 0 / 0 | yes |
| identical pairs 2,173 + triplets 105; partial overlaps 0 | 2,173 + 105; 0 | yes |
| segments fully overlapped 4,661; overlap fraction always 0 or 1 | 4,661; {0: 4,912, 1: 4,661} | yes |
| speech union 84,604.57 s | 84,604.57 | yes |
| overlap 6,358.35 s = 7.52 % | 6,358.35 = 7.515 % | yes |
| exactly-2 5,936.35 s, exactly-3 422.00 s, 4+ 0 | 5,936.35 / 422.00 / 0 | yes |
| pairwise total 7,202.35 s | 7,202.35 | yes |
| Σ per-speaker total / clean / overlap 91,384.92 / 78,246.22 / 13,138.70 s | same | yes |
| overlap ratio range scholar(11) 0.42 % → scholar(1) 19.17 % | 0.4243 % → 19.1693 % | yes |
| RTTM beyond UEM end in 33/38 | 33 | yes |
| UEM start 0.0 everywhere | yes | yes |
| tails scholar(4) 370.1 s, scholar(18) 77.0 s | 370.141 / 76.962 | yes |
| largest internal gaps scholar(17) 37.8 s, politics(6) 25.8 s | 37.79 / 25.81 | yes |
| speakers 4–16, contiguous labels, scholar(2) = 16 | same | yes |

### Additional oracle facts that are not in §0 (worth adding to CLAUDE.md)

- **politics(1): RTTM ends 0.10325 s after the end of the WAV** (last segment ends at 2669.98 s; the audio is
  2669.87675 s long). So §19's "end ≤ recording duration" fails for exactly one segment. A2 flags it as OUT_OF_BOUNDS
  LOW within tolerance, which is correct. Any invariant test needs a tolerance (the contract tests use
  `annotations.out_of_bounds_tol_sec`).
- **2,234 maximal overlap events in FULL scope**, not 2,278 (= 2,173 + 105 groups). Where identical-interval groups
  touch, they merge into one event. Max event 26.73 s, median 2.15 s, min 0.30 s. Event bins (half-open):
  <0.25: 0, 0.25–0.50: 17, 0.50–1.00: 216, 1.00–2.00: 775, 2.00–5.00: 953, ≥5.00: 273.
- **64 events last exactly a bin edge** (0.50 s ×4, 1.00 s ×29, 2.00 s ×27, 5.00 s ×4). The half-open convention
  therefore changes the reported bin counts and must be stated in the report. CLAUDE.md §10 writes "> 5.00 sec", but
  the schema and engine use "≥ 5.00".
- **9 segments last exactly 0.25 s.** "15 segments < 0.25 s" depends on the strict `<`; with `≤` it would be 24.
- UEM end times are not 2-decimal: they have 0 or 1 decimals (`2574`, `4474.2`). The "exactly 2 decimals" fact holds
  for RTTM only.
- UEM-scope speech union is 84,364.96 s, but UEM-scope overlap equals FULL-scope overlap (6,358.35 s). No overlap lies
  beyond any UEM end.
- Turns with same-speaker merging at gap 0: 8,479 in total (median 3.35 s, max 310.85 s).

## 2. Pipeline outputs cross-checked against the oracle (day 1)

- **A2 segments.parquet**: all 9,573 rows match the oracle's parse on (split, line), with identical recording, speaker,
  start_cs and end_cs. `inside_uem` matches for every row (35 are False). Flag counts match the oracle's facts:
  SHORT_SEGMENT 15, UNANNOTATED_TAIL 2, RTTM_BEYOND_UEM 33, OUT_OF_BOUNDS 1 (politics(1)), LONG_INTERNAL_GAP 9 (> 20 s),
  UEM_SHORTER_THAN_AUDIO 18.
- **A4 engine** (`compute_overlap`): 0 mismatches on 320 seeded fuzz cases. The fuzz cases include identical and
  partial overlaps, containment, self-overlap, touching edges, duplicate rows, invalid rows, recordings with no
  segments, and UEM windows that cross segments. It also matches on all 38 real recordings in FULL and UEM scope:
  summary, events (start/end/max/min count/speakers/bin), pairwise cs + num_events, and per-k / per-speaker atom sums.
  A meta-test confirms the comparator does catch corrupted output.
- **A4 stage Parquet outputs** in `data/01_intermediate/overlap/` match the oracle too.
- **A1 recordings_base**: durations match the WAV headers, and the sha256 of every WAV equals the QA baseline in
  `original_hashes.json`.

## 3. Findings

No BLOCKER or HIGH findings. The numbers the pipeline currently produces are correct. The findings below are
robustness and contract risks.

### MEDIUM

**M1. An orphan recording cannot be represented, so the inventory stage crashes on exactly the H1 case.**
`src/convurl_audit/common/schemas.py:209` (RECORDINGS_BASE.split is non-nullable, and so are SEGMENTS.split at :257
and ANNOTATION_RECORDING_SUMMARY.split at :287); `src/convurl_audit/inventory/stage.py:97`.
*Scenario:* a WAV with no lst/uem/rttm entry (or a `--recordings` ID that exists nowhere) gives `resolve_split` → None,
then `write_table` raises SchemaError "split: 1 nulls in non-nullable column". The stage dies when it should emit
ID_SET_MISMATCH / MISSING_RTTM for human review.
*Fix:* make `split` nullable in RECORDINGS_BASE and ANNOTATION_RECORDING_SUMMARY, or add an `"unassigned"` member to
SPLITS. Add a fixture with one orphan WAV.

**M2. A cross-agent table has no frozen schema: `annotations/uem.parquet`.**
`src/convurl_audit/annotations/checks.py:57` (`UEM_TABLE`, private to A2) is consumed by
`src/convurl_audit/overlap/stage.py:32` (columns `uem_start_cs`/`uem_end_cs`).
*Scenario:* A2 renames or retypes a UEM column. A4 then silently runs with no UEM scope (`if inp["uem"].exists()`
still holds, but a KeyError or empty dict follows), and contract tests cannot validate the table (it is currently
skipped in `test_contracts.py`).
*Fix:* move `UEM_TABLE` into `common/schemas.py` as `ANNOTATION_UEM` (additive change request), and have A4 read it
with `io.read_table(path, S.ANNOTATION_UEM)`.

**M3. Two `recordings_base.parquet` files, and the inventory copy carries a placeholder `audio_qc_status="PASS"`.**
`src/convurl_audit/inventory/stage.py:107` writes `audio_qc_status="PASS", audio_qc_flags=[]` before any QC has run.
`audio_qc` then writes a second, completed file under `data/01_intermediate/audio_qc/`.
*Scenario:* a consumer (A5 sampling, A7 reporting) reads the inventory copy, either because it is the stage
dependency or because `audio_qc` was not run for a subset, and reports every recording as QC PASS. A4 already reads
the inventory copy, which is harmless because it only uses num_frames/sample_rate.
*Fix:* write `audio_qc_status="WARN"` with flag `"QC_NOT_RUN"`, or make status nullable in RECORDINGS_BASE. Document a
single canonical path (the audio_qc copy) for downstream stages, e.g. a `paths.recordings_base(cfg)` helper.

**M4. `double_review` records cannot go into MANUAL_AUDIT_FINDINGS as written.**
`src/convurl_audit/common/schemas.py:509` (`MANUAL_AUDIT_FINDINGS.queue` enum = QUEUES[:3]) vs
`handoff_reviewer/review_app/review_core.py:378`, where the record's `queue` is the queue file it came from, so the
audit engineer's records say `"double_review"`.
*Scenario:* A7 imports the audit engineer's records with `queue="double_review"` and gets a SchemaError, or it remaps
ad hoc. Agreement pairs must join on `review_id` across the two reviewers' files. `effective_records` keys on
`(queue, review_id, stage)`, so the same item lives under different queue keys for the two reviewers.
*Fix:* specify now, in schemas.py doc or the A7 brief, that A7 maps `double_review` records to the originating queue
via `review_id` (the prefix D/O, or queue_internal), and that agreement joins on `review_id` only. Alternatively, add
`double_review` to the findings enum plus an `origin_queue` column.

**M5. CLAUDE.md §0 and §10 / §19 are incomplete on boundary conventions.** These are documentation findings.
- politics(1) RTTM exceeds the audio by 0.10325 s (§19 "end ≤ duration" is not strictly true for the corpus).
- 64 overlap events and 9 segments sit exactly on a bin or threshold edge, so `<` vs `≤` changes reported counts.
- §10 says "> 5.00 sec", while `schemas.py:102` uses ">=5.00".
*Fix:* add these to §0 and state "half-open [lo, hi)" next to the bin table in §10 and in the final report.

### LOW

**L1. Absolute paths can leak into tables and manifests.** `src/convurl_audit/common/paths.py:43`: `rel_to_repo`
falls back to the absolute path when `CONVURL_DATA_ROOT` points outside the repo. `config.py:62` also folds that
absolute path into `config_sha256`. Outputs and manifest hashes then differ between machines.
*Fix:* store paths relative to `data_root` (prefix `DATA:`) when outside the repo, and hash the config with
`data_root` replaced by a stable token.

**L2. `sanitize_id` is not injective in general and `assert_injective` is never called.** `common/ids.py:10-22`.
`politics(17)` and `politics-17` both map to `politics-17`; `a b` and `a_b` both map to `a_b`. This would cause
segment_id / event_id / clip filename collisions. A2 raises on a flag_id collision, but segment_id is only suffixed
when the line number also collides.
*Fix:* call `assert_injective(all_ids)` in the inventory stage (fail fast, H1).

**L3. Nullable int64 columns must be pandas `Int64`.** `common/schemas.py:609`: a column with one null stored as
float64 fails validation ("expected int64, got float64"). An all-NaN nullable STR column of float dtype also fails.
Probe: a RECORDINGS_BASE frame with one missing WAV built with plain numpy dtypes fails. A1 currently casts to
`Int64` correctly.
*Fix:* document this in the schema docstring, or coerce float64-with-integral-values to Int64 inside `validate`
for nullable I64 columns.

**L4. MISSING_RTTM is mislabelled when every RTTM row of a recording is malformed.**
`annotations/checks.py:401-402`: `by_rec` only holds *kept* rows, so a recording whose rows all fail parsing gets
MISSING_RTTM in addition to MALFORMED_LINE. The rows exist but are unreadable.
*Fix:* track recording IDs seen in any RTTM row, even unparseable ones, separately.

**L5. A flag_id collision aborts the whole annotations stage.** `annotations/checks.py:151`: a 40-bit
`stable_id` collision raises RuntimeError. This is unlikely at ~150 flags but turns a cosmetic problem into a stage
failure. *Fix:* append a counter on collision and log a warning.

**L6. Atomic replace on Windows fails when the destination is open.** `common/io.py:57`: `os.replace` raises
PermissionError when the target is open in another process, for example a queue CSV the reviewer has open in Excel,
or a parquet file held by the Streamlit app. *Fix:* catch PermissionError, retry briefly, then fail with a clear
"close the file" message.

**L7. The reviewer log name differs from the spec.** CLAUDE.md §12/§23 names
`handoff_reviewer/review_data/review_results.jsonl`, but `review_core.py:121` writes
`review_results__{reviewer_id}.jsonl`. The per-reviewer split is a sensible design, since it is blind and
conflict-free. *Fix:* update CLAUDE.md §12/§23, or have A7 emit the merged `review_results.jsonl`.

**L8. A6 double-submit race between two tabs.** `review_core.py:445-482`: the stage-order check and the append are
not atomic, so two tabs can both save BLIND. `effective_records` keeps the last one, so nothing is lost, but the BLIND
record A7 uses could be ambiguous. *Fix:* A7 should take the *first* non-superseded BLIND per key for agreement and
log duplicates.

**L9. `write_csv` emits UTF-8 without a BOM** (`common/io.py:207`). Excel on Windows will garble any non-ASCII text in
reviewer-facing CSVs (for example Urdu notes, if a notes export is ever added). *Fix:* use `utf-8-sig` for
reviewer-facing CSV exports only.

**L10. There is no unannotated-head check** (counterpart of UNANNOTATED_TAIL). This is harmless today (the largest
first segment start is 3.06 s, in scholar(8)) but asymmetric. *Fix:* add an optional `UNANNOTATED_HEAD` check, or
note it as a known non-check.

Resolved during this run: `common/stages.py` originally decided whether a stage had written its manifest with an
mtime-vs-elapsed heuristic. P0 replaced this with a before/after stat signature.

## 4. Tests added (QA-owned)

- `tests/oracle/test_oracle_golden.py` (real_data): every §0 / brief golden value.
- `tests/oracle/test_oracle_self.py`: hand-computed cases covering touching segments, containment, triplets,
  self-overlap, event merging, half-open bins, UEM clip, gaps, labels, and exact decimal parsing.
- `tests/oracle/fuzz.py`: seeded generator in SEGMENTS columns, plus the oracle's answers.
- `tests/integration/test_overlap_vs_oracle.py`: A4 vs the oracle on 320 fuzz cases, on all 38 real recordings, and on
  the stage Parquet outputs, with comparator meta-tests.
- `tests/integration/test_contracts.py`: schema validation of every intermediate Parquet file with a frozen schema,
  cs/sec consistency, the §19 invariants, and the ownership script.
- `tests/integration/test_original_immutable.py` (real_data): sha256 baseline of all 48 files under
  `Conversations in the wild/` (`original_hashes.json`, written on the first run).
