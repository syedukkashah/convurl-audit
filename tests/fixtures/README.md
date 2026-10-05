# Test fixtures

Everything here is synthetic. Nothing is derived from the CONVURL audio or annotations.

| Path | What it is | How it is produced |
|---|---|---|
| `fixture data/CONVURL/` | 3-recording corpus laid out like the real release (path has a space on purpose) | `python tests/fixtures/make_fixtures.py` |
| `fixture_config.yaml` | Full config pointing at the fixture corpus | hand-maintained (mirror of `configs/audit.yaml`) |
| `expected/*.json` | Hand-computed expected values per recording + corpus totals | hand-written, cross-checked with an independent centisecond bitmap |
| `sample_tables/*.parquet` | 1-3 schema-valid rows for every table in `schemas.TABLES` | `make_fixtures.py` (via `common.io.write_table`) |

The generator is seeded and byte-deterministic: running it twice gives identical files (WAVs written with
stdlib `wave`, zip members carry a fixed date `2020-01-01 00:00:00`, Parquet goes through `io.write_table`).
`.gitattributes` marks the corpus `-text` so git never rewrites its line endings.

Use the fixture corpus from tests through `tests/conftest.py`:

```python
def test_something(fixture_cfg, expected):
    ...  # fixture_cfg writes every output under pytest's tmp_path
    assert expected["synth-1"]["segments"]["total"] == 10
```

## File-format quirks reproduced

* `convurl.*.{lst,rttm,uem}` use CRLF line endings and have **no trailing newline**.
* `convurl.train.lst` mixes line endings: `"\n\r\nsynth(1)"` (an LF blank line, a CRLF blank line, then the ID).
  Parse by whitespace tokens.
* `convurl.test.rttm` and `convurl.test.uem` are **empty (0-byte)** files.
* RTTM rows are standard 10-field: `SPEAKER <id> 1 <start> <dur> <NA> <NA> <speaker> <NA> <NA>`.
* Recording IDs contain parentheses (`synth(1)` -> safe id `synth-1`); domain is `unknown`.

## Audio (all three files)

10.00 s, 8000 Hz, mono, PCM_16. Every structurally valid RTTM segment is a sine tone for its speaker
(speaker_1 300 Hz, speaker_2 500 Hz, speaker_3 700 Hz, amplitude 6000, summed where they overlap). Everything
else is seeded integer noise in [-20, 20], so there are no exact-zero runs longer than a few samples.

* `synth(1)`: full-scale clipping (a 250 Hz square at +/-32767) at 9.60-9.90 s -> `CLIPPING` (clip fraction 0.03).
* `synth(2)`: exact digital zeros at 6.40-7.60 s (1.2 s) -> `DIGITAL_SILENCE`.
* `synth(3)`: noise plus one 300 Hz tone at 2-4 s. There is no annotation.
* All three: `TELEPHONE_BANDWIDTH_8K`. All three match their `wav.zip` member (`wav/synth(N).wav`).

## Thresholds (fixture_config.yaml)

Scaled to 10 s recordings: `annotations.long_gap_sec 0.8`, `unannotated_tail_sec 0.55`, `uem_tol_sec 1.0`,
`out_of_bounds_tol_sec 0.5`, `short_segment_sec 0.25`. All other settings match `configs/audit.yaml`. Note that
`sampling.intro_skip_sec` (60 s) is longer than the fixture recordings, so samplers have to handle that case.

## synth(1): train, UEM 0.00-10.00. The clean CONVURL overlap convention.

| line | start-end | speaker |
|---|---|---|
| 1 | 0.50-2.00 | speaker_1 |
| 2 | 2.00-3.00 | speaker_1 |
| 3 | 2.00-3.00 | speaker_2 |
| 4 | 3.00-4.50 | speaker_2 |
| 5 | 4.50-5.00 | speaker_1 |
| 6 | 4.50-5.00 | speaker_2 |
| 7 | 4.50-5.00 | speaker_3 |
| 8 | 5.00-7.00 | speaker_3 |
| 9 | 7.00-7.10 | speaker_3 |
| 10 | 8.00-9.50 | speaker_1 |

* All 10 segments are valid. Overlap is encoded only as identical intervals duplicated per speaker: one group
  of 2 (2.00-3.00) and one group of 3 (4.50-5.00).
* Speech union 8.10 s. Overlap 1.50 s, made up of 1.00 s with 2 speakers and 0.50 s with 3. There are 2 events
  (bins `1.00-2.00` and `0.50-1.00`).
* Pairwise overlap: (1,2) 1.50, (1,3) 0.50, (2,3) 0.50. Total speech per speaker: 4.50 / 3.00 / 2.60 s. Overlap
  per speaker: 1.50 / 1.50 / 0.50 s.
* Turns at merge gap 0: speaker_1 has 3, speaker_2 has 1 and speaker_3 has 1. Abutting segments merge.
* Flags: `SHORT_SEGMENT` (line 9), `LONG_INTERNAL_GAP` (7.10-8.00) and `IDENTICAL_INTERVAL_OVERLAP_CONVENTION`.
  There is no `UNANNOTATED_TAIL`, because the 0.50 s tail is under the 0.55 s threshold.

## synth(2): dev, UEM 0.00-8.90. Every structural defect.

| line | start / dur | speaker | case | valid |
|---|---|---|---|---|
| 1 | 0.00 / 1.00 | speaker_1 | | yes |
| 2 | 0.50 / 1.00 | speaker_2 | partial overlap with line 1 | yes |
| 3 | 2.00 / 2.00 | speaker_1 | | yes |
| 4 | 2.50 / 0.50 | speaker_2 | contained in line 3 | yes |
| 5 | 3.50 / 1.00 | speaker_1 | `SAME_SPEAKER_SELF_OVERLAP` with line 3 (3.50-4.00) | yes |
| 6 | 5.00 / 1.00 | speaker_2 | | yes |
| 7 | 5.00 / 1.00 | speaker_2 | `DUPLICATE_ROW` of line 6 | no |
| 8 | 6.50 / 0.00 | speaker_3 | `ZERO_DURATION` | no |
| 9 | -0.50 / 1.00 | speaker_3 | `NEGATIVE_START` | no |
| 10 | 9.50 / 1.30 | speaker_3 | `OUT_OF_BOUNDS` HIGH (ends 10.80 > 10.00 + 0.5) | no |
| 11 | 8.50 / 0.90 | speaker_1 | ends 9.40, past the UEM but inside the audio (`inside_uem` false) | yes |
| 12 | 7.000 / 0.505 | speaker_2 | `TIMESTAMP_PRECISION` (stored lenient-rounded as 7.00-7.51) | no |

* Recording-level flags: `RTTM_BEYOND_UEM` (LOW, 0.50 s overshoot), `UEM_SHORTER_THAN_AUDIO` (1.10 s > 1.0),
  `UNANNOTATED_TAIL` (0.60 s), `LONG_INTERNAL_GAP` (6.00-8.50). There is no identical-interval convention flag
  and no short segment.
* FULL scope: speech union 5.90 s. Overlap 1.00 s, all with 2 speakers, in events 0.50-1.00 and 2.50-3.00.
  speaker_1 has a union of 4.40 s (its raw segment sum is 4.90 because of the self-overlap). speaker_2 has 2.50 s.
* UEM scope: line 11 is clipped to 8.50-8.90, which gives a speech union of 5.40 s. Overlap stays 1.00 s.
* speaker_3 has no valid segment, so it gets no `speaker_occurrences` row.

## synth(3): test. Missing annotations.

The recording is listed in `convurl.test.lst` and has a WAV and a zip member, but the test RTTM and UEM files
are empty. Expected flags: `MISSING_RTTM` and `MISSING_UEM`. It has no segments. The fixture does not assert
whether inventory also raises `ID_SET_MISMATCH`.

## Corpus totals

22 segments, 17 of them valid. 15 annotation flags. Speech union 14.00 s (FULL) and 13.50 s (UEM). Overlap 2.50 s
across 4 events. 5 speaker occurrences and 11 turns at merge gap 0. See `expected/corpus.json`.

## Conventions the expected files assume

* `*_cs` values are integer centiseconds and are authoritative. `*_sec` = cs / 100.
* `annotation_summary.speaker_count` counts speakers that have at least one structurally valid segment.
* `segments.rows[].start_cs/end_cs` for invalid rows hold the lenient-parsed values (negative or zero length are
  kept as they are).
* `"UEM": "SAME_AS_FULL"` means every UEM-scope number equals its FULL-scope value.
