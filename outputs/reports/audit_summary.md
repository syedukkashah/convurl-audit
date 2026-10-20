# CONVURL audit summary

Human-evidence status: **REAL**. Evidence types are kept separate (CLAUDE.md §22): A = measured on 100% of the data, B = observed by reviewers in a sample, C = inferred.

## A. Measured findings (whole corpus)

### A1. Inventory, audio and provenance

- 38 recordings (20 politics, 18 scholar), 24.26 h of audio; splits train 31 / dev 3 / test 4 [MEAS-001, MEAS-008, MEAS-004].
- Durations 27.9-74.96 min (median 38.58) [MEAS-014].
- Audio: 8000 Hz, 38 mono, codec pcm_s16le; 38 of 38 WAVs match `wav.zip` by CRC32; audio QC PASS 38, WARN 0, FAIL 0 [MEAS-015, MEAS-018, MEAS-021].
- Provenance gaps: 0 transcripts; no README, licence or speaker metadata; the `Speaker Profiles/` folder is empty and the original top-level `CONVURL.zip` is missing [MEAS-020].

### A2. Annotation structure

- 9,573 RTTM segments, 0 structurally invalid; durations 0.03-310.85 s (median 2.87 s); 15 shorter than 0.25 s [MEAS-028, MEAS-031, MEAS-033].
- Overlap convention: every cross-speaker overlap is an identical interval duplicated per speaker - 2,173 pairs + 105 triplets, 0 partial overlaps. A speaker's turn is cut at every overlap boundary and staggered onsets/offsets are not represented [MEAS-035, MEAS-036, MEAS-038].
- RTTM extends past the UEM end in 33 recordings (politics 0.09-0.98 s, scholar 0.82-23.56 s); the UEM ends 1.79-23.67 s before the WAV end in scholar recordings [MEAS-046, MEAS-047, MEAS-048, MEAS-050].
- Unannotated audio: scholar(4) tail 370.14 s, scholar(18) tail 76.96 s; largest internal gaps scholar(17) 37.79 s, politics(6) 25.81 s [MEAS-052, MEAS-053, MEAS-054, MEAS-055].
- Structural flags (different-speaker overlap is not a flag): OUT_OF_BOUNDS 1, RTTM_BEYOND_UEM 33, UEM_SHORTER_THAN_AUDIO 18, UNANNOTATED_TAIL 2, LONG_INTERNAL_GAP 9, SHORT_SEGMENT 15, IDENTICAL_INTERVAL_OVERLAP_CONVENTION 38 [MEAS-039, MEAS-040, MEAS-041, MEAS-042, MEAS-043, MEAS-044, MEAS-045].

### A3. Speakers

- 246 speaker occurrences (labels are local to each recording); 4-16 per recording (median 5.5) [MEAS-056, MEAS-059].
- Overlap exposure: 91 mostly clean (<5% overlapped), 111 moderate, 44 heavy (>20%); 52 never overlap [MEAS-061, MEAS-063].
- Imbalance: dominant speaker holds a median 0.2995 of a recording's speech (max 0.5653); median max/min speaker-speech ratio 7.21; `speaker_1` is not the dominant speaker in 20 recordings [MEAS-071, MEAS-074, MEAS-073].

### A4. Turns (merge-gap dependence is a key finding)

Same-speaker segments are merged into a turn when the gap between them is ≤ g (inclusive: many gaps are exactly 0.10 s, 0.25 s or 0.50 s, so `<` would give different counts).

| merged when gap ≤ g | turns | median turn (s) | turns < 1 s |
|---|---|---|---|
| g = 0 s | 8,479 | 3.35 | 1059 |
| g = 0.1 s | 6,237 | 4.95 | 741 |
| g = 0.25 s | 5,634 | 5.56 | 708 |
| g = 0.5 s | 5,314 | 5.80 | 679 |

Raw segments: 9,573. Turn count falls by 37.3% between the smallest and largest gap [MEAS-087].

### A5. Overlap (exact, from RTTM)

- Speech union 84,604.57 s; overlap 6,358.35 s = 7.52% of speech (7.28% of audio) [MEAS-088, MEAS-089, MEAS-090]. UEM scope: 7.54% [MEAS-098].
- 2-speaker 5,936.35 s, 3-speaker 422 s, 4+ 0 s; never more than 3 simultaneous speakers [MEAS-093, MEAS-104].
- 2,234 overlap events, median 2.15 s, max 26.73 s; by duration: <0.25 s: 0, 0.25-0.50 s: 17, 0.50-1.00 s: 216, 1.00-2.00 s: 775, 2.00-5.00 s: 953, >=5.00 s: 273 [MEAS-095, MEAS-113].
- Per recording 0.42% (scholar(11)) to 19.17% (scholar(1)) [MEAS-116, MEAS-117].
- 247 speaker pairs overlap at all; in the median recording the top pair holds 0.3872 of pairwise overlap [MEAS-119, MEAS-121].

Figures: `outputs/figures/*.png`. Full numbers: `measured_findings.csv`; tables: `outputs/tables/`.

## B. Human-observed findings (sampled audio)

Imported review rows: 349 (304 Perceptual Reviewer, 45 Audit Engineer double-review). Queue sizes (items): deep_audit 100, double_review 45, overlap_validation 90, quick_scan 114.

**B1. Annotation correctness (deep audit)** [OBSERVED]

- Headline error rate (random speech-time controls only): 3.3% (95% CI 0.6%-16.7%), n=30 [OBS-006]
- Same, excluding minor boundary errors: 3.3% (95% CI 0.6%-16.7%), n=30 [OBS-007]
- All deep-audit controls: 2.9% (95% CI 0.5%-14.5%), n=35 [OBS-009]
- Inclusion-probability-weighted estimate (secondary, indicative): 4.3% (95% CI 0.7%-10.4%), n=100 [OBS-039]

| stratum | error rate | 95% CI | n | id |
|---|---|---|---|---|
| gap_or_tail | 12.5% | 2.2%-47.1% | 8 | OBS-012 |
| long_turn | 25.0% | 7.1%-59.1% | 8 | OBS-015 |
| overlap_2spk | 8.3% | 1.5%-35.4% | 12 | OBS-018 |
| overlap_3spk | 37.5% | 13.7%-69.4% | 8 | OBS-021 |
| random_nonspeech_control | 0.0% | 0.0%-43.4% | 5 | OBS-024 |
| random_speech_control | 3.3% | 0.6%-16.7% | 30 | OBS-027 |
| short_turn | 12.5% | 2.2%-47.1% | 8 | OBS-030 |
| speaker_change_no_overlap | 8.3% | 1.5%-35.4% | 12 | OBS-033 |
| structural_flag | 0.0% | 0.0%-29.9% | 9 | OBS-036 |

Per-stratum rates for targeted strata are NOT corpus error rates (targeted strata are deliberately over-sampled).

**B2. Overlap perceptual validation** [OBSERVED]

| cell | metric | rate | 95% CI | n | id |
|---|---|---|---|---|---|
| 2spk\|0.25-0.50 | overlap_confirmed_rate | 43.8% | 23.1%-66.8% | 16 | OBS-048 |
| 2spk\|0.50-1.00 | overlap_confirmed_rate | 100.0% | 67.6%-100.0% | 8 | OBS-051 |
| 2spk\|1.00-2.00 | overlap_confirmed_rate | 100.0% | 67.6%-100.0% | 8 | OBS-054 |
| 2spk\|2.00-5.00 | overlap_confirmed_rate | 100.0% | 67.6%-100.0% | 8 | OBS-057 |
| 2spk\|>=5.00 | overlap_confirmed_rate | 87.5% | 52.9%-97.8% | 8 | OBS-060 |
| 3spk\|1.00-2.00 | overlap_confirmed_rate | 100.0% | 82.4%-100.0% | 18 | OBS-063 |
| 3spk\|2.00-5.00 | overlap_confirmed_rate | 100.0% | 64.6%-100.0% | 7 | OBS-066 |
| 3spk\|>=5.00 | overlap_confirmed_rate | 100.0% | 56.6%-100.0% | 5 | OBS-069 |
| control_clean | overlap_heard_rate | 16.7% | 3.0%-56.4% | 6 | OBS-072 |
| control_speaker_change | overlap_heard_rate | 16.7% | 3.0%-56.4% | 6 | OBS-074 |
| 2spk\|<0.25 | overlap_confirmed_rate | no items | - | 0 | OBS-076 |
| 3spk\|<0.25 | overlap_confirmed_rate | no items | - | 0 | OBS-079 |
| 3spk\|0.25-0.50 | overlap_confirmed_rate | no items | - | 0 | OBS-082 |
| 3spk\|0.50-1.00 | overlap_confirmed_rate | no items | - | 0 | OBS-085 |

Each item is counted in the cell its event falls in (items borrowed for a thin cell stay in their own bin).
Cells without items:
- 2spk\|<0.25 [OBS-076]: no items: the corpus has 0 RTTM overlap events in this cell; the sampler filled its quota from neighbouring bins (selection_reason borrowed_for:), and those items are reported under their own bin
- 3spk\|<0.25 [OBS-079]: no items: the corpus has 0 RTTM overlap events in this cell; the sampler filled its quota from neighbouring bins (selection_reason borrowed_for:), and those items are reported under their own bin
- 3spk\|0.25-0.50 [OBS-082]: no items: the corpus has 0 RTTM overlap events in this cell; the sampler filled its quota from neighbouring bins (selection_reason borrowed_for:), and those items are reported under their own bin
- 3spk\|0.50-1.00 [OBS-085]: no items: the corpus has 0 RTTM overlap events in this cell; the sampler filled its quota from neighbouring bins (selection_reason borrowed_for:), and those items are reported under their own bin

**B3. Recording conditions and language (quick scan, clip level)** [OBSERVED]

- audio_quality: CLEAN 95.6%, MODERATE 3.5%, DIFFICULT 0.9% (n=114 clips)
- language_condition: URDU_DOMINANT 89.5%, URDU_ENGLISH_MIXED 9.6%, OTHER 0.9% (n=114 clips)
- background: NONE 88.6%, MUSIC 0.9%, NOISE 10.5% (n=114 clips)

**B4. Inter-reviewer agreement (blind double review)** [OBSERVED]

| metric | variant | n | % agreement | kappa (95% CI) | status |
|---|---|---|---|---|---|
| overlap_present | full | 45 | 77.8% | 0.57 (0.32-0.79) | ok |
| overlap_present | excl_uncertain | 44 | 79.5% | 0.59 (0.33-0.82) | ok |
| audible_speaker_count | full | 45 | 71.1% | 0.53 (0.29-0.73) | ok |
| audible_speaker_count | excl_uncertain | 45 | 71.1% | 0.53 (0.29-0.73) | ok |
| annotation_result | full | 30 | 80.0% | -0.05 (-0.09-0.00) | ok |
| annotation_result | excl_uncertain | 30 | 80.0% | -0.05 (-0.09-0.00) | ok |
| annotation_result | collapsed_correct_vs_error | 30 | 80.0% | -0.10 (-0.19-0.00) | ok |
| annotation_result | collapsed_with_uncertain | 30 | 80.0% | -0.10 (-0.19-0.00) | ok |

## C. Inferred limitations

Interpretations, not whole-corpus measurements. Each names the evidence it rests on.

1. **INFERRED** - CONVURL cannot supervise or evaluate staggered overlap onsets/offsets: every overlap is an identical duplicated interval. Evidence: MEAS-038, MEAS-035; overlap validation answers in section B2.
2. **INFERRED** - Multi-party overlap is under-represented: 3-speaker overlap is 422 s and there is no 4+ overlap. Evidence: MEAS-093, MEAS-094, MEAS-104.
3. **INFERRED** - Long overlap is a minority: 273 of 2234 events (12.2%) last >= 5 s. Whether this reflects the conversations or the annotation style needs listening (see B2). Evidence: MEAS-113, MEAS-095.
4. **INFERRED** - Overlap density varies roughly 0.42%-19.17% between recordings, so small dev/test splits (3/4 recordings) give high-variance overlap metrics. Evidence: MEAS-116, MEAS-117, MEAS-005, MEAS-006.
5. **INFERRED** - Turn-level statistics are definition-dependent (turn count changes by 37.3% across merge gaps); any reported turn statistic must state its rule (merged when gap ≤ g). Evidence: MEAS-087.
6. **INFERRED** - Speaker-disjoint evaluation cannot be verified: speaker labels are local per recording and no speaker metadata exists, so the same person may appear in train and test (leakage risk unmeasured). Evidence: MEAS-056, MEAS-020.
7. **INFERRED** - 8 kHz telephone bandwidth limits transfer to wideband (16 kHz) models and recordings. Evidence: MEAS-015.
8. **INFERRED** - Without transcripts CONVURL supports diarization only, not ASR or speaker-attributed ASR. Evidence: MEAS-020.
9. **INFERRED** - Scores depend on the scoring region: RTTM runs past the UEM in 33 recordings and some audio is unannotated; FULL vs UEM scope must be fixed before comparing systems. Evidence: MEAS-046, MEAS-098.
10. **INFERRED** - Domain coverage is narrow: only two source domains (recording IDs `politics(N)` and `scholar(N)`). Evidence: MEAS-002, MEAS-003.
11. **INFERRED** - Provenance and licensing are unclear (no README/licence, original archive missing); redistribution or extension terms are unknown. Evidence: MEAS-020; CLAUDE.md §0.
12. **INFERRED** - Sampled annotation reliability: headline error rate 3.3% (95% CI 0.6%-16.7%), n=30 [OBS-006]; extrapolation to the corpus assumes the random controls are representative.
