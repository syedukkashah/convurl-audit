# CONVURL research readiness

Human-evidence status: **REAL**. Tags: [MEASURED id] whole-corpus number, [OBSERVED] sampled human judgement, [INFERRED] interpretation.

## 1. Diarization readiness

- **Enough speakers and recordings?** 38 recordings, 24.26 h, 246 local speaker occurrences (4-16 per recording). Adequate for fine-tuning/evaluation, small for training from scratch [MEASURED MEAS-001, MEAS-008, MEAS-056] [INFERRED].
- **How balanced is speaker exposure?** Dominant speaker median share 0.2995, median max/min ratio 7.21; per-speaker speech 1.83-1,744.58 s (median 371.9 s) [MEASURED MEAS-071, MEAS-074, MEAS-069].
- **How common are short turns?** 1,059 of 8,479 turns < 1 s when merged at gap ≤ 0 s, 679 of 5,314 at gap ≤ 0.5 s; 15 segments < 0.25 s [MEASURED MEAS-077, MEAS-086, MEAS-033].
- **How much overlap?** 7.52% of speech (6,358.35 s), per recording 0.42-19.17% [MEASURED MEAS-090, MEAS-116, MEAS-117].
- **How much 3+ speaker overlap?** 422 s 3-speaker, 0 s 4+; max 3 simultaneous [MEASURED MEAS-093, MEAS-104].
- **How reliable are annotations in sampled regions?** headline sampled error rate 3.3% (95% CI 0.6%-16.7%), n=30 [OBS-006] [OBSERVED]. Overlap: overlap confirmed by ear: 2spk|0.25-0.50 43.8% (n=16); 2spk|0.50-1.00 100.0% (n=8); 2spk|1.00-2.00 100.0% (n=8); 2spk|2.00-5.00 100.0% (n=8); 2spk|>=5.00 87.5% (n=8); 3spk|1.00-2.00 100.0% (n=18); 3spk|2.00-5.00 100.0% (n=7); 3spk|>=5.00 100.0% (n=5); 2spk|<0.25 no items (n=0); 3spk|<0.25 no items (n=0); 3spk|0.25-0.50 no items (n=0); 3spk|0.50-1.00 no items (n=0) [OBSERVED]. Structural caveat: overlap is encoded as identical duplicated intervals, so onset/offset staggering is absent [MEASURED MEAS-038].

## 2. Transcription readiness

- **Do usable transcripts exist?** No - 0 transcript files [MEASURED MEAS-020].
- **Speaker-attributed? Time-aligned? Overlap represented?** Not applicable: no transcripts exist. Only speaker-time RTTM is available; it is time-aligned to 0.01 s and represents overlap only as identical intervals [MEASURED MEAS-038].
- **Is code-switching common enough to need explicit handling?** Urdu-English mixed in 9.6% (95% CI 5.5%-16.5%), n=114 [OBS-101] of quick-scan clips [OBSERVED].
- Audio is 8000 Hz telephone bandwidth, which constrains ASR model choice [MEASURED MEAS-015] [INFERRED].

## 3. Unlearning / privacy readiness

- **Can speaker occurrences be traced precisely?** Yes within a recording: every segment, merged turn and overlap event has exact centisecond boundaries and a local speaker label (`outputs/tables/segments.parquet`, `turns.parquet`, `speaker_occurrences.parquet`) [MEASURED MEAS-028, MEAS-056].
- **Enough exposure for speaker-level forgetting?** 129 occurrences have >= 5 min clean speech, 20 have >= 10 min [MEASURED MEAS-066, MEAS-067].
- **Clean vs overlapped exposure?** 91 mostly clean, 111 moderate, 44 heavy - enough to form clean / moderate / heavy forget-set candidates [MEASURED MEAS-061, MEAS-062, MEAS-063].
- **Which speakers are heavily entangled?** Highest overlap ratios (`speaker_occurrences.parquet`, MEASURED): politics(12)/speaker_4 64%, politics(20)/speaker_8 55%, scholar(1)/speaker_3 49%; 247 overlapping speaker pairs (`pairwise_overlap.parquet`) [MEASURED MEAS-119].
- **Candidate repeated speakers across recordings?** Unknown - labels are local and the optional recurrence module (speaker embeddings, H7) has not been run; identity fields stay null [INFERRED].
- **Would forget/retain sets risk speaker leakage?** Yes, unmeasured: the same person may appear under different local labels in different recordings or splits; this must be resolved before any forgetting experiment [INFERRED].

## 4. Dataset-extension readiness

- **Under-represented conditions?** Two domains only (20 politics, 18 scholar), all 8 kHz [MEASURED MEAS-002, MEAS-015]. Recording conditions: see audit_summary B3 [OBSERVED].
- **Is long overlap rare?** 273 of 2,234 events >= 5 s [MEASURED MEAS-113].
- **Is 3+ speaker overlap rare?** Yes [INFERRED]: 422 s of 6,358.35 s overlap, no 4+ [MEASURED MEAS-093, MEAS-094].
- **Are recording domains narrow?** Yes - see above [MEASURED] [INFERRED].
- **Is speaker participation imbalanced?** Dominant speaker median share 0.2995 (max 0.5653); 52 speakers never overlap [MEASURED MEAS-072, MEAS-064].
- **Are language conditions diverse enough?** Urdu-English mixed in 9.6% (95% CI 5.5%-16.5%), n=114 [OBS-101] of quick-scan clips [OBSERVED].

## 5. Gaps that block or qualify use

- Provenance: original top-level `CONVURL.zip` missing; no README, licence, transcripts or speaker metadata; `Speaker Profiles/` empty.
- Identical-interval overlap convention (no staggered overlap), RTTM beyond UEM in 33 recordings, unannotated tails (largest scholar(4)).
- 8 kHz telephone bandwidth.
- Local speaker IDs only: cross-recording identity and split leakage are unmeasured.
