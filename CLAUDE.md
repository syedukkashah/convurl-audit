# CLAUDE.md — CONVURL 10-Day Audit Workflow

## 1. Project Context

This repository is for a **10-day audit of the CONVURL Urdu conversational speech dataset** as part of an FYP on Urdu speaker diarization and speaker-attributed transcription.

The long-term research direction may include:

- overlap-aware speaker diarization
- overlap-aware transcription
- speaker-attributed ASR
- possible future speech unlearning / privacy research
- possible extension of CONVURL or creation of a new complementary Urdu conversational dataset

However, **this repository is currently only for the dataset audit**.

Do not expand the scope into model training, transcription production, dataset correction, or final dataset curation unless explicitly asked.

---

## 0. Verified Dataset Facts (Phase 0 inspection, 2026-10-05)

These were measured directly from the files and override any conflicting assumption below. They double as golden values for tests.

- **Location:** `Conversations in the wild/CONVURL/CONVURL/` — `convurl.{train,dev,test}.{lst,rttm,uem}`, audio in `wav/wav/*.wav`, plus `wav.zip`. The path contains spaces.
- **Recordings:** 38 (20 `politics(N)`, 18 `scholar(N)`); IDs contain parentheses, so sanitize for filenames (`politics(17)` → `politics-17`). Splits: train 31, dev 3 (politics(17), politics(18), scholar(16)), test 4 (politics(19), politics(20), scholar(17), scholar(18)). ID sets match across lst/uem/rttm/wav; no recording is in two splits.
- **Audio:** all 8 kHz, mono, 16-bit PCM (telephone bandwidth); 24.26 h total; scholar(16) ≈ 75 min, others 28–46 min. All 38 WAVs match `wav.zip` by size and CRC32. No ffmpeg is installed; use stdlib `wave` + `soundfile`.
- **Missing metadata:** no README, licence, transcripts or speaker metadata ship with the data (`transcript_path` is always null). `Speaker Profiles/` is empty. The top-level `CONVURL.zip` that originally sat beside the data is gone — a provenance gap.
- **File formats:** RTTM is standard 10-field with CRLF. `.lst`/`.uem` lack trailing newlines and mix CRLF/LF — parse by whitespace tokens. All RTTM timestamps have exactly 2 decimals (UEM values have 0–1 decimals, e.g. `2574`, `4474.2`) → use integer centiseconds internally.
- **RTTM:** 9,573 segments; speaker labels are local per recording (`speaker_1..N`, contiguous, 4–16 speakers; scholar(2) has 16). `speaker_1` is not reliably the dominant speaker. Durations: min 0.03 s, median 2.87 s, max 310.85 s; 15 segments < 0.25 s. No zero/negative durations, duplicate rows, or same-speaker self-overlap. 9 segments are exactly 0.25 s, so the short-segment threshold is strict (`< 0.25`). One segment, politics(1) (`convurl.train.rttm` line 226), ends at 2669.98 s, 0.103 s past the WAV end (2669.877 s); it is flagged OUT_OF_BOUNDS (LOW) and stays valid within the 0.5 s tolerance.
- **Overlap convention (critical):** 100% of cross-speaker overlap is encoded as identical (start, dur) intervals duplicated per speaker — 2,173 pairs + 105 triplets, zero partial overlaps. A speaker's continuous turn is therefore split at every overlap boundary (merge into turns before turn statistics), and staggered overlap onset/offset is not represented. Adjacent duplicated blocks merge, so there are **2,234 contiguous overlap events** (2,131 peaking at 2 speakers, 103 at 3), not 2,278.
- **Overlap totals:** speech union 84,604.57 s; overlap (≥2 active) 6,358.35 s = 7.52% of speech; 3-speaker 422.00 s; never more than 3 simultaneous speakers. No overlap lies outside the UEM (overlap is identical in FULL and UEM scope; UEM speech union 84,364.96 s). Duration bins are half-open `[lo, hi)`; 64 events end exactly on a bin edge, so the convention matters. Event counts per bin: <0.25 s 0, 0.25–0.5 s 17, 0.5–1 s 216, 1–2 s 775, 2–5 s 953, ≥5 s 273. Per-recording overlap ratio ranges 0.42% (scholar(11)) to 19.17% (scholar(1)).
- **UEM:** all start at 0.0. Politics UEM ≈ floor(wav duration); scholar UEM ends 1–23 s before the WAV. RTTM extends past the UEM end in 33/38 recordings: 17 politics (0.09–0.98 s) and 16 scholar (0.82–23.56 s; all except scholar(7) ≥ 8 s; scholar(4) and scholar(18) do not overshoot).
- **Unannotated audio:** scholar(4) has a 370.1 s unannotated tail, scholar(18) 77.0 s. Largest internal gaps: scholar(17) 37.8 s, politics(6) 25.8 s.
- **Digital silence:** scholar(17) has 38.4 s of exact zeros at 762.16–800.57 s (coincides with its 37.8 s annotation gap, so likely a real dropout); scholar(18) has 27.2 s of zeros at 2436.98–2464.21 s inside its tail. No file clips (max peak −0.05 dBFS).

---

## 2. Team Roles

### Audit Engineer — primary audit engineering owner

The Audit Engineer is responsible for:

- automated corpus inventory
- audio/file integrity checks
- RTTM/UEM parsing and structural validation
- speaker/turn statistics
- overlap statistics
- audit automation
- generating review queues
- generating short review clips
- building the Perceptual Reviewer's review workflow
- importing the Perceptual Reviewer's manual findings
- generating reproducible tables/plots/report inputs
- maintaining data provenance and audit documentation

### Perceptual Reviewer — human perceptual audit / research interpretation owner

The Perceptual Reviewer should **not** need to manually search through recordings or inspect the raw dataset structure.

The reviewer's workflow should be reduced to:

1. open the review interface
2. play a short pre-selected clip
3. see only the metadata needed for that review task
4. choose structured labels
5. optionally write a short note
6. save
7. move immediately to the next sample

The Perceptual Reviewer's time must be used for judgments that humans are better at:

- whether overlap is actually audible
- approximate audible speaker count
- whether the existing annotation appears correct
- recording quality / background conditions
- language characteristics such as Urdu-English code-switching
- uncertainty / ambiguous cases

**Core design rule: every engineering decision should make the Perceptual Reviewer's review faster, simpler, less biased, and less error-prone.**

---

## 3. Audit Goal

The audit is not trying to "clean" CONVURL yet.

The goal is to produce a defensible, reproducible characterization of:

1. what files and annotations actually exist
2. how technically consistent the audio is
3. how internally consistent the RTTM/UEM annotations are
4. how speakers and turns are distributed
5. how much overlap exists according to current annotations
6. what kinds of overlap exist structurally:
   - short vs long
   - 2-speaker vs 3+ speaker
   - per-speaker overlap exposure
   - co-speaker overlap relationships
7. which recordings / regions need manual verification
8. what recording conditions occur
9. what language/code-switching characteristics occur
10. what limitations CONVURL may have for future:
    - overlap-aware diarization
    - overlap-aware transcription
    - speaker-disjoint evaluation
    - possible speaker/sample unlearning
    - possible dataset extension

The final audit should let the team answer questions with **numbers and traceable evidence**, not impressions.

---

## 4. Strict Scope Boundaries

### IN SCOPE

- file inventory
- audio metadata extraction
- file hashes
- audio integrity checks
- RTTM/UEM parsing
- structural annotation validation
- corpus statistics
- speaker statistics
- turn statistics
- exact overlap derivation from RTTM
- overlap duration distributions
- per-speaker overlap exposure
- pairwise co-speaker overlap
- stratified review sampling
- short review-clip generation
- Perceptual Reviewer UI/workflow
- manual-audit result import
- audit agreement subset
- report tables and plots
- future-research readiness statistics
- optional candidate repeated-speaker detection only if core audit is complete

### OUT OF SCOPE FOR THIS 10-DAY AUDIT

Do **not** implement these unless explicitly requested later:

- full transcription of the corpus
- transcript correction
- re-diarization of the whole corpus
- replacing CONVURL ground truth with model predictions
- final train/dev/test splits
- training EEND / pyannote / Mamba / Transformer / Conformer models
- final dataset curation or correction
- full global speaker identity resolution
- machine unlearning algorithms
- membership inference attacks
- source separation
- overlap transcription
- new dataset collection
- semantic overlap labels such as interruption/backchannel unless later requested

Optional pretrained models may be used only as **audit assistants**, never as ground truth.

---

## 5. Core Audit Philosophy

### Automation-first, human-in-the-loop

Run deterministic analysis across **100% of the dataset** whenever possible.

Humans should inspect only:

- statistically selected samples
- suspicious structural cases
- difficult overlap examples
- ambiguous audio
- random control samples
- a small independent double-review subset

The project must avoid a 24-hour manual listen-through.

### Human judgment is authoritative for perceptual questions

Automatic systems may propose:

- suspicious regions
- candidate repeated speakers
- possible overlap disagreement
- unusual audio

But they do not automatically "correct" the dataset.

### Preserve the original data

The original CONVURL release must be treated as immutable.

Never overwrite:

- original audio
- original RTTM
- original UEM
- original metadata

All derived outputs go to separate directories.

---

## 6. Repository Structure

Adopted layout (repo root is the project folder itself):

```text
<repo root>/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── .gitignore
│
├── Conversations in the wild/CONVURL/CONVURL/   # original release, immutable, referenced via config
│
├── configs/
│   └── audit.yaml            # data_root points at the original release (relative path)
│
├── data/
│   ├── 01_intermediate/
│   └── 02_derived/
│
├── src/convurl_audit/        # single importable package
│   ├── common/               # config, paths, ids, timecodes, schemas, io, provenance (frozen)
│   ├── inventory/
│   ├── audio_qc/
│   ├── annotations/
│   ├── speakers/
│   ├── overlap/
│   ├── sampling/
│   ├── clips/
│   ├── review_import/
│   └── reporting/
│
├── tests/
│   ├── fixtures/
│   └── ...
│
├── outputs/
│   ├── tables/
│   ├── figures/
│   ├── logs/
│   └── reports/
│
└── handoff_reviewer/
    ├── README_FOR_REVIEWER.md
    ├── queues/
    ├── clips/
    ├── review_data/
    └── review_app/
```

If the repository already has a structure, inspect it first and adapt rather than forcing this exact layout.

---

## 7. Engineering Requirements

All modules should be:

- deterministic
- restartable
- idempotent where possible
- configuration-driven
- testable on small synthetic fixtures
- safe against partial failures
- explicit about assumptions
- provenance-preserving
- non-destructive

Use a fixed random seed for sampling.

Prefer:

- Parquet for primary machine-readable tables
- CSV only for easy reviewer handoff/export
- JSONL for append-only review logs
- YAML/TOML for configuration

Do not hard-code dataset-specific absolute paths.

---

## 8. Preferred Libraries

Use the simplest reliable stack.

### Core

- Python
- pandas or Polars
- NumPy
- PyArrow / Parquet
- pathlib
- hashlib
- logging

### Audio

- FFmpeg / ffprobe
- soundfile
- torchaudio where useful
- scipy where useful

### Annotation / intervals

- pyannote.core
- intervaltree only if helpful

### Visualization / reporting

- matplotlib
- optional Plotly for interactive exploration

### Review interface

Prefer:

- Streamlit

The Perceptual Reviewer's review flow must be fast and keyboard-friendly if practical.

### Optional future-ready audit assistants

Only after core pipeline is stable:

- pyannote.audio
- Silero VAD
- SpeechBrain ECAPA-TDNN

These outputs must always be labeled **MODEL_ASSISTED** and never treated as ground truth.

---

## 9. Frozen Core Schemas

Before major implementation, inspect these schemas and only change them if there is a clear reason. If changes are necessary, explain the migration in PLAN MODE before editing code.

### 9.1 recordings.parquet

One row per recording.

Required fields:

```text
recording_id
audio_path
duration_sec
sample_rate
channels
codec
file_size
sha256

rttm_path
uem_path
transcript_path

audio_qc_status
audio_qc_flags
```

Useful optional fields:

```text
speech_duration_sec
speaker_count
overlap_duration_sec
overlap_ratio
domain
manual_quality_category
```

### 9.2 segments.parquet

One row per RTTM speaker interval.

```text
segment_id
recording_id
speaker_local_id
start_sec
end_sec
duration_sec
```

Additional fields may include:

```text
inside_uem
source_annotation
structurally_valid
```

### 9.3 annotation_flags.parquet

One row per detected structural issue.

```text
flag_id
recording_id
start_sec
end_sec
speaker_id

flag_type
severity
source
details
```

Examples:

```text
NEGATIVE_START
ZERO_DURATION
OUT_OF_BOUNDS
DUPLICATE_ROW
MISSING_SPEAKER_ID
SAME_SPEAKER_SELF_OVERLAP
MISSING_RTTM
MISSING_UEM
```

Important:

**different-speaker overlap is NOT an error.**

### 9.4 overlap_events.parquet

One row per contiguous interval where at least 2 speakers are active.

```text
event_id
recording_id
start_sec
end_sec
duration_sec

active_speaker_count
speaker_ids
```

Use exact RTTM timestamps.

Do not approximate overlap using coarse fixed time bins if exact intervals can be derived.

### 9.5 speaker_occurrences.parquet

One row per local speaker occurrence in one recording.

```text
recording_id
speaker_local_id

total_speech_sec
clean_speech_sec
overlap_speech_sec
overlap_ratio

turn_count
mean_turn_sec
median_turn_sec

num_overlap_events
num_unique_co_speakers
```

Useful future-ready fields:

```text
possible_global_speaker_id
possible_repeat_speaker
identity_confidence
```

Do not populate identity fields automatically unless an explicit recurrence-analysis module is run.

### 9.6 manual_audit_findings.parquet

Imported from the Perceptual Reviewer's review workflow.

```text
review_id
reviewer_id

recording_id
target_start_sec
target_end_sec

audible_speaker_count
overlap_present

annotation_result

audio_quality
language_condition

confidence
notes
review_timestamp
```

Structured label values should be controlled, not free-text where avoidable.

---

## 10. Exact Overlap Analysis Requirements

Overlap is central to the future project.

Use the current RTTM as the primary source for quantitative overlap characterization.

For each recording calculate:

- total overlap duration
- overlap / total speech
- overlap / recording duration
- number of overlap events
- mean / median overlap duration
- maximum overlap duration
- 2-speaker overlap duration
- 3-speaker overlap duration
- 4+ speaker overlap duration

Duration bins should include at least:

```text
< 0.25 sec
0.25–0.50 sec
0.50–1.00 sec
1.00–2.00 sec
2.00–5.00 sec
≥ 5.00 sec
```

For each speaker calculate:

```text
total speech
clean speech
overlap speech
overlap exposure ratio
number of overlap events
number of unique co-speakers
```

Also calculate pairwise overlap:

```text
speaker A <-> speaker B : total overlapped seconds
```

This produces a speaker/co-speaker entanglement map useful for:

- overlap-aware diarization
- overlap-aware transcription
- possible future speech unlearning
- retained-utility analysis
- dataset-extension planning

---

## 11. Future Unlearning Readiness — Preserve Information, Do Not Implement Unlearning

The audit should retain enough provenance to support future speaker/sample unlearning research.

For every speaker occurrence, it should be possible later to answer:

- how much total speech does this speaker have?
- how much clean speech?
- how much overlap speech?
- what fraction of their speech is overlapped?
- which other speakers overlap with them?
- how many recordings do they appear in?
- are they a candidate repeated speaker across sessions?
- what exact intervals contain them?

This enables later construction of possible forget sets such as:

```text
speaker with mostly clean exposure
speaker with moderate overlap exposure
speaker with heavy overlap exposure
```

Do not perform unlearning during this audit.

---

## 12. Reviewer-First Review Workflow

This is a first-class deliverable, not an afterthought.

The Perceptual Reviewer must NOT need to:

- search through raw WAV files
- manually seek to timestamps
- inspect RTTM syntax
- calculate overlap
- search for suspicious cases
- create review spreadsheets manually
- rename files
- copy findings between tools

The system should prepare everything for the reviewer.

### Required handoff

```text
handoff_reviewer/
├── README_FOR_REVIEWER.md
│
├── queues/
│   ├── quick_scan_queue.csv
│   ├── deep_audit_queue.csv
│   ├── overlap_validation_queue.csv
│   └── double_review_queue.csv
│
├── clips/
│   ├── quick/
│   ├── deep/
│   └── overlap/
│
├── review_app/
│   └── app.py
│
└── review_data/
    └── review_results__{reviewer_id}.jsonl   # one append-only file per reviewer (blind double review)
```

---

## 13. Review Queue Design

### 13.1 Quick scan queue

Purpose:

- recording quality characterization
- background noise/music
- remote/telephone speech
- coarse language characteristics
- rough code-switching characterization

Prefer about 3 short speech-active clips per recording:

- early third
- middle third
- late third

Do not blindly use the first 15 seconds because intros/music may dominate.

Prefer speech-active regions.

Target review clip length:

```text
~15 seconds
```

### 13.2 Deep audit queue

Purpose:

- manual validation of current annotations
- missed overlap
- false overlap
- wrong speaker
- boundary problems
- suspicious or unusual regions

Sampling must be stratified.

Include:

- high-overlap regions
- medium-overlap regions
- low/no-overlap regions
- 2-speaker overlap
- 3+ speaker overlap
- short turns
- long turns
- high speaker-count recordings
- low speaker-count recordings
- structural annotation flags
- clean/random control samples
- multiple source/domain conditions where available

Important:

**Do not construct a queue containing only suspicious cases.**

That would bias the estimated annotation-error rate.

### 13.3 Overlap validation queue

Purpose:

Validate whether RTTM-derived overlap is perceptually plausible.

Include stratified examples across:

```text
very short overlap
short overlap
1–2 sec
2–5 sec
long overlap

2 speakers
3+ speakers
```

The Perceptual Reviewer should answer only simple perceptual questions such as:

```text
Is real overlap audible?
YES / NO / UNCERTAIN

How many simultaneous speakers are clearly audible?
1 / 2 / 3+ / UNCERTAIN
```

Do not require semantic overlap categories yet.

### 13.4 Double-review queue

A subset of the deep audit queue must be independently reviewed by:

- the Perceptual Reviewer
- the Audit Engineer

Neither reviewer should see the other's decision first.

This supports agreement analysis.

Target size can be modest, e.g. roughly 20–30 minutes of audio depending on the final sampling plan.

---

## 14. Avoid Reviewer Bias

For the highest-quality audit:

### Blind the selection reason where possible

Do not tell the Perceptual Reviewer:

> "This is probably a missed overlap."

before they listen.

Instead, use a neutral label such as:

```text
STANDARD_AUDIT_SAMPLE
```

The UI should ideally first ask:

```text
How many speakers do you hear?
Is overlap audible?
```

Then reveal the existing RTTM context if needed for the annotation-correctness question.

This reduces confirmation bias.

---

## 15. Review Clip Generation

The Perceptual Reviewer should never manually seek into a 40-minute recording.

Generate short derived review clips automatically.

For a target region:

```text
target = 14:31.2 – 14:34.1
```

export a clip with context, e.g.:

```text
14:29.2 – 14:36.1
```

Keep:

- original recording ID
- target start/end
- clip start/end
- source audio path
- reason/category
- review ID

Suggested filename pattern:

```text
R017__00-14-31.200__00-14-34.100__AUDIT.wav
```

These clips are temporary review artifacts, not new canonical dataset data.

---

## 16. Review App Requirements

Prefer a simple Streamlit app.

The app should:

- load the assigned queue
- resume from previous progress
- play the prepared clip
- show recording ID and target timestamp
- clearly distinguish target region from context
- provide structured labels
- require minimal typing
- support keyboard shortcuts if practical
- save append-only review records
- preserve reviewer ID
- save uncertainty/confidence
- never overwrite prior reviews silently
- allow correction through a documented revision mechanism

Suggested annotation labels:

```text
CORRECT
MINOR_BOUNDARY_ERROR
WRONG_SPEAKER
MISSED_SPEECH
FALSE_SPEECH
MISSED_OVERLAP
FALSE_OVERLAP
UNCERTAIN
```

Suggested audible speaker count:

```text
0
1
2
3+
UNCERTAIN
```

Suggested confidence:

```text
HIGH
MEDIUM
LOW
```

Suggested language characterization for quick scan:

```text
URDU_DOMINANT
URDU_ENGLISH_MIXED
ENGLISH_DOMINANT
OTHER
UNCERTAIN
```

Suggested recording quality:

```text
CLEAN
MODERATE
DIFFICULT
UNCERTAIN
```

---

## 17. Human Intervention Flags

Explicitly flag where human intervention is required.

### HUMAN REQUIRED — H1

Unreadable / corrupt / contradictory file cases that automation cannot resolve.

### HUMAN REQUIRED — H2

Sanity-listen to a small number of pipeline outputs to verify timestamp alignment and clip generation.

### HUMAN REQUIRED — H3

Perceptual Reviewer quick-scan review for recording conditions and language characteristics.

### HUMAN REQUIRED — H4

Perceptual Reviewer deep annotation-quality audit.

### HUMAN REQUIRED — H5

Perceptual Reviewer overlap perceptual validation.

### HUMAN REQUIRED — H6

Blind double-review by the Audit Engineer for agreement analysis.

### HUMAN REQUIRED — H7

Possible repeated-speaker candidate verification, only if that optional module is run.

Automation must create queues for all of these rather than leaving humans to search manually.

---

## 18. Parallel Claude-Agent Work Model

When implementation begins, prefer several scoped Claude agents instead of one giant agent.

Recommended concurrent modules:

### Agent A1 — inventory + audio QC

Owns:

```text
src/inventory/
src/audio_qc/
```

Produces:

```text
recordings.parquet
audio QC flags
```

### Agent A2 — RTTM/UEM parsing + annotation structure QC

Owns:

```text
src/annotations/
```

Produces:

```text
segments.parquet
annotation_flags.parquet
```

### Agent A3 — speaker / turn statistics

Owns:

```text
src/speakers/
```

Produces:

```text
speaker_occurrences.parquet
speaker summary tables
```

### Agent A4 — exact overlap engine

Owns:

```text
src/overlap/
```

Produces:

```text
overlap_events.parquet
overlap summary tables
pairwise overlap tables
```

### Agent A5 — sampling + Perceptual Reviewer tooling

Owns:

```text
src/sampling/
src/review/
handoff_reviewer/
```

Produces:

```text
review queues
review clips
Streamlit app
```

### Independent QA agent

Reviews:

- schemas
- unit tests
- edge cases
- calculations
- reproducibility
- sampling correctness

It should report findings as:

```text
BLOCKER
HIGH
MEDIUM
LOW
```

### Parallelism rule

Agents may use synthetic fixtures based on frozen schemas so they can code in parallel.

Do not let agents redefine each other's schemas.

Do not let multiple agents edit the same module.

---

## 19. Critical Tests and Invariants

Build tests before trusting full-corpus outputs.

### Audio

Check:

```text
ffprobe duration ~= soundfile duration
```

within a small tolerance.

### Segments

For structurally valid segments:

```text
start >= 0
end > start
end <= recording duration
```

### Speech duration

Important:

```text
sum(per-speaker speech durations)
```

may exceed recording duration because speakers can overlap.

But:

```text
union(all speech intervals) <= recording duration
```

must hold.

### Speaker exposure

For each speaker:

```text
clean_speech_sec + overlap_speech_sec ~= total_speech_sec
```

within numeric tolerance.

### Overlap

Every overlap interval must satisfy:

```text
active_speaker_count >= 2
```

### Sampling

Review queues must:

- be deterministic for the same random seed
- include requested strata
- avoid accidental duplicate review IDs
- include some normal/random controls
- preserve provenance

### Reproducibility

Running the full pipeline twice from the same raw inputs and config should produce equivalent deterministic outputs.

---

## 20. Suggested Execution Order

### Phase 0 — inspect repository and freeze plan

Before writing implementation code:

1. inspect existing repository
2. inspect dataset directory structure
3. inspect actual RTTM/UEM formats
4. inspect existing dependencies
5. inspect any already-written scripts
6. identify mismatches between assumptions and reality
7. produce an implementation plan
8. identify which modules can run in parallel
9. identify schema changes, if any
10. estimate the order of integration

### Phase 1 — foundational modules

Implement:

- inventory/audio QC
- RTTM/UEM parser
- exact segment table
- structural checks

### Phase 2 — corpus characterization

Implement:

- speaker stats
- turn stats
- overlap engine
- pairwise overlap
- corpus summaries

### Phase 3 — Perceptual Reviewer workflow

Implement:

- stratified sampling
- clip generation
- quick scan queue
- deep audit queue
- overlap-validation queue
- double-review queue
- Streamlit app
- append-only results

### Phase 4 — manual audit round

The Perceptual Reviewer reviews prepared queues.

The Audit Engineer independently reviews the locked agreement subset.

### Phase 5 — merge and report

Import human findings and generate:

- measured findings
- human-observed findings
- agreement statistics
- figures
- research-readiness summary
- dataset gaps / future extension inputs

---

## 21. Outputs Must Be Tailored for the Perceptual Reviewer

The pipeline is not complete merely because machine-readable Parquet files exist.

Before calling a module complete, ask:

> Does this output reduce the Perceptual Reviewer's manual work?

Examples:

### Bad handoff

```text
overlap_events.parquet
```

with no clips or queue.

### Good handoff

```text
overlap_validation_queue.csv
+ pre-generated clips
+ review UI
+ simple labels
+ resume support
```

### Bad handoff

```text
annotation_flags.parquet
```

with 500 raw internal flags.

### Good handoff

A curated stratified subset converted into human-review tasks with:

- clear priority
- short audio
- timestamp
- minimal necessary context
- standardized response fields

---

## 22. Separate Three Kinds of Evidence

Final reporting must clearly distinguish:

### A. Measured findings

Directly computed from files/annotations.

Examples:

```text
total hours
speaker counts
turn counts
RTTM-derived overlap ratio
event-duration distribution
```

### B. Human-observed findings

Directly observed by the Perceptual Reviewer / Audit Engineer in sampled audio.

Examples:

```text
missed overlap
incorrect speaker label
music
remote speech
code switching
```

### C. Inferred limitations

Interpretations based on measured + observed evidence.

Example:

```text
CONVURL may under-represent long competitive overlap.
```

Do not present C as though it were a direct whole-corpus measurement.

---

## 23. Required Final Handoff Artifacts

At minimum, the finished audit should produce:

```text
outputs/tables/
    recordings.parquet
    segments.parquet
    annotation_flags.parquet
    speaker_occurrences.parquet
    overlap_events.parquet
    pairwise_overlap.parquet
    manual_audit_findings.parquet

handoff_reviewer/
    README_FOR_REVIEWER.md
    queues/quick_scan_queue.csv
    queues/deep_audit_queue.csv
    queues/overlap_validation_queue.csv
    queues/double_review_queue.csv
    clips/...
    review_app/app.py
    review_data/review_results__{reviewer_id}.jsonl

outputs/figures/
    recording_duration_distribution.png
    speaker_duration_distribution.png
    speakers_per_recording.png
    overlap_ratio_distribution.png
    overlap_duration_distribution.png
    overlap_speaker_count_distribution.png

outputs/reports/
    audit_summary.md
    measured_findings.csv
    observed_findings.csv
    agreement_summary.csv
    research_readiness.md
```

---

## 24. Research-Readiness Questions the Audit Must Eventually Answer

Without doing future experiments yet, the audit should support answers to:

### Diarization readiness

- Are there enough speakers and recordings?
- How balanced is speaker exposure?
- How common are short turns?
- How much overlap exists?
- How much 3+ speaker overlap exists?
- How reliable do current annotations appear in sampled regions?

### Transcription readiness

- Do usable transcripts exist?
- Are they speaker-attributed?
- Are they time aligned?
- Is overlap represented?
- Is code-switching common enough to require explicit handling?

Do not create transcripts during this audit.

### Possible unlearning/privacy readiness

- Can speaker occurrences be traced precisely?
- Do some speakers have enough exposure for later speaker-level forgetting experiments?
- How much clean vs overlapped exposure does each speaker have?
- Which speakers are heavily entangled with co-speakers?
- Are there candidate repeated speakers across recordings?
- Would future forget/retain sets risk speaker leakage?

### Dataset-extension readiness

- Which conditions are underrepresented?
- Is long overlap rare?
- Is 3+ speaker overlap rare?
- Are recording domains narrow?
- Is speaker participation heavily imbalanced?
- Are language conditions insufficiently diverse?

---

## 25. Plan Mode Instructions for Claude Code

When this file is first loaded, **do not immediately implement everything**.

In PLAN MODE:

1. inspect the repository tree
2. inspect actual CONVURL data organization
3. inspect several real RTTM/UEM files
4. inspect any existing scripts/configs
5. confirm what can be reused
6. identify assumptions in this document that do not match reality
7. propose a phased implementation plan
8. identify parallel workstreams
9. specify exact files each workstream will own
10. specify dependencies between workstreams
11. define the smallest end-to-end vertical slice
12. define validation tests for that slice
13. define the first reviewer-facing deliverable
14. estimate which parts require human review
15. avoid scope creep

The first vertical slice should preferably be:

```text
2–3 recordings
→ inventory
→ RTTM parsing
→ overlap calculation
→ review queue
→ clip generation
→ Perceptual Reviewer UI
→ saved review output
```

Only after that works should the system run across the full corpus.

---

## 26. Implementation Priorities

If time becomes tight, prioritize in this order:

### P0 — must work

- immutable raw data
- corpus inventory
- RTTM/UEM parsing
- annotation structure validation
- speaker statistics
- exact overlap statistics
- deterministic review sampling
- clip generation
- Perceptual Reviewer workflow
- import of review findings

### P1 — highly desirable

- plots
- blind double-review
- agreement calculations
- polished summary reports
- audio QC flags

### P2 — optional if core pipeline is stable

- pretrained VAD comparison
- pretrained overlap detector comparison
- speaker-embedding recurrence candidates
- interactive exploratory dashboards

Never sacrifice P0 quality to add P2 features.

---

## 27. Non-Negotiable Quality Rules

1. Never mutate the original CONVURL files.
2. Never silently "fix" annotations.
3. Never treat model outputs as ground truth.
4. Never estimate overlap with coarse bins when exact RTTM boundaries are available.
5. Never ask the Perceptual Reviewer to manually search long recordings.
6. Never create a manual audit sample composed only of suspicious cases.
7. Always include random/control examples.
8. Always preserve recording ID and timestamp provenance.
9. Always make review results attributable to reviewer + timestamp.
10. Always keep measured, observed, and inferred findings separate.
11. Always validate on a small subset before full-corpus processing.
12. Always make outputs deterministic where practical.
13. Always document schema changes.
14. Always prefer the simplest robust implementation that satisfies the audit.
15. Always optimize the human workflow for the Perceptual Reviewer.

---

## 28. Definition of Done

The 10-day audit workflow is successful when the Audit Engineer can run the automated pipeline from original CONVURL files and obtain:

```text
full corpus characterization
+
speaker / turn statistics
+
RTTM-derived overlap analysis
+
structural annotation flags
+
Perceptual Reviewer queues
+
short pre-generated review clips
+
a fast review application
+
imported human findings
+
agreement results
+
final tables/figures/report inputs
```

The Perceptual Reviewer should be able to perform their work without manually navigating the raw dataset.

The ideal human workflow is:

```text
open app
→ play clip
→ answer a few structured questions
→ save
→ next
```

The ideal Audit Engineer workflow is:

```text
run audit pipeline
→ inspect automated QC
→ send prepared queue to the Perceptual Reviewer
→ independently review locked agreement subset
→ import results
→ regenerate final report
```

The final audit should make future dataset curation, overlap-aware diarization/transcription, and possible speaker-unlearning research **easier because the dataset is now quantitatively understood and all evidence is traceable**.
