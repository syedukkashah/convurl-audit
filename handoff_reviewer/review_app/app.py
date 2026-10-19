"""CONVURL Perceptual Reviewer app.

Run with run_review.bat (or: python -m streamlit run app.py from this folder).
Loop: play clip -> answer a few structured questions -> save -> next item loads.
All logic lives in review_core.py; this file is only the Streamlit UI.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_core as rc  # noqa: E402

st.set_page_config(page_title="CONVURL Review", page_icon=":headphones:", layout="centered")

# --------------------------------------------------------------------------------------------
# Wording shown to the reviewer (neutral; never hints at why an item was chosen)
# --------------------------------------------------------------------------------------------

QUESTION = {
    ("QUICK", "audio_quality"): "Recording quality",
    ("QUICK", "language_condition"): "Language heard",
    ("QUICK", "background"): "Background sounds",
    ("OVERLAP", "overlap_present"): "Is overlapping speech audible in the TARGET?",
    ("OVERLAP", "audible_speaker_count"): "How many speakers are clearly audible AT THE SAME TIME in the TARGET?",
    ("DEEP", "audible_speaker_count"): "How many different speakers do you hear in the TARGET?",
    ("DEEP", "overlap_present"): "Is overlapping speech audible in the TARGET?",
    ("DEEP", "annotation_result"): "Does the existing annotation look right for the TARGET?",
}
HELP = {
    "audio_quality": "CLEAN: easy to follow. MODERATE: some effort needed. DIFFICULT: hard to follow "
                     "(noise, distortion, far-away voices). All clips are 8 kHz telephone-band; the "
                     "narrow, 'phone-like' sound alone does NOT make a clip DIFFICULT.",
    "language_condition": "URDU DOMINANT: Urdu with at most a few English words. URDU ENGLISH MIXED: "
                          "frequent switching. ENGLISH DOMINANT: mostly English. OTHER: another language.",
    "background": "NONE: only voices. MUSIC / NOISE / CROWD OR APPLAUSE: that sound is clearly present. "
                  "MULTIPLE: more than one of these.",
    "overlap_present": "YES: at some point two or more people speak at the same time. "
                       "Short backchannels ('haan', 'ji') count if they are audible over another voice.",
    "audible_speaker_count": "Count distinct voices. Use UNCERTAIN whenever you are unsure.",
    "annotation_result": "CORRECT: speakers and timing look right. MINOR BOUNDARY ERROR: right speakers, "
                         "edges a little off. WRONG SPEAKER: speech given to the wrong person. MISSED "
                         "SPEECH: audible speech not annotated. FALSE SPEECH: annotated speech where nobody "
                         "talks. MISSED OVERLAP: people talk at once but only one is annotated. FALSE "
                         "OVERLAP: annotated as simultaneous but it is not.",
    "confidence": "How sure are you of these answers? LOW is perfectly fine.",
}
REVIEWER_NAME = {"perceptual_reviewer": "Perceptual Reviewer", "audit_engineer": "Audit Engineer"}
KEY_HINT = "Keyboard: Tab / arrow keys move between choices, Ctrl+Enter saves."

ss = st.session_state
ss.setdefault("shown_at", {})
ss.setdefault("skipped", {})
ss.setdefault("flash", None)
ss.setdefault("revise", None)
ss.setdefault("session_started", time.time())


def pretty(v) -> str:
    return rc.pretty(v)


def reviewer_name(r: str) -> str:
    return REVIEWER_NAME.get(r, pretty(r))


# --------------------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------------------

HANDOFF = rc.resolve_handoff_dir()
try:
    LABELS = rc.load_labels(rc.labels_path(HANDOFF))
except (OSError, ValueError) as exc:
    st.error(f"Could not load labels.json ({exc}). Please contact the Audit Engineer.")
    st.stop()

st.sidebar.title("CONVURL review")
reviewer = st.sidebar.radio("Who is reviewing?", LABELS["reviewers"], index=None,
                            format_func=reviewer_name, key="reviewer")
if reviewer is None:
    st.title("CONVURL listening review")
    st.info("Choose who you are in the sidebar on the left to start.")
    st.stop()

queues = rc.available_queues(HANDOFF, LABELS, reviewer)
if not queues:
    st.error(f"No queue assigned to {reviewer_name(reviewer)} was found in {HANDOFF / 'queues'}. "
             "Please contact the Audit Engineer.")
    st.stop()

records, read_warnings = rc.read_records(HANDOFF, reviewer)
effective = rc.effective_records(records)

queue_items: dict[str, list[rc.Item]] = {}
for q in queues:
    try:
        queue_items[q] = rc.load_queue(HANDOFF, q, LABELS)
    except (OSError, ValueError) as exc:
        st.sidebar.error(f"{pretty(q)} queue could not be read: {exc}")
queues = [q for q in queues if q in queue_items]
if not queues:
    st.stop()


def queue_caption(q: str) -> str:
    d, n = rc.progress(queue_items[q], effective, q)
    return f"{pretty(q)}  ({d}/{n})"


# The option labels must NOT contain progress counts: on Streamlit <= 1.52.x the widget id is
# derived from the displayed labels, so a label that changes after every save gives the selectbox
# a new id and resets it to the first queue. Counts are shown as plain captions instead.
queue = st.sidebar.selectbox("Queue", queues, format_func=pretty, key=f"queue:{reviewer}")
st.sidebar.caption(" · ".join(queue_caption(q) for q in queues))
items = queue_items[queue]

done, total = rc.progress(items, effective, queue)
st.sidebar.progress(done / total if total else 1.0, text=f"{done} / {total} done")

minutes = int((time.time() - ss.session_started) // 60)
st.sidebar.caption(f"This session: {minutes} min")
if minutes >= 60:
    st.sidebar.warning("You have been reviewing for an hour. Please take a break; progress is saved.")

completed = [it for it in items if rc.completed_stages(it, effective, queue)]
with st.sidebar.expander("Revise a previous answer"):
    if not completed:
        st.caption("Nothing saved in this queue yet.")
    else:
        pick = st.selectbox(
            "Saved item", completed, index=None, key=f"revise_pick:{queue}",
            format_func=lambda it: f"#{it.order_index + 1}  {it.review_id}  ({it.recording_id})",
        )
        if st.button("Open for revision", disabled=pick is None):
            ss.revise = (queue, pick.review_id)
            st.rerun()

# --------------------------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------------------------


def context_bar(item: rc.Item) -> None:
    dur = max(item.clip_duration_sec, 1e-6)
    a = min(max(item.target_start_in_clip_sec, 0.0), dur)
    b = min(max(item.target_end_in_clip_sec, a), dur)
    pre, tgt, post = a / dur * 100, (b - a) / dur * 100, (dur - b) / dur * 100
    seg = ("<div style='width:{w:.2f}%;background:{bg};color:{fg};text-align:center;"
           "font-size:0.75rem;line-height:1.6rem;overflow:hidden;white-space:nowrap'>{t}</div>")
    html = (
        "<div style='display:flex;height:1.6rem;border-radius:4px;overflow:hidden;"
        "border:1px solid #8884'>"
        + seg.format(w=pre, bg="#9993", fg="inherit", t="context" if pre > 12 else "")
        + seg.format(w=tgt, bg="#e8590c", fg="#fff", t="TARGET")
        + seg.format(w=post, bg="#9993", fg="inherit", t="context" if post > 12 else "")
        + "</div>"
        f"<div style='display:flex;justify-content:space-between;font-size:0.75rem;opacity:0.7'>"
        f"<span>0.0 s</span><span>target {a:.2f}&ndash;{b:.2f} s</span><span>{dur:.1f} s</span></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def show_item_header(item: rc.Item, position: int) -> bool:
    """Header, target/context bar and audio. Returns False when the clip is missing."""
    st.caption(f"{pretty(queue)} · item {position} of {len(items)} · {item.display_label}")
    st.subheader(f"Recording {item.recording_id}")
    st.markdown(
        f"**Target {item.target_start_in_clip_sec:.2f}–{item.target_end_in_clip_sec:.2f} s** "
        f"within a {item.clip_duration_sec:.1f} s clip  \n"
        f"<span style='opacity:0.7'>Position in the full recording: "
        f"{rc.format_abs_time(item.target_start_sec)}–{rc.format_abs_time(item.target_end_sec)}</span>",
        unsafe_allow_html=True,
    )
    context_bar(item)
    clip = HANDOFF / item.clip_file
    if not item.clip_file or not clip.is_file():
        st.error(f"Audio clip not found ({item.clip_file}). Please tell the Audit Engineer; "
                 "you can skip this item for now.")
        return False
    st.audio(clip.read_bytes(), format="audio/wav", autoplay=True)
    st.caption("Answer about the orange TARGET part only; the grey context is there to help you follow.")
    return True


def show_timeline(item: rc.Item) -> None:
    st.markdown("##### Existing annotation for this clip")
    tl = HANDOFF / item.timeline_file if item.timeline_file else None
    if tl is not None and tl.is_file():
        st.image(str(tl), caption="Annotation timeline (revealed after your first answers)")
    else:
        st.info("No annotation picture is available for this item. Answer UNCERTAIN if you cannot judge.")


def summarize(rec: dict) -> str:
    parts = [f"{pretty(k)}: **{pretty(v)}**" for k, v in rec["answers"].items()]
    parts.append(f"Confidence: **{pretty(rec['confidence'])}**")
    if rec.get("notes"):
        parts.append(f"Notes: {rec['notes']}")
    return " · ".join(parts)


def answer_form(item: rc.Item, stage: str, revise: bool = False) -> None:
    spec = rc.answer_spec(LABELS, item.task_type, stage)
    fkey = f"{queue}|{item.review_id}|{stage}|{'rev' if revise else 'new'}"
    ss.shown_at.setdefault(fkey, time.monotonic())
    with st.form(f"form:{fkey}", enter_to_submit=True):
        answers = {}
        for field, options in spec.items():
            answers[field] = st.radio(
                QUESTION.get((item.task_type, field), pretty(field)), options, index=None,
                horizontal=True, format_func=pretty, help=HELP.get(field), key=f"{fkey}:{field}",
            )
        confidence = st.radio("How confident are you?", LABELS["confidence"], index=None,
                              horizontal=True, format_func=pretty, help=HELP["confidence"],
                              key=f"{fkey}:confidence")
        notes = None
        if stage != "BLIND":
            notes = st.text_input("Notes (optional)", key=f"{fkey}:notes",
                                  placeholder="Anything unusual? Press Enter to save.")
        reason = None
        if revise:
            reason = st.text_input("Reason for this revision (required)", key=f"{fkey}:reason")
        label = "Save revision" if revise else ("Save and reveal annotation" if stage == "BLIND"
                                                else "Save and next")
        submitted = st.form_submit_button(label, type="primary", shortcut="Ctrl+Enter")
        st.caption(KEY_HINT)
    if not submitted:
        return
    clip = HANDOFF / item.clip_file
    try:
        rc.submit(
            handoff_dir=HANDOFF, labels=LABELS, item=item, queue=queue, reviewer_id=reviewer,
            stage=stage, answers=answers, confidence=confidence, notes=notes,
            elapsed_ms=int((time.monotonic() - ss.shown_at[fkey]) * 1000),
            clip_sha256=rc.sha256_file(clip) if clip.is_file() else None,
            queue_sha256=rc.locked_queue_sha256(HANDOFF, queue),
            revise=revise, revision_reason=reason,
        )
    except rc.ReviewError as exc:
        st.error(str(exc))
        return
    except OSError as exc:
        st.error(f"Could not save ({exc}). Nothing was written; please try again.")
        return
    ss.shown_at.pop(fkey, None)
    if revise:
        ss.revise = None
        ss.flash = f"Revision saved for {item.review_id}."
    elif stage == "BLIND":
        ss.flash = "First answers saved. Now look at the existing annotation below."
    else:
        ss.flash = f"Saved {item.review_id}. Next item loaded."
        ss.skipped.get(queue, set()).discard(item.review_id)
    st.rerun()


# --------------------------------------------------------------------------------------------
# Main pane
# --------------------------------------------------------------------------------------------

if ss.flash:
    st.success(ss.flash)
    ss.flash = None
for w in read_warnings:
    st.warning(w)
if rc.queue_lock_mismatch(HANDOFF, queue):
    st.warning("This queue file differs from the locked version. Please tell the Audit Engineer "
               "before continuing.")

by_id = {it.review_id: it for it in items}

if ss.revise and ss.revise[0] == queue and ss.revise[1] in by_id:
    item = by_id[ss.revise[1]]
    st.title("Revise a previous answer")
    ok = show_item_header(item, items.index(item) + 1)
    done_stages = rc.completed_stages(item, effective, queue)
    if len(done_stages) > 1:
        stage = st.radio("Which answers do you want to revise?", done_stages, horizontal=True,
                         index=len(done_stages) - 1, format_func=lambda s: {
                             "BLIND": "First answers (before annotation)",
                             "FINAL": "Annotation judgement"}.get(s, pretty(s)),
                         key=f"revstage:{queue}:{item.review_id}")
    else:
        stage = done_stages[0]
    if item.task_type == "DEEP":
        if stage == "BLIND":
            st.warning("You have already seen the annotation for this item. Only fix clear mistakes "
                       "(for example a mis-click), and say so in the reason. This revision will be "
                       "marked as made after seeing the annotation.")
        show_timeline(item)
    prev = effective[(queue, item.review_id, stage)]
    st.markdown("Currently saved: " + summarize(prev))
    answer_form(item, stage, revise=True)
    if st.button("Cancel revision"):
        ss.revise = None
        st.rerun()
    st.stop()
elif ss.revise:
    ss.revise = None

skipped = ss.skipped.setdefault(queue, set())
idx = rc.resume_index(items, effective, queue, skipped)
if idx is None:
    st.title("Queue finished")
    st.success(f"All {total} items in the {pretty(queue)} queue are saved. Thank you! "
               "Pick another queue in the sidebar, or revise an answer if needed.")
    st.stop()

item = items[idx]
stage = rc.next_stage(item, effective, queue)
clip_ok = show_item_header(item, idx + 1)
if not clip_ok:
    if st.button("Skip this item for now"):
        skipped.add(item.review_id)
        st.rerun()

if item.task_type == "DEEP" and stage == "FINAL":
    blind = effective[(queue, item.review_id, "BLIND")]
    st.markdown("Your first answers (saved): " + summarize(blind))
    show_timeline(item)
    st.markdown("**Step 2 of 2:** judge the existing annotation.")
elif item.task_type == "DEEP":
    st.markdown("**Step 1 of 2:** listen and answer. The existing annotation is shown after you save.")

answer_form(item, stage)