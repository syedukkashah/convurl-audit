"""A7 review import: append-only reviewer JSONL logs -> manual_audit_findings (CLAUDE.md §9.6).

Invalid / unknown / malformed records are quarantined with a reason, never silently dropped and
never fatal. Revision chains are resolved per (review_id, reviewer_id, stage); DEEP BLIND + FINAL
are merged into one row, keeping the ORIGINAL blind answers for agreement analysis.
"""
