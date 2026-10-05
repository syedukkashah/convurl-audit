"""A5 stratified review sampling: candidate pools, seeded per-stratum selection, review queues.

Outputs (``intermediate_dir(cfg, "sampling")``) never go to the handoff folder: ``queue_internal``
carries the stratum and selection reason, which must stay hidden from reviewers (CLAUDE.md §14).
"""
