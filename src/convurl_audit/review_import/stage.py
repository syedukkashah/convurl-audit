"""review_import stage: handoff review_data/*.jsonl + sampling/queue_internal -> manual_audit_findings."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ..common import io, paths
from ..common import schemas as S
from ..common.config import AuditConfig
from ..common.provenance import utc_now, write_run_manifest
from . import core

STAGE = "review_import"


def run(cfg: AuditConfig, recording_ids: Iterable[str] | None = None) -> dict[str, Path]:
    started = utc_now()
    out_dir = paths.ensure(paths.intermediate_dir(cfg, STAGE))
    review_dir = paths.handoff_dir(cfg) / "review_data"
    qi_path = paths.intermediate_dir(cfg, "sampling") / "queue_internal.parquet"

    records, pre_q, files = core.load_review_files(review_dir)
    notes: list[str] = []
    if not files:
        notes.append("no review_results__*.jsonl files found: human review not yet done")
    if qi_path.exists():
        qi = io.read_table(qi_path, S.QUEUE_INTERNAL)
        res = core.import_reviews(records, qi, pre_q)
    else:
        notes.append("sampling/queue_internal.parquet missing (queues not generated in this run); "
                     f"{len(records)} review record(s) not imported")
        res = core.ImportResult(core.finalize(core.pd.DataFrame()), pre_q,
                                {"records_read": len(records) + len(pre_q), "records_valid": 0,
                                 "exact_duplicate_lines": 0, "records_quarantined": len(pre_q),
                                 "findings_rows": 0})
    findings = res.findings
    if recording_ids is not None and len(findings):
        findings = findings[findings["recording_id"].isin(set(recording_ids))].reset_index(drop=True)

    outputs = {
        "manual_audit_findings": io.write_table(findings, out_dir / "manual_audit_findings.parquet",
                                                S.MANUAL_AUDIT_FINDINGS),
        "quarantine": io.write_lines(
            [core.json.dumps(q, sort_keys=True, ensure_ascii=False) for q in res.quarantine],
            out_dir / "quarantine.jsonl"),
    }
    summary = {**res.stats, "review_files": files, "notes": notes,
               "simulated": (review_dir / "SIMULATED").exists()}
    outputs["import_summary"] = io.write_json(summary, out_dir / "import_summary.json")
    inputs = [review_dir / f for f in files] + ([qi_path] if qi_path.exists() else [])
    write_run_manifest(cfg, STAGE, inputs, list(outputs.values()), {"started_at": started, **summary})
    return outputs
