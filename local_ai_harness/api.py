"""Public, in-process Python interface for the local AI harness."""
from local_ai_harness.dispatch.runner import dispatch
from local_ai_harness.log_analysis import analyze_log, inspect_log
from local_ai_harness.media_judgment import judge_media
from local_ai_harness.results import RunResult
from local_ai_harness.tasks.workloads import (
    AssignRequest, DedupRequest, ImpactRequest, MinutesRequest, ReconcileRequest,
    ReportRequest, SearchRequest, WorkloadRequest, run_workload,
)

__all__ = [
    "AssignRequest", "DedupRequest", "ImpactRequest", "MinutesRequest", "ReconcileRequest",
    "ReportRequest", "RunResult", "SearchRequest", "WorkloadRequest", "analyze_log", "dispatch", "inspect_log",
    "judge_media", "run_workload",
]
