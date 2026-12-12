"""Slopfilter: deterministic, zero-LLM PR and issue triage gate."""

from slopfilter.config import SlopfilterConfig, load_config
from slopfilter.models import AuthorInfo, CIStatus, FileChange, OpenItem, PRData, SignalResult, Verdict
from slopfilter.scorer import score_signals
from slopfilter.signals import evaluate_signals

__all__ = [
    "AuthorInfo",
    "CIStatus",
    "FileChange",
    "OpenItem",
    "PRData",
    "SignalResult",
    "SlopfilterConfig",
    "Verdict",
    "evaluate_signals",
    "load_config",
    "score_signals",
]
