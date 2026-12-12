"""Typed data models for Slopfilter PR/issue triage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

ItemKind = Literal["pr", "issue"]


@dataclass(slots=True)
class AuthorInfo:
    """Metadata about the PR or issue author."""

    login: str
    account_age_days: int | None = None
    repo_merged_prs: int = 0
    total_merged_prs: int | None = 0
    author_association: str = "NONE"
    is_bot: bool = False


@dataclass(slots=True)
class FileChange:
    """Single changed file in a PR diff."""

    filename: str
    additions: int = 0
    deletions: int = 0
    patch: str = ""
    status: str = "modified"

    @property
    def total_changes(self) -> int:
        return self.additions + self.deletions


@dataclass(slots=True)
class OpenItem:
    """Another open PR or issue in the repository for duplicate comparison."""

    number: int
    kind: ItemKind
    title: str
    body: str = ""
    html_url: str = ""
    created_at: str = ""
    author_login: str = ""


@dataclass(slots=True)
class CIStatus:
    """Summary of CI checks on the PR head commit."""

    first_run_failed: bool = False
    failing_checks: int = 0
    followup_commits: int = 0
    hours_since_last_commit: float = 0.0


@dataclass(slots=True)
class PRData:
    """Normalized representation of a PR or issue evaluated by signals."""

    number: int
    title: str
    body: str
    author: AuthorInfo
    kind: ItemKind = "pr"
    repository: str = ""
    html_url: str = ""
    created_at: str = ""
    state: str = "open"
    labels: list[str] = field(default_factory=list)
    files: list[FileChange] = field(default_factory=list)
    commits: list[str] = field(default_factory=list)
    repo_tree: list[str] = field(default_factory=list)
    repo_files: dict[str, str] = field(default_factory=dict)
    repo_symbols: set[str] | None = None
    open_items: list[OpenItem] = field(default_factory=list)
    referenced_issues: dict[int, dict[str, Any]] = field(default_factory=dict)
    ci: CIStatus | None = None
    symbol_lookup: Callable[[str], bool | None] | None = None


@dataclass(slots=True)
class SignalResult:
    """Output of a single deterministic signal check."""

    name: str
    family: str
    fired: bool
    weight: int
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "fired": self.fired,
            "weight": self.weight,
            "evidence": self.evidence,
        }


@dataclass(slots=True)
class Verdict:
    """Final deterministic triage decision produced by the scorer."""

    score: int
    raw_score: int
    label: str
    bucket: Literal["likely-slop", "needs-info", "looks-real"]
    fired_signals: list[SignalResult]
    all_signals: list[SignalResult]
    families_fired: list[str]
    trust_floor_applied: bool = False
    multi_family_blocked: bool = False
    disclosure_required_missing: bool = False
    bot_exempted: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "raw_score": self.raw_score,
            "label": self.label,
            "bucket": self.bucket,
            "families_fired": self.families_fired,
            "trust_floor_applied": self.trust_floor_applied,
            "multi_family_blocked": self.multi_family_blocked,
            "disclosure_required_missing": self.disclosure_required_missing,
            "bot_exempted": self.bot_exempted,
            "fired_signals": [s.to_dict() for s in self.fired_signals],
            "reasons": self.reasons,
        }
