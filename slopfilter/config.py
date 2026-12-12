"""Configuration loading and validation for `.slopfilter.yml`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_WEIGHTS: dict[str, int] = {
    "first_time_contributor": 8,
    "new_account": 13,
    "zero_prior_merged_prs": 7,
    "large_diff_sparse_desc": 25,
    "many_files_touched": 15,
    "code_without_tests": 15,
    "empty_template": 20,
    "no_linked_issue": 8,
    "generic_filler": 20,
    "prompt_leakage": 30,
    "invalid_issue_reference": 25,
    "hallucinated_file_paths": 25,
    "hallucinated_symbols": 20,
    "duplicate_pr": 35,
    # Disclosure is intentionally 0 weight toward slop: missing disclosure triggers
    # `needs-info` politely without ever pushing a real PR into `likely-slop`.
    "missing_ai_disclosure": 0,
    "stale_failing_ci": 20,
}


@dataclass(slots=True)
class ThresholdsConfig:
    likely_slop: int = 60
    needs_info: int = 30


@dataclass(slots=True)
class LabelsConfig:
    likely_slop: str = "likely-slop"
    needs_info: str = "needs-info"
    looks_real: str = "looks-real"

    def all_managed(self) -> tuple[str, str, str]:
        return (self.likely_slop, self.needs_info, self.looks_real)


@dataclass(slots=True)
class FirstTimeContributorLimits:
    min_account_age_days: int = 30
    max_files_touched: int = 20
    max_diff_lines: int = 1000


@dataclass(slots=True)
class ShapeConfig:
    large_diff_lines: int = 1000
    min_words_for_large_diff: int = 50
    max_files_touched: int = 20


@dataclass(slots=True)
class DuplicationConfig:
    similarity_threshold: float = 0.80


@dataclass(slots=True)
class CIConfig:
    stale_hours: float = 48.0


@dataclass(slots=True)
class SlopfilterConfig:
    """Runtime configuration parsed from `.slopfilter.yml`."""

    thresholds: ThresholdsConfig = field(default_factory=ThresholdsConfig)
    labels: LabelsConfig = field(default_factory=LabelsConfig)
    require_ai_disclosure: bool = False
    exempt_bots: bool = True
    first_time_contributor_limits: FirstTimeContributorLimits = field(
        default_factory=FirstTimeContributorLimits
    )
    shape: ShapeConfig = field(default_factory=ShapeConfig)
    duplication: DuplicationConfig = field(default_factory=DuplicationConfig)
    ci: CIConfig = field(default_factory=CIConfig)
    # Opinionated default: never auto-close unless maintainer explicitly opts in.
    auto_close: bool = False
    auto_close_threshold: int = 80
    weights: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SlopfilterConfig":
        raw = data or {}
        if not isinstance(raw, dict):
            raise ValueError(".slopfilter.yml root must be a YAML mapping")

        thresh_raw = raw.get("thresholds") or {}
        thresholds = ThresholdsConfig(
            likely_slop=int(thresh_raw.get("likely_slop", 60)),
            needs_info=int(thresh_raw.get("needs_info", 30)),
        )
        if not (0 <= thresholds.needs_info <= thresholds.likely_slop <= 100):
            raise ValueError(
                "Invalid thresholds: require 0 <= needs_info <= likely_slop <= 100"
            )

        labels_raw = raw.get("labels") or {}
        labels = LabelsConfig(
            likely_slop=str(labels_raw.get("likely_slop", "likely-slop")),
            needs_info=str(labels_raw.get("needs_info", "needs-info")),
            looks_real=str(labels_raw.get("looks_real", "looks-real")),
        )

        ftc_raw = raw.get("first_time_contributor_limits") or {}
        ftc_limits = FirstTimeContributorLimits(
            min_account_age_days=int(ftc_raw.get("min_account_age_days", 30)),
            max_files_touched=int(ftc_raw.get("max_files_touched", 20)),
            max_diff_lines=int(ftc_raw.get("max_diff_lines", 1000)),
        )

        shape_raw = raw.get("shape") or {}
        shape = ShapeConfig(
            large_diff_lines=int(shape_raw.get("large_diff_lines", 1000)),
            min_words_for_large_diff=int(shape_raw.get("min_words_for_large_diff", 50)),
            max_files_touched=int(shape_raw.get("max_files_touched", 20)),
        )

        dup_raw = raw.get("duplication") or {}
        similarity_threshold = float(dup_raw.get("similarity_threshold", 0.80))
        if not (0.0 < similarity_threshold <= 1.0):
            raise ValueError("duplication.similarity_threshold must be in (0.0, 1.0]")
        duplication = DuplicationConfig(similarity_threshold=similarity_threshold)

        ci_raw = raw.get("ci") or {}
        ci = CIConfig(stale_hours=float(ci_raw.get("stale_hours", 48.0)))

        auto_close = bool(raw.get("auto_close", False))
        auto_close_threshold = int(raw.get("auto_close_threshold", 80))
        if not (0 <= auto_close_threshold <= 100):
            raise ValueError("auto_close_threshold must be between 0 and 100")

        weights = dict(DEFAULT_WEIGHTS)
        raw_weights = raw.get("weights") or {}
        if not isinstance(raw_weights, dict):
            raise ValueError("weights must be a mapping of signal_name -> integer")
        for key, value in raw_weights.items():
            weights[str(key)] = int(value)

        return cls(
            thresholds=thresholds,
            labels=labels,
            require_ai_disclosure=bool(raw.get("require_ai_disclosure", False)),
            exempt_bots=bool(raw.get("exempt_bots", True)),
            first_time_contributor_limits=ftc_limits,
            shape=shape,
            duplication=duplication,
            ci=ci,
            auto_close=auto_close,
            auto_close_threshold=auto_close_threshold,
            weights=weights,
        )

    def with_overrides(self, overrides: dict[str, Any] | None) -> "SlopfilterConfig":
        """Return a new config merged with partial overrides."""
        if not overrides:
            return self
        base: dict[str, Any] = {
            "thresholds": {
                "likely_slop": self.thresholds.likely_slop,
                "needs_info": self.thresholds.needs_info,
            },
            "labels": {
                "likely_slop": self.labels.likely_slop,
                "needs_info": self.labels.needs_info,
                "looks_real": self.labels.looks_real,
            },
            "require_ai_disclosure": self.require_ai_disclosure,
            "exempt_bots": self.exempt_bots,
            "first_time_contributor_limits": {
                "min_account_age_days": self.first_time_contributor_limits.min_account_age_days,
                "max_files_touched": self.first_time_contributor_limits.max_files_touched,
                "max_diff_lines": self.first_time_contributor_limits.max_diff_lines,
            },
            "shape": {
                "large_diff_lines": self.shape.large_diff_lines,
                "min_words_for_large_diff": self.shape.min_words_for_large_diff,
                "max_files_touched": self.shape.max_files_touched,
            },
            "duplication": {
                "similarity_threshold": self.duplication.similarity_threshold,
            },
            "ci": {
                "stale_hours": self.ci.stale_hours,
            },
            "auto_close": self.auto_close,
            "auto_close_threshold": self.auto_close_threshold,
            "weights": dict(self.weights),
        }
        for key, val in overrides.items():
            if isinstance(val, dict) and isinstance(base.get(key), dict):
                base[key] = {**base[key], **val}
            else:
                base[key] = val
        return SlopfilterConfig.from_dict(base)


def load_config(
    config_path: str | Path | None = None,
    *,
    workspace_dir: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> SlopfilterConfig:
    """Load `.slopfilter.yml` from explicit path, workspace root, or CWD; else defaults."""
    candidates: list[Path] = []
    if config_path is not None:
        explicit = Path(config_path)
        if explicit.is_absolute():
            candidates.append(explicit)
        else:
            if workspace_dir is not None:
                candidates.append(Path(workspace_dir) / explicit)
            candidates.append(Path.cwd() / explicit)
    else:
        if workspace_dir is not None:
            candidates.append(Path(workspace_dir) / ".slopfilter.yml")
        candidates.append(Path.cwd() / ".slopfilter.yml")

    loaded_data: dict[str, Any] | None = None
    for path in candidates:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            loaded_data = yaml.safe_load(text) or {}
            break

    cfg = SlopfilterConfig.from_dict(loaded_data)
    return cfg.with_overrides(overrides)
