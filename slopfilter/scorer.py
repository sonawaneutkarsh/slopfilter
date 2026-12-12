"""Deterministic signal aggregator and safety-floor verdict scorer."""

from __future__ import annotations

from typing import Literal

from slopfilter.config import SlopfilterConfig
from slopfilter.models import PRData, SignalResult, Verdict


def _is_returning_contributor(pr: PRData) -> bool:
    assoc = (pr.author.author_association or "NONE").upper()
    return pr.author.repo_merged_prs >= 1 or assoc in {"OWNER", "MEMBER", "COLLABORATOR"}


def _is_bot_author(pr: PRData) -> bool:
    return bool(pr.author.is_bot or (pr.author.login or "").lower().endswith("[bot]"))


def score_signals(
    pr: PRData,
    signals: list[SignalResult],
    cfg: SlopfilterConfig,
) -> Verdict:
    """Compute bounded 0-100 slop score and conservative triage bucket."""
    fired = [s for s in signals if s.fired]
    raw_score = sum(s.weight for s in fired)

    if cfg.exempt_bots and _is_bot_author(pr):
        note = (
            f"Bot exemption applied: @{pr.author.login} ends in [bot] / is a bot account "
            f"(exempt_bots=true) — scored {cfg.labels.looks_real}."
        )
        return Verdict(
            score=0,
            raw_score=max(0, min(100, raw_score)),
            label=cfg.labels.looks_real,
            bucket="looks-real",
            fired_signals=[],
            all_signals=signals,
            families_fired=[],
            bot_exempted=True,
            reasons=[note],
        )

    score = max(0, min(100, raw_score))

    slop_signals = [s for s in fired if s.family != "disclosure"]
    slop_families = sorted({s.family for s in slop_signals})
    all_families = sorted({s.family for s in fired})
    disclosure_missing = any(s.name == "missing_ai_disclosure" for s in fired)

    bucket: Literal["likely-slop", "needs-info", "looks-real"]
    if score >= cfg.thresholds.likely_slop:
        bucket = "likely-slop"
    elif score >= cfg.thresholds.needs_info:
        bucket = "needs-info"
    else:
        bucket = "looks-real"

    # Opinionated safety guard: no single weak signal or single family can ever
    # convict a PR as `likely-slop`; corroboration from >= 2 families is required.
    multi_family_blocked = False
    if bucket == "likely-slop" and (len(slop_signals) < 2 or len(slop_families) < 2):
        bucket = "needs-info"
        multi_family_blocked = True

    # Opinionated trust floor: returning contributors with prior merged PRs in this
    # repository are never labeled `likely-slop`, even on huge messy refactors.
    trust_floor_applied = False
    if bucket == "likely-slop" and _is_returning_contributor(pr):
        bucket = "needs-info"
        trust_floor_applied = True

    if disclosure_missing and bucket == "looks-real":
        bucket = "needs-info"

    label_map = {
        "likely-slop": cfg.labels.likely_slop,
        "needs-info": cfg.labels.needs_info,
        "looks-real": cfg.labels.looks_real,
    }
    reasons = [s.evidence for s in fired]
    if trust_floor_applied:
        reasons.append(
            f"Trust floor applied: @{pr.author.login} has {pr.author.repo_merged_prs} prior merged PR(s) "
            f"in this repo, capping verdict at {cfg.labels.needs_info}."
        )
    if multi_family_blocked:
        reasons.append(
            f"Multi-family guard applied: only {len(slop_families)} independent signal family fired, "
            f"requiring >=2 for {cfg.labels.likely_slop}."
        )

    return Verdict(
        score=score,
        raw_score=raw_score,
        label=label_map[bucket],
        bucket=bucket,
        fired_signals=fired,
        all_signals=signals,
        families_fired=all_families,
        trust_floor_applied=trust_floor_applied,
        multi_family_blocked=multi_family_blocked,
        disclosure_required_missing=disclosure_missing,
        reasons=reasons,
    )
