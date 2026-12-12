"""Human-friendly, idempotent PR/issue comment rendering."""

from __future__ import annotations

from slopfilter.config import SlopfilterConfig
from slopfilter.github import COMMENT_MARKER
from slopfilter.models import PRData, Verdict

REMEDIATION_HINTS: dict[str, str] = {
    "code_without_tests": "Add tests covering the behavior changes (or explain why existing tests cover them).",
    "no_linked_issue": "Link the related issue (for example, `Fixes #123`) if one exists.",
    "empty_template": "Fill out the template sections in your own words explaining what changed and why.",
    "large_diff_sparse_desc": "Explain the change in your own words (50+ words) or split large diffs into smaller focused PRs.",
    "many_files_touched": "Consider splitting broad multi-file edits into smaller reviewable changes.",
    "generic_filler": "Replace generic summary language with specific technical details and how you verified the fix.",
    "prompt_leakage": "Replace pasted task instructions with your own explanation of the motivation and verification.",
    "invalid_issue_reference": "Check the referenced issue number — make sure it exists and is still open.",
    "hallucinated_file_paths": "Verify that every file path mentioned in the description or commits exists in the repository.",
    "hallucinated_symbols": "Verify that referenced function and class names match actual symbols in the codebase.",
    "duplicate_pr": "Review the linked open PR/issue above; if yours addresses a distinct case, clarify the difference.",
    "missing_ai_disclosure": "Add an AI disclosure section or tick the AI disclosure checkbox in your description.",
    "stale_failing_ci": "Push a follow-up commit fixing the failing CI checks.",
}


def _remediation_steps(verdict: Verdict) -> list[str]:
    steps: list[str] = []
    for sig in verdict.fired_signals:
        hint = REMEDIATION_HINTS.get(sig.name)
        if hint and hint not in steps:
            steps.append(hint)
    return steps


def render_comment(
    pr: PRData,
    verdict: Verdict,
    cfg: SlopfilterConfig,
    *,
    auto_closing: bool = False,
) -> str:
    """Render a polite, auditable comment beginning with `<!-- slopfilter -->`."""
    item_word = "PR" if pr.kind == "pr" else "issue"
    lines: list[str] = [
        COMMENT_MARKER,
        f"### Slopfilter Triage: `{verdict.label}` (score: {verdict.score}/100)",
        "",
    ]

    if auto_closing:
        lines.extend(
            [
                f"Thanks for opening this {item_word}, @{pr.author.login}. This repository has "
                f"`auto_close` enabled for triage scores at or above `{cfg.auto_close_threshold}/100`, "
                f"so this {item_word} has been closed automatically for now.",
                "",
                "Please feel free to **re-open** once the items below are addressed — real contributions "
                "are always welcome!",
                "",
            ]
        )
    elif verdict.bucket == "looks-real":
        lines.extend(
            [
                f"Thanks for the contribution, @{pr.author.login}! Automated triage signals look good for maintainer review.",
                "",
            ]
        )
    elif verdict.bucket == "needs-info":
        lines.extend(
            [
                f"Thanks for opening this {item_word}, @{pr.author.login}! A few quick details would help maintainers review this faster:",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"Thanks for opening this {item_word}, @{pr.author.login}. Automated triage flagged several high-signal issues that usually indicate an unverified or incomplete submission.",
                "",
            ]
        )

    if verdict.bot_exempted:
        lines.extend(
            [
                f"> **Bot exemption applied:** `@{pr.author.login}` is an automated bot account "
                f"(`exempt_bots: true`) — triaged as `{cfg.labels.looks_real}`.",
                "",
            ]
        )
    elif verdict.trust_floor_applied:
        lines.extend(
            [
                f"> **Trust floor applied:** Returning contributor with {pr.author.repo_merged_prs} prior merged PR(s) "
                f"in this repository — verdict is capped at `{cfg.labels.needs_info}`.",
                "",
            ]
        )
    elif verdict.multi_family_blocked:
        lines.extend(
            [
                f"> **Safety guard applied:** Only {len(verdict.families_fired)} signal family fired; "
                f"`{cfg.labels.likely_slop}` requires corroboration from at least 2 independent families.",
                "",
            ]
        )

    if verdict.disclosure_required_missing:
        lines.extend(
            [
                "> **AI disclosure requested:** This repository asks contributors to include an AI disclosure note or check the AI disclosure box before review.",
                "",
            ]
        )

    if verdict.fired_signals:
        lines.append("#### Signals detected")
        for sig in verdict.fired_signals:
            weight_str = f"+{sig.weight}" if sig.weight > 0 else "info"
            lines.append(f"- **`{sig.name}`** ({weight_str}): {sig.evidence}")
        lines.append("")
    else:
        lines.append("#### Signals detected")
        lines.append("- None (0 risk signals fired).")
        lines.append("")

    steps = _remediation_steps(verdict)
    if steps and verdict.bucket != "looks-real":
        lines.append("#### What would change this verdict")
        for step in steps:
            lines.append(f"- {step}")
        lines.append("")

    lines.append(
        "<sub>Deterministic triage by Slopfilter — no LLM or external model was used. Every signal above is derived directly from repository metadata and the diff.</sub>"
    )
    return "\n".join(lines)
