"""Command-line interface for Slopfilter (`check` and `scan`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Sequence

from slopfilter.comment import render_comment
from slopfilter.config import load_config
from slopfilter.github import GitHubAPIError, GitHubClient, resolve_github_token
from slopfilter.triage import (
    FixtureCase,
    evaluate_fixture_case,
    load_fixture_cases,
    scan_repository_with_status,
    triage_item,
)

TARGET_RE = re.compile(
    r"^(?:https?://github\.com/)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"(?:#|/pull/|/issues/)(\d+)/?$"
)


def parse_pr_target(target: str) -> tuple[str, str, int, str | None]:
    """Parse `owner/repo#123` or a GitHub PR/issue URL into (owner, repo, number, kind_hint)."""
    cleaned = target.strip()
    match = TARGET_RE.match(cleaned)
    if not match:
        raise ValueError(
            f"Invalid target '{target}'. Expected format 'owner/repo#123' or GitHub PR/issue URL."
        )
    full_repo, num_str = match.group(1), match.group(2)
    owner, repo = full_repo.split("/", 1)
    kind_hint: str | None = None
    if "/pull/" in cleaned:
        kind_hint = "pr"
    elif "/issues/" in cleaned:
        kind_hint = "issue"
    return owner, repo, int(num_str), kind_hint


def parse_repo_slug(repo_slug: str) -> tuple[str, str]:
    cleaned = repo_slug.strip().removeprefix("https://github.com/").strip("/")
    if "/" not in cleaned or cleaned.count("/") != 1:
        raise ValueError(f"Invalid repository '{repo_slug}'. Expected 'owner/repo'.")
    owner, repo = cleaned.split("/", 1)
    return owner, repo


def _format_table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt.format(*headers), sep]
    for row in rows:
        lines.append(fmt.format(*row))
    return "\n".join(lines)


def _print_single_verdict(
    *,
    identifier: str,
    title: str,
    author: str,
    score: int,
    label: str,
    fired_signals: list,
    show_comment: str | None = None,
) -> None:
    print(f"Target:  {identifier} — {title}")
    print(f"Author:  @{author}")
    print(f"Verdict: {label} (score: {score}/100)")
    if fired_signals:
        print("Signals:")
        for sig in fired_signals:
            w = f"+{sig.weight}" if sig.weight > 0 else "info"
            print(f"  - {sig.name} ({w}): {sig.evidence}")
    else:
        print("Signals: none fired")
    if show_comment:
        print("\nComment preview:\n" + "-" * 60)
        print(show_comment)


def _run_fixtures_check(args: argparse.Namespace) -> int:
    base_cfg = load_config(args.config)
    cases = load_fixture_cases(args.fixtures_file, base_config=base_cfg)

    selected: list[FixtureCase] = cases
    if args.case:
        selected = [c for c in cases if c.case_id == args.case]
        if not selected:
            print(f"Fixture case '{args.case}' not found.", file=sys.stderr)
            return 2
    elif args.target:
        _, _, num, _ = parse_pr_target(args.target)
        selected = [c for c in cases if c.pr.number == num]
        if not selected:
            print(f"Fixture PR #{num} not found in fixtures.", file=sys.stderr)
            return 2

    if args.json:
        payload = []
        for case in selected:
            verdict = evaluate_fixture_case(case)
            payload.append(
                {
                    "id": case.case_id,
                    "number": case.pr.number,
                    "expected_label": case.expected_label,
                    **verdict.to_dict(),
                }
            )
        print(json.dumps(payload, indent=2))
        return 0

    if len(selected) == 1:
        case = selected[0]
        verdict = evaluate_fixture_case(case)
        comment = render_comment(case.pr, verdict, case.config)
        _print_single_verdict(
            identifier=f"#{case.pr.number} ({case.case_id})",
            title=case.pr.title,
            author=case.pr.author.login,
            score=verdict.score,
            label=verdict.label,
            fired_signals=verdict.fired_signals,
            show_comment=comment,
        )
        return 0

    rows: list[list[str]] = []
    counts = {"likely-slop": 0, "needs-info": 0, "looks-real": 0}
    for case in selected:
        verdict = evaluate_fixture_case(case)
        counts[verdict.bucket] += 1
        sigs = ", ".join(s.name for s in verdict.fired_signals) or (
            "bot_exempt" if verdict.bot_exempted else "none"
        )
        rows.append(
            [
                f"#{case.pr.number}",
                case.case_id,
                str(verdict.score),
                verdict.label,
                case.expected_label,
                sigs[:60],
            ]
        )
    print(
        _format_table(
            rows,
            headers=["PR", "Case", "Score", "Verdict", "Expected", "Fired Signals"],
        )
    )
    print(
        f"\nSummary ({len(selected)} fixtures): "
        f"likely-slop={counts['likely-slop']}, "
        f"needs-info={counts['needs-info']}, "
        f"looks-real={counts['looks-real']}"
    )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    if args.fixtures:
        return _run_fixtures_check(args)

    if not args.target:
        print("Error: TARGET (e.g. owner/repo#123) is required unless --fixtures is passed.", file=sys.stderr)
        return 2

    owner, repo, number, kind_hint = parse_pr_target(args.target)
    cfg = load_config(args.config)
    token = resolve_github_token(allow_gh_cli=True)
    client = GitHubClient(token=token)
    local_path = Path(args.repo_path) if args.repo_path else None

    outcome = triage_item(
        client,
        owner,
        repo,
        number,
        cfg,
        kind=kind_hint,  # type: ignore[arg-type]
        dry_run=not args.apply,
        scan_mode=False,
        local_repo_path=local_path,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "repository": f"{owner}/{repo}",
                    "number": outcome.pr.number,
                    "kind": outcome.pr.kind,
                    "applied": outcome.applied,
                    "closed": outcome.closed,
                    **outcome.verdict.to_dict(),
                },
                indent=2,
            )
        )
        return 0

    _print_single_verdict(
        identifier=f"{owner}/{repo}#{outcome.pr.number}",
        title=outcome.pr.title,
        author=outcome.pr.author.login,
        score=outcome.verdict.score,
        label=outcome.verdict.label,
        fired_signals=outcome.verdict.fired_signals,
        show_comment=outcome.comment_body if args.show_comment else None,
    )
    if outcome.applied:
        print(
            f"\nApplied label '{outcome.verdict.label}' and {outcome.comment_action or 'upserted'} comment."
        )
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    if args.fixtures:
        args.target = None
        args.case = None
        return _run_fixtures_check(args)

    if not args.repo:
        print("Error: REPO (e.g. owner/repo) is required unless --fixtures is passed.", file=sys.stderr)
        return 2

    owner, repo = parse_repo_slug(args.repo)
    cfg = load_config(args.config)
    token = resolve_github_token(allow_gh_cli=True)
    client = GitHubClient(token=token)
    local_path = Path(args.repo_path) if args.repo_path else None

    scan_res = scan_repository_with_status(
        client,
        owner,
        repo,
        cfg,
        limit=args.limit,
        local_repo_path=local_path,
    )
    outcomes = scan_res.outcomes

    if args.json:
        print(
            json.dumps(
                {
                    "repository": f"{owner}/{repo}",
                    "stopped_early": scan_res.stopped_early,
                    "stopped_at_pr": scan_res.stopped_at_pr,
                    "stop_reason": scan_res.stop_reason,
                    "items": [
                        {
                            "number": o.pr.number,
                            "title": o.pr.title,
                            "author": o.pr.author.login,
                            "html_url": o.pr.html_url,
                            **o.verdict.to_dict(),
                        }
                        for o in outcomes
                    ],
                },
                indent=2,
            )
        )
        return 0

    if not outcomes:
        if scan_res.stopped_early:
            print(
                f"Scan stopped cleanly at PR #{scan_res.stopped_at_pr}: {scan_res.stop_reason}",
                file=sys.stderr,
            )
            return 1
        print(f"No open pull requests found in {owner}/{repo}.")
        return 0

    rows: list[list[str]] = []
    counts = {"likely-slop": 0, "needs-info": 0, "looks-real": 0}
    for o in outcomes:
        counts[o.verdict.bucket] += 1
        sigs = ", ".join(s.name for s in o.verdict.fired_signals) or (
            "bot_exempt" if o.verdict.bot_exempted else "none"
        )
        clean_title = " ".join(o.pr.title.split())
        title_short = (clean_title[:38] + "...") if len(clean_title) > 41 else clean_title
        rows.append(
            [
                f"#{o.pr.number}",
                title_short,
                f"@{o.pr.author.login}",
                str(o.verdict.score),
                o.verdict.label,
                sigs[:55],
            ]
        )

    print(
        _format_table(
            rows,
            headers=["PR", "Title", "Author", "Score", "Verdict", "Fired Signals"],
        )
    )
    print(
        f"\nDry-run scan complete for {owner}/{repo} ({len(outcomes)} PRs): "
        f"likely-slop={counts['likely-slop']}, "
        f"needs-info={counts['needs-info']}, "
        f"looks-real={counts['looks-real']}"
    )
    if scan_res.stopped_early:
        print(
            f"Note: scan stopped cleanly at PR #{scan_res.stopped_at_pr} due to GitHub rate limit: "
            f"{scan_res.stop_reason}",
            file=sys.stderr,
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slopfilter",
        description="Deterministic, zero-LLM PR and issue triage gate.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_p = subparsers.add_parser("check", help="Score a single PR/issue or run fixtures.")
    check_p.add_argument("target", nargs="?", help="Target PR/issue like owner/repo#123")
    check_p.add_argument("--fixtures", action="store_true", help="Run against local fixtures/cases.json (zero network)")
    check_p.add_argument("--fixtures-file", help="Path to custom fixtures JSON")
    check_p.add_argument("--case", help="Run only a specific fixture case ID")
    check_p.add_argument("--config", help="Path to .slopfilter.yml")
    check_p.add_argument("--repo-path", help="Local checkout path for offline file/symbol grep")
    check_p.add_argument("--apply", action="store_true", help="Apply label and upsert comment on GitHub")
    check_p.add_argument("--show-comment", action="store_true", help="Print rendered comment body")
    check_p.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    check_p.set_defaults(func=_cmd_check)

    scan_p = subparsers.add_parser("scan", help="Dry-run triage across open PRs in a repo.")
    scan_p.add_argument("repo", nargs="?", help="Repository slug like owner/repo")
    scan_p.add_argument("--fixtures", action="store_true", help="Dry-run scan over fixtures/cases.json (zero network)")
    scan_p.add_argument("--fixtures-file", help="Path to custom fixtures JSON")
    scan_p.add_argument("--config", help="Path to .slopfilter.yml")
    scan_p.add_argument("--repo-path", help="Local checkout path for offline file/symbol grep")
    scan_p.add_argument("--limit", type=int, default=25, help="Max open PRs to scan (default: 25)")
    scan_p.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    scan_p.set_defaults(func=_cmd_scan)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, GitHubAPIError) as exc:
        print(f"slopfilter error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
