"""Orchestration layer connecting GitHub/fixtures, signals, scorer, and comments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

from slopfilter.comment import render_comment
from slopfilter.config import SlopfilterConfig
from slopfilter.github import COMMENT_MARKER, GitHubAPIError, GitHubClient, GitHubRateLimitError
from slopfilter.models import AuthorInfo, CIStatus, FileChange, ItemKind, OpenItem, PRData, Verdict
from slopfilter.scorer import score_signals
from slopfilter.signals import evaluate_signals, extract_closing_issue_references

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
    }
)

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".mjs",
        ".cjs",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".rb",
        ".php",
        ".c",
        ".cc",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".swift",
        ".scala",
        ".sh",
        ".md",
        ".yml",
        ".yaml",
        ".toml",
        ".json",
        ".sql",
    }
)


@dataclass(slots=True)
class TriageOutcome:
    """Result of triaging a single PR or issue."""

    pr: PRData
    verdict: Verdict
    comment_body: str
    applied: bool
    comment_action: str | None = None
    closed: bool = False


@dataclass(slots=True)
class ScanResult:
    """Summary of a repository scan, including early rate-limit stop metadata."""

    outcomes: list[TriageOutcome]
    stopped_early: bool = False
    stopped_at_pr: int | None = None
    stop_reason: str = ""


@dataclass(slots=True)
class FixtureCase:
    """Single labeled case loaded from `fixtures/cases.json`."""

    case_id: str
    description: str
    expected_label: str
    tags: list[str]
    scan_mode: bool
    config: SlopfilterConfig
    pr: PRData


def load_local_repo_snapshot(repo_path: Path) -> tuple[list[str], dict[str, str]]:
    """Collect relative file paths and text contents from a local checkout."""
    tree: list[str] = []
    contents: dict[str, str] = {}
    root = repo_path.resolve()
    if not root.is_dir():
        return tree, contents

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
        for fname in filenames:
            full = Path(dirpath) / fname
            rel = full.relative_to(root).as_posix()
            tree.append(rel)
            if full.suffix.lower() in TEXT_EXTENSIONS:
                try:
                    if full.stat().st_size <= 256 * 1024:
                        contents[rel] = full.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
    return tree, contents


def build_pr_data_from_github(
    client: GitHubClient,
    owner: str,
    repo: str,
    number: int,
    *,
    kind: ItemKind | None = None,
    raw_item: dict[str, Any] | None = None,
    scan_mode: bool = False,
    open_items_cache: list[OpenItem] | None = None,
    repo_tree_cache: list[str] | None = None,
    local_repo_path: Path | None = None,
    now: datetime | None = None,
) -> PRData:
    """Fetch PR or issue context from GitHub REST API via `GitHubClient`."""
    resolved_kind: ItemKind
    if raw_item is not None:
        resolved_kind = kind or ("pr" if "head" in raw_item or "pull_request" in raw_item else "issue")
    elif kind == "issue":
        raw_item = client.get_issue(owner, repo, number)
        resolved_kind = "issue"
    elif kind == "pr":
        raw_item = client.get_pr(owner, repo, number)
        resolved_kind = "pr"
    else:
        try:
            raw_item = client.get_pr(owner, repo, number)
            resolved_kind = "pr"
        except GitHubAPIError as exc:
            if exc.status_code != 404:
                raise
            raw_item = client.get_issue(owner, repo, number)
            resolved_kind = "issue"

    user_obj = raw_item.get("user") or {}
    username = user_obj.get("login") or "unknown"
    assoc = raw_item.get("author_association") or "NONE"
    author_dict = client.get_author(
        owner, repo, username, author_association=assoc, now=now
    )
    raw_total_merged = author_dict.get("total_merged_prs", 0)
    author = AuthorInfo(
        login=author_dict.get("login", username),
        account_age_days=author_dict.get("account_age_days"),
        repo_merged_prs=int(author_dict.get("repo_merged_prs", 0)),
        total_merged_prs=int(raw_total_merged) if raw_total_merged is not None else None,
        author_association=author_dict.get("author_association", assoc),
        is_bot=bool(author_dict.get("is_bot", False) or username.lower().endswith("[bot]")),
    )

    files: list[FileChange] = []
    commit_messages: list[str] = []
    ci_status: CIStatus | None = None
    ref_sha = "HEAD"

    if resolved_kind == "pr":
        raw_files = client.list_pr_files(owner, repo, number)
        files = [
            FileChange(
                filename=f.get("filename", ""),
                additions=int(f.get("additions", 0)),
                deletions=int(f.get("deletions", 0)),
                patch=f.get("patch") or "",
                status=f.get("status") or "modified",
            )
            for f in raw_files
            if f.get("filename")
        ]
        raw_commits = client.list_pr_commits(owner, repo, number)
        commit_messages = [
            ((c.get("commit") or {}).get("message") or "")
            for c in raw_commits
            if (c.get("commit") or {}).get("message")
        ]
        base_obj = raw_item.get("base") or {}
        head_obj = raw_item.get("head") or {}
        ref_sha = base_obj.get("sha") or base_obj.get("ref") or "HEAD"
        if scan_mode:
            ci_dict = client.get_pr_ci_summary(
                owner,
                repo,
                head_obj.get("sha") or "",
                commits=raw_commits,
                now=now,
            )
            ci_status = CIStatus(
                first_run_failed=bool(ci_dict.get("first_run_failed", False)),
                failing_checks=int(ci_dict.get("failing_checks", 0)),
                followup_commits=int(ci_dict.get("followup_commits", 0)),
                hours_since_last_commit=float(ci_dict.get("hours_since_last_commit", 0.0)),
            )

    repo_tree: list[str] = []
    repo_files: dict[str, str] = {}
    symbol_lookup = None
    if local_repo_path is not None and local_repo_path.is_dir():
        repo_tree, repo_files = load_local_repo_snapshot(local_repo_path)
    else:
        repo_tree = (
            repo_tree_cache
            if repo_tree_cache is not None
            else client.get_repo_tree(owner, repo, ref=ref_sha)
        )
        if not scan_mode:
            symbol_lookup = lambda sym: client.search_code_symbol(owner, repo, sym)

    if open_items_cache is not None:
        open_items = open_items_cache
    else:
        raw_open = client.list_open_items(owner, repo, max_items=100)
        open_items = [
            OpenItem(
                number=int(it["number"]),
                kind="pr" if it.get("kind") == "pr" else "issue",
                title=it.get("title") or "",
                body=it.get("body") or "",
                html_url=it.get("html_url") or "",
                created_at=it.get("created_at") or "",
                author_login=it.get("author_login") or (it.get("user") or {}).get("login") or "",
            )
            for it in raw_open
        ]

    title = raw_item.get("title") or ""
    body = raw_item.get("body") or ""
    repo_slug = f"{owner}/{repo}"
    closing_refs = [
        n
        for n in extract_closing_issue_references(
            f"{title}\n{body}", repository=repo_slug
        )
        if n != number
    ]
    referenced_issues: dict[int, dict[str, Any]] = {}
    for ref_num in closing_refs[:5]:
        referenced_issues[ref_num] = client.get_issue_status(owner, repo, ref_num)

    labels = [
        lbl.get("name", "")
        for lbl in (raw_item.get("labels") or [])
        if isinstance(lbl, dict) and lbl.get("name")
    ]

    return PRData(
        number=int(raw_item.get("number", number)),
        title=title,
        body=body,
        author=author,
        kind=resolved_kind,
        repository=repo_slug,
        html_url=raw_item.get("html_url") or "",
        created_at=raw_item.get("created_at") or "",
        state=raw_item.get("state") or "open",
        labels=labels,
        files=files,
        commits=commit_messages,
        repo_tree=repo_tree,
        repo_files=repo_files,
        open_items=open_items,
        referenced_issues=referenced_issues,
        ci=ci_status,
        symbol_lookup=symbol_lookup,
    )


def apply_triage_verdict(
    client: GitHubClient,
    owner: str,
    repo: str,
    pr: PRData,
    cfg: SlopfilterConfig,
    *,
    dry_run: bool = False,
    scan_mode: bool = False,
) -> TriageOutcome:
    """Evaluate signals, score verdict, and optionally apply labels/comment/auto-close."""
    signals = evaluate_signals(pr, cfg, scan_mode=scan_mode)
    verdict = score_signals(pr, signals, cfg)

    should_close = bool(
        cfg.auto_close
        and verdict.bucket == "likely-slop"
        and verdict.score >= cfg.auto_close_threshold
        and pr.state == "open"
    )

    comment_body = render_comment(pr, verdict, cfg, auto_closing=should_close)
    if dry_run:
        return TriageOutcome(
            pr=pr,
            verdict=verdict,
            comment_body=comment_body,
            applied=False,
            comment_action=None,
            closed=False,
        )

    managed = set(cfg.labels.all_managed())
    existing_labels = set(pr.labels)
    for stale_label in existing_labels & managed:
        if stale_label != verdict.label:
            client.remove_label(owner, repo, pr.number, stale_label)

    if verdict.label not in existing_labels:
        client.add_labels(owner, repo, pr.number, [verdict.label])

    upsert_res = client.upsert_comment(
        owner, repo, pr.number, comment_body, marker=COMMENT_MARKER
    )
    comment_action = upsert_res.get("action") if isinstance(upsert_res, dict) else None

    if should_close:
        client.close_item(owner, repo, pr.number, is_pr=(pr.kind == "pr"))

    return TriageOutcome(
        pr=pr,
        verdict=verdict,
        comment_body=comment_body,
        applied=True,
        comment_action=comment_action,
        closed=should_close,
    )


def triage_item(
    client: GitHubClient,
    owner: str,
    repo: str,
    number: int,
    cfg: SlopfilterConfig,
    *,
    kind: ItemKind | None = None,
    dry_run: bool = False,
    scan_mode: bool = False,
    local_repo_path: Path | None = None,
    now: datetime | None = None,
) -> TriageOutcome:
    """End-to-end triage for a single PR or issue against GitHub REST API."""
    pr = build_pr_data_from_github(
        client,
        owner,
        repo,
        number,
        kind=kind,
        scan_mode=scan_mode,
        local_repo_path=local_repo_path,
        now=now,
    )
    return apply_triage_verdict(
        client, owner, repo, pr, cfg, dry_run=dry_run, scan_mode=scan_mode
    )


def scan_repository_with_status(
    client: GitHubClient,
    owner: str,
    repo: str,
    cfg: SlopfilterConfig,
    *,
    limit: int = 25,
    local_repo_path: Path | None = None,
    now: datetime | None = None,
) -> ScanResult:
    """Dry-run triage across open PRs in a repository (never mutates; stops cleanly on rate limit)."""
    open_prs_raw = client.list_open_prs(owner, repo, max_items=limit)
    raw_open = client.list_open_items(owner, repo, max_items=max(100, limit * 2))

    corpus_map: dict[int, OpenItem] = {}
    for it in raw_open:
        num = int(it["number"])
        corpus_map[num] = OpenItem(
            number=num,
            kind="pr" if it.get("kind") == "pr" else "issue",
            title=it.get("title") or "",
            body=it.get("body") or "",
            html_url=it.get("html_url") or "",
            created_at=it.get("created_at") or "",
            author_login=it.get("author_login") or (it.get("user") or {}).get("login") or "",
        )
    for pr_entry in open_prs_raw:
        num = int(pr_entry["number"])
        corpus_map.setdefault(
            num,
            OpenItem(
                number=num,
                kind="pr",
                title=pr_entry.get("title") or "",
                body=pr_entry.get("body") or "",
                html_url=pr_entry.get("html_url") or "",
                created_at=pr_entry.get("created_at") or "",
                author_login=pr_entry.get("author_login")
                or ((pr_entry.get("raw") or {}).get("user") or {}).get("login")
                or "",
            ),
        )
    open_items = list(corpus_map.values())

    repo_tree_cache: list[str] | None = None
    if local_repo_path is None:
        repo_tree_cache = client.get_repo_tree(owner, repo, ref="HEAD")

    outcomes: list[TriageOutcome] = []
    for pr_entry in open_prs_raw[:limit]:
        pr_num = int(pr_entry["number"])
        try:
            pr = build_pr_data_from_github(
                client,
                owner,
                repo,
                pr_num,
                kind="pr",
                raw_item=pr_entry.get("raw"),
                scan_mode=True,
                open_items_cache=open_items,
                repo_tree_cache=repo_tree_cache,
                local_repo_path=local_repo_path,
                now=now,
            )
            outcome = apply_triage_verdict(
                client, owner, repo, pr, cfg, dry_run=True, scan_mode=True
            )
            outcomes.append(outcome)
        except GitHubRateLimitError as exc:
            return ScanResult(
                outcomes=outcomes,
                stopped_early=True,
                stopped_at_pr=pr_num,
                stop_reason=str(exc),
            )
    return ScanResult(outcomes=outcomes)


def scan_repository(
    client: GitHubClient,
    owner: str,
    repo: str,
    cfg: SlopfilterConfig,
    *,
    limit: int = 25,
    local_repo_path: Path | None = None,
    now: datetime | None = None,
) -> list[TriageOutcome]:
    """Dry-run triage across open PRs in a repository (never mutates)."""
    return scan_repository_with_status(
        client,
        owner,
        repo,
        cfg,
        limit=limit,
        local_repo_path=local_repo_path,
        now=now,
    ).outcomes


def resolve_fixtures_path(explicit_path: str | Path | None = None) -> Path:
    if explicit_path is not None:
        return Path(explicit_path)
    cwd_candidate = Path.cwd() / "fixtures" / "cases.json"
    if cwd_candidate.is_file():
        return cwd_candidate
    pkg_candidate = Path(__file__).resolve().parent.parent / "fixtures" / "cases.json"
    if pkg_candidate.is_file():
        return pkg_candidate
    bundled_candidate = Path(__file__).resolve().parent / "fixtures" / "cases.json"
    if bundled_candidate.is_file():
        return bundled_candidate
    raise FileNotFoundError("Could not locate fixtures/cases.json")


def load_fixture_cases(
    fixtures_path: str | Path | None = None,
    *,
    base_config: SlopfilterConfig | None = None,
) -> list[FixtureCase]:
    """Load offline labeled fixture cases with zero network activity."""
    path = resolve_fixtures_path(fixtures_path)
    raw = json.loads(path.read_text(encoding="utf-8"))

    default_tree: list[str] = list(raw.get("repo_tree") or [])
    default_files: dict[str, str] = dict(raw.get("repo_files") or {})
    default_issues_raw: dict[str, Any] = dict(raw.get("issues_index") or {})
    default_repo = str(raw.get("repository") or "")
    base_open_items = [
        OpenItem(
            number=int(it["number"]),
            kind="pr" if it.get("kind", "pr") == "pr" else "issue",
            title=it.get("title") or "",
            body=it.get("body") or "",
            html_url=it.get("html_url") or "",
            created_at=it.get("created_at") or "",
            author_login=it.get("author_login") or (it.get("user") or {}).get("login") or "",
        )
        for it in (raw.get("open_items") or [])
    ]

    all_case_items: dict[int, OpenItem] = {it.number: it for it in base_open_items}
    for entry in raw.get("cases") or []:
        pr_raw = entry["pr"]
        num = int(pr_raw["number"])
        all_case_items.setdefault(
            num,
            OpenItem(
                number=num,
                kind="pr" if pr_raw.get("kind", "pr") == "pr" else "issue",
                title=pr_raw.get("title") or "",
                body=pr_raw.get("body") or "",
                html_url=pr_raw.get("html_url") or "",
                created_at=pr_raw.get("created_at") or "",
                author_login=(pr_raw.get("author") or {}).get("login") or "",
            ),
        )
    shared_open_items = list(all_case_items.values())

    root_cfg = base_config or SlopfilterConfig()
    cases: list[FixtureCase] = []
    for entry in raw.get("cases") or []:
        pr_raw = entry["pr"]
        author_raw = pr_raw.get("author") or {}
        login = author_raw.get("login", "contributor")
        raw_total = author_raw.get("total_merged_prs", 0)
        author = AuthorInfo(
            login=login,
            account_age_days=author_raw.get("account_age_days"),
            repo_merged_prs=int(author_raw.get("repo_merged_prs", 0)),
            total_merged_prs=int(raw_total) if raw_total is not None else None,
            author_association=author_raw.get("author_association", "NONE"),
            is_bot=bool(author_raw.get("is_bot", False) or login.lower().endswith("[bot]")),
        )
        files = [
            FileChange(
                filename=f.get("filename", ""),
                additions=int(f.get("additions", 0)),
                deletions=int(f.get("deletions", 0)),
                patch=f.get("patch") or "",
                status=f.get("status") or "modified",
            )
            for f in (pr_raw.get("files") or [])
        ]
        commits = [
            c.get("message", "") if isinstance(c, dict) else str(c)
            for c in (pr_raw.get("commits") or [])
        ]
        ci_raw = pr_raw.get("ci")
        ci_obj = None
        if isinstance(ci_raw, dict):
            ci_obj = CIStatus(
                first_run_failed=bool(ci_raw.get("first_run_failed", False)),
                failing_checks=int(ci_raw.get("failing_checks", 0)),
                followup_commits=int(ci_raw.get("followup_commits", 0)),
                hours_since_last_commit=float(ci_raw.get("hours_since_last_commit", 0.0)),
            )

        merged_issues_raw = {**default_issues_raw, **(entry.get("issues_index") or {})}
        referenced_issues = {int(k): v for k, v in merged_issues_raw.items()}

        if "open_items" in entry:
            case_open_items = [
                OpenItem(
                    number=int(it["number"]),
                    kind="pr" if it.get("kind", "pr") == "pr" else "issue",
                    title=it.get("title") or "",
                    body=it.get("body") or "",
                    html_url=it.get("html_url") or "",
                    created_at=it.get("created_at") or "",
                    author_login=it.get("author_login") or (it.get("user") or {}).get("login") or "",
                )
                for it in entry["open_items"]
            ]
        else:
            case_open_items = shared_open_items

        repo_symbols_raw = entry.get("repo_symbols")
        repo_symbols = set(repo_symbols_raw) if repo_symbols_raw is not None else None

        pr = PRData(
            number=int(pr_raw["number"]),
            title=pr_raw.get("title") or "",
            body=pr_raw.get("body") or "",
            author=author,
            kind="pr" if pr_raw.get("kind", "pr") == "pr" else "issue",
            repository=str(pr_raw.get("repository", default_repo)),
            html_url=pr_raw.get("html_url") or "",
            created_at=pr_raw.get("created_at") or "",
            state=pr_raw.get("state") or "open",
            labels=list(pr_raw.get("labels") or []),
            files=files,
            commits=commits,
            repo_tree=list(entry.get("repo_tree", default_tree)),
            repo_files=dict(entry.get("repo_files", default_files)),
            repo_symbols=repo_symbols,
            open_items=case_open_items,
            referenced_issues=referenced_issues,
            ci=ci_obj,
        )
        cfg = root_cfg.with_overrides(entry.get("config_overrides"))
        cases.append(
            FixtureCase(
                case_id=entry["id"],
                description=entry.get("description", ""),
                expected_label=entry["expected_label"],
                tags=list(entry.get("tags") or []),
                scan_mode=bool(entry.get("scan_mode", False)),
                config=cfg,
                pr=pr,
            )
        )
    return cases


def evaluate_fixture_case(case: FixtureCase) -> Verdict:
    signals = evaluate_signals(case.pr, case.config, scan_mode=case.scan_mode)
    return score_signals(case.pr, signals, case.config)
