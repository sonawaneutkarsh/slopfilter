"""Acceptance and unit tests for Slopfilter."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

import pytest

from slopfilter.action_entrypoint import run_action
from slopfilter.cli import main as cli_main
from slopfilter.config import SlopfilterConfig, load_config
from slopfilter.github import COMMENT_MARKER, GitHubClient, GitHubRateLimitError
from slopfilter.models import AuthorInfo, FileChange, OpenItem, PRData
from slopfilter.scorer import score_signals
from slopfilter.signals import evaluate_signals
from slopfilter.triage import (
    evaluate_fixture_case,
    load_fixture_cases,
    scan_repository,
    scan_repository_with_status,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


class FakeResponse:
    """Minimal HTTP response object for testing GitHubClient._request."""

    def __init__(
        self,
        status_code: int,
        payload: Any = None,
        headers: dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {"x-ratelimit-remaining": "4999", "x-ratelimit-reset": "9999999999"}
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.content = self.text.encode("utf-8") if self.text else b""
        self.reason = "OK" if status_code < 400 else "Error"

    def json(self) -> Any:
        return self._payload


class StatefulFakeGitHubSession:
    """In-memory GitHub REST API simulator for Action & GitHubClient tests."""

    def __init__(
        self,
        *,
        pr_payload: dict[str, Any],
        pr_files: list[dict[str, Any]],
        commits: list[dict[str, Any]],
        user_payload: dict[str, Any],
        repo_merged_prs: int = 0,
        total_merged_prs: int = 0,
        repo_tree: list[dict[str, str]] | None = None,
        open_items: list[dict[str, Any]] | None = None,
        issues_status: dict[int, tuple[int, dict[str, Any]]] | None = None,
    ) -> None:
        self.pr_payload = dict(pr_payload)
        self.pr_files = list(pr_files)
        self.commits = list(commits)
        self.user_payload = dict(user_payload)
        self.repo_merged_prs = repo_merged_prs
        self.total_merged_prs = total_merged_prs
        self.repo_tree = repo_tree or []
        self.open_items = open_items or []
        self.issues_status = issues_status or {}
        self.comments: list[dict[str, Any]] = []
        self.calls: list[tuple[str, str, Any]] = []
        self._next_comment_id = 100

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        timeout: float = 15.0,
    ) -> FakeResponse:
        path = urlparse(url).path
        self.calls.append((method.upper(), path, json))

        if method.upper() == "GET":
            if path.endswith("/pulls"):
                page = int((params or {}).get("page", 1))
                return FakeResponse(200, [self.pr_payload] if page == 1 else [])
            if path.endswith("/pulls/500"):
                return FakeResponse(200, self.pr_payload)
            if path.endswith("/pulls/500/files"):
                return FakeResponse(200, self.pr_files)
            if path.endswith("/pulls/500/commits"):
                return FakeResponse(200, self.commits)
            if path.startswith("/users/"):
                return FakeResponse(200, self.user_payload)
            if path == "/search/issues":
                q = (params or {}).get("q", "")
                count = self.repo_merged_prs if "repo:" in q else self.total_merged_prs
                return FakeResponse(200, {"total_count": count, "items": []})
            if "/git/trees/" in path:
                return FakeResponse(200, {"tree": self.repo_tree})
            if path.endswith("/issues") and "comments" not in path:
                page = int((params or {}).get("page", 1))
                return FakeResponse(200, self.open_items if page == 1 else [])
            if path.endswith("/issues/500/comments"):
                page = int((params or {}).get("page", 1))
                return FakeResponse(200, list(self.comments) if page == 1 else [])
            if "/issues/" in path and path.split("/")[-1].isdigit():
                num = int(path.split("/")[-1])
                if num in self.issues_status:
                    code, data = self.issues_status[num]
                    return FakeResponse(code, data)
                return FakeResponse(404, {"message": "Not Found"})

        if method.upper() == "POST":
            if path.endswith("/issues/500/labels"):
                new_labels = (json or {}).get("labels", [])
                existing = {l["name"] for l in self.pr_payload.get("labels", [])}
                for name in new_labels:
                    if name not in existing:
                        self.pr_payload.setdefault("labels", []).append({"name": name})
                return FakeResponse(200, self.pr_payload["labels"])
            if path.endswith("/issues/500/comments"):
                cid = self._next_comment_id
                self._next_comment_id += 1
                comment = {"id": cid, "body": (json or {}).get("body", "")}
                self.comments.append(comment)
                return FakeResponse(201, comment)

        if method.upper() == "PATCH":
            if path.startswith("/repos/") and "/issues/comments/" in path:
                cid = int(path.split("/")[-1])
                for c in self.comments:
                    if c["id"] == cid:
                        c["body"] = (json or {}).get("body", "")
                        return FakeResponse(200, c)
                return FakeResponse(404, {"message": "Not Found"})
            if path.endswith("/pulls/500") or path.endswith("/issues/500"):
                if "state" in (json or {}):
                    self.pr_payload["state"] = json["state"]
                return FakeResponse(200, self.pr_payload)

        if method.upper() == "DELETE" and "/labels/" in path:
            target_label = path.split("/labels/")[-1]
            self.pr_payload["labels"] = [
                l for l in self.pr_payload.get("labels", []) if l["name"] != target_label
            ]
            return FakeResponse(204, None)

        return FakeResponse(404, {"message": f"Unhandled mock path: {method} {path}"})


def _make_slop_session() -> StatefulFakeGitHubSession:
    return StatefulFakeGitHubSession(
        pr_payload={
            "number": 500,
            "title": "Code quality improvements",
            "body": (
                "This pull request aims to provide a comprehensive solution that "
                "improves code quality and maintainability and adheres to best practices. "
                "Updated `src/fake/ghost_module.py` and `GhostManager`."
            ),
            "state": "open",
            "html_url": "https://github.com/acme/web-auth/pull/500",
            "created_at": "2026-12-10T10:00:00Z",
            "user": {"login": "slop-bot-500"},
            "author_association": "FIRST_TIMER",
            "labels": [],
            "base": {"sha": "main"},
            "head": {"sha": "head500"},
        },
        pr_files=[
            {"filename": "src/auth/tokens.py", "additions": 900, "deletions": 250, "patch": ""},
        ],
        commits=[{"commit": {"message": "improve code quality"}}],
        user_payload={"login": "slop-bot-500", "created_at": "2026-12-08T00:00:00Z"},
        repo_merged_prs=0,
        total_merged_prs=0,
        repo_tree=[{"type": "blob", "path": "src/auth/tokens.py"}],
        open_items=[],
    )


def test_1_benchmark_precision_recall_and_confusion_matrix() -> None:
    """Acceptance Test 1: >=90% precision and >=80% recall on likely-slop, reporting every miss."""
    cases = load_fixture_cases()
    assert len(cases) >= 24

    labels = ("looks-real", "needs-info", "likely-slop")
    confusion: dict[str, Counter[str]] = {actual: Counter() for actual in labels}
    misses: list[tuple[str, str, str, int, list[str]]] = []

    for case in cases:
        verdict = evaluate_fixture_case(case)
        confusion[case.expected_label][verdict.bucket] += 1
        if verdict.bucket != case.expected_label:
            misses.append(
                (
                    case.case_id,
                    case.expected_label,
                    verdict.bucket,
                    verdict.score,
                    [s.name for s in verdict.fired_signals],
                )
            )

    tp = confusion["likely-slop"]["likely-slop"]
    fp = confusion["looks-real"]["likely-slop"] + confusion["needs-info"]["likely-slop"]
    fn = confusion["likely-slop"]["looks-real"] + confusion["likely-slop"]["needs-info"]

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    print("\n--- Slopfilter Fixture Benchmark ---")
    print(f"Total cases: {len(cases)}")
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(f"{'actual \\ pred':<14} {'looks-real':>11} {'needs-info':>11} {'likely-slop':>12}")
    for actual in labels:
        row = confusion[actual]
        print(
            f"{actual:<14} {row['looks-real']:>11} {row['needs-info']:>11} {row['likely-slop']:>12}"
        )
    print(f"likely-slop precision: {precision:.3f} ({tp}/{tp + fp})")
    print(f"likely-slop recall:    {recall:.3f} ({tp}/{tp + fn})")
    print(f"Misses ({len(misses)}):")
    for cid, exp, pred, score, sigs in misses:
        print(f"  - {cid}: expected={exp}, predicted={pred}, score={score}, signals={sigs}")

    assert precision >= 0.90, f"likely-slop precision {precision:.2%} < 90%"
    assert recall >= 0.80, f"likely-slop recall {recall:.2%} < 80%"


def test_2_trust_floor_returning_contributor_never_likely_slop() -> None:
    """Acceptance Test 2: returning contributor with merged PR never gets likely-slop."""
    cases = {c.case_id: c for c in load_fixture_cases()}
    refactor_case = cases["trust-floor-returning-huge-refactor"]
    verdict = evaluate_fixture_case(refactor_case)

    assert verdict.raw_score >= 60
    assert verdict.trust_floor_applied is True
    assert verdict.label != "likely-slop"
    assert verdict.bucket == "needs-info"

    cfg = SlopfilterConfig()
    extreme_pr = PRData(
        number=900,
        title="Mass refactor",
        body="This pull request aims to provide a comprehensive solution that improves code quality and maintainability.",
        author=AuthorInfo(
            login="veteran",
            account_age_days=1000,
            repo_merged_prs=1,
            total_merged_prs=5,
            author_association="CONTRIBUTOR",
        ),
        files=[FileChange(filename=f"src/m{i}.py", additions=80, deletions=20) for i in range(25)],
        repo_tree=["src/m0.py"],
        commits=["refactor src/nonexistent.py"],
    )
    signals = evaluate_signals(extreme_pr, cfg)
    extreme_verdict = score_signals(extreme_pr, signals, cfg)
    assert extreme_verdict.score >= 60
    assert extreme_verdict.trust_floor_applied is True
    assert extreme_verdict.bucket == "needs-info"


def test_3_explainability_all_non_looks_real_have_multiple_numeric_reasons() -> None:
    """Acceptance Test 3: every non-looks-real verdict has >=2 fired signals with concrete numeric evidence."""
    cases = load_fixture_cases()
    non_real_count = 0
    for case in cases:
        verdict = evaluate_fixture_case(case)
        if verdict.bucket == "looks-real":
            continue
        non_real_count += 1
        assert len(verdict.fired_signals) >= 2, (
            f"Case {case.case_id} ({verdict.bucket}) fired < 2 signals: "
            f"{[s.name for s in verdict.fired_signals]}"
        )
        for sig in verdict.fired_signals:
            assert sig.evidence.strip(), f"Empty evidence on {sig.name} in {case.case_id}"
            assert re.search(r"\d+", sig.evidence), (
                f"Expected numeric evidence in {sig.name} ({case.case_id}): {sig.evidence}"
            )
    assert non_real_count >= 10


def test_4_zero_key_dry_run_and_no_llm_references(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Acceptance Test 4: zero network, no GITHUB_TOKEN, and zero LLM endpoint/key names in codebase."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    def forbid_http(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Zero HTTP calls permitted during --fixtures dry run")

    def forbid_subprocess(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Subprocess (gh auth token) must not run in --fixtures mode")

    monkeypatch.setattr("requests.Session.request", forbid_http)
    monkeypatch.setattr("subprocess.run", forbid_subprocess)

    rc_check = cli_main(["check", "--fixtures"])
    assert rc_check == 0
    out_check = capsys.readouterr().out
    assert "Summary" in out_check

    rc_scan = cli_main(["scan", "--fixtures"])
    assert rc_scan == 0
    out_scan = capsys.readouterr().out
    assert "Summary" in out_scan

    forbidden_tokens = [
        "".join(["GEM", "INI"]),
        "".join(["OPEN", "AI"]),
        "".join(["ANTHRO", "PIC"]),
        "".join(["api.open", "ai.com"]),
        "".join(["api.anthro", "pic.com"]),
        "".join(["generativelanguage.", "googleapis.com"]),
    ]
    scan_paths = [
        *(ROOT_DIR / "slopfilter").rglob("*.py"),
        ROOT_DIR / "action.yml",
        ROOT_DIR / "pyproject.toml",
        ROOT_DIR / "README.md",
        ROOT_DIR / "fixtures" / "cases.json",
        ROOT_DIR / "demo" / "script.md",
    ]
    for path in scan_paths:
        content = path.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in content, f"Forbidden LLM reference {token!r} found in {path}"


def test_5_no_auto_close_by_default_and_polite_opt_in_close() -> None:
    """Acceptance Test 5: default config never closes; explicit opt-in closes once with polite template."""
    default_cfg = load_config(ROOT_DIR / ".slopfilter.yml")
    assert default_cfg.auto_close is False

    session_default = _make_slop_session()
    client_default = GitHubClient(token="fake-token", session=session_default)  # type: ignore[arg-type]
    outcome_default = run_action(
        client=client_default,
        event_payload={
            "repository": {"full_name": "acme/web-auth"},
            "pull_request": {"number": 500},
        },
        config=default_cfg,
        dry_run=False,
    )
    assert outcome_default.verdict.bucket == "likely-slop"
    assert outcome_default.closed is False
    assert session_default.pr_payload["state"] == "open"
    assert any(c[0] == "POST" and c[1].endswith("/labels") for c in session_default.calls)
    assert any(c[0] == "POST" and c[1].endswith("/comments") for c in session_default.calls)
    assert not any(
        c[0] == "PATCH" and (c[1].endswith("/pulls/500") or c[1].endswith("/issues/500"))
        for c in session_default.calls
    )

    close_cfg = default_cfg.with_overrides({"auto_close": True, "auto_close_threshold": 80})
    session_close = _make_slop_session()
    client_close = GitHubClient(token="fake-token", session=session_close)  # type: ignore[arg-type]
    outcome_close = run_action(
        client=client_close,
        event_payload={
            "repository": {"full_name": "acme/web-auth"},
            "pull_request": {"number": 500},
        },
        config=close_cfg,
        dry_run=False,
    )
    assert outcome_close.verdict.score >= 80
    assert outcome_close.closed is True
    assert session_close.pr_payload["state"] == "closed"
    close_calls = [
        c for c in session_close.calls if c[0] == "PATCH" and c[1].endswith("/pulls/500")
    ]
    assert len(close_calls) == 1
    assert "re-open" in session_close.comments[0]["body"].lower()


def test_6_comment_idempotency_and_duplicate_detection() -> None:
    """Acceptance Test 6: re-running updates one comment in place; duplicate pair flags >=0.8."""
    cfg = SlopfilterConfig()
    session = _make_slop_session()
    client = GitHubClient(token="fake-token", session=session)  # type: ignore[arg-type]
    payload = {
        "repository": {"full_name": "acme/web-auth"},
        "pull_request": {"number": 500},
    }

    first = run_action(client=client, event_payload=payload, config=cfg, dry_run=False)
    second = run_action(client=client, event_payload=payload, config=cfg, dry_run=False)

    assert first.comment_action == "created"
    assert second.comment_action == "updated"

    post_comments = [c for c in session.calls if c[0] == "POST" and c[1].endswith("/comments")]
    patch_comments = [
        c for c in session.calls if c[0] == "PATCH" and "/issues/comments/" in c[1]
    ]
    assert len(post_comments) == 1
    assert len(patch_comments) == 1
    assert len(session.comments) == 1
    assert COMMENT_MARKER in session.comments[0]["body"]

    cases = {c.case_id: c for c in load_fixture_cases()}
    earlier = evaluate_fixture_case(cases["real-established-bugfix"])
    later_dup = evaluate_fixture_case(cases["slop-near-duplicate-of-pr10"])
    different_same_files = evaluate_fixture_case(cases["real-different-pr-same-files"])
    stacked_same_author = evaluate_fixture_case(cases["real-same-author-stacked-pr"])
    collaborator_release = evaluate_fixture_case(cases["real-collaborator-release-pr"])

    assert not any(s.name == "duplicate_pr" and s.fired for s in earlier.all_signals)
    dup_sig = next(s for s in later_dup.fired_signals if s.name == "duplicate_pr")
    assert "#10" in dup_sig.evidence
    assert "https://github.com/acme/web-auth/pull/10" in dup_sig.evidence
    sim_match = re.search(r"similarity is (\d+\.\d+)", dup_sig.evidence)
    assert sim_match is not None and float(sim_match.group(1)) >= 0.80

    assert not any(s.name == "duplicate_pr" and s.fired for s in different_same_files.all_signals)
    assert different_same_files.bucket == "looks-real"

    assert not any(s.name == "duplicate_pr" and s.fired for s in stacked_same_author.all_signals)
    assert stacked_same_author.bucket == "looks-real"

    assert not any(s.name == "duplicate_pr" and s.fired for s in collaborator_release.all_signals)
    assert collaborator_release.bucket == "looks-real"


def test_prompt_leakage_and_bot_exemption() -> None:
    """Verify prompt_leakage catches leaked instructions, spares prompt-template PRs, and bot exemption works."""
    cases = {c.case_id: c for c in load_fixture_cases()}

    leaked = evaluate_fixture_case(cases["needs-info-prompt-leakage-rich4131"])
    assert leaked.bucket == "needs-info"
    assert leaked.score >= 30
    assert any(s.name == "prompt_leakage" for s in leaked.fired_signals)

    legit_prompt = evaluate_fixture_case(cases["real-legitimate-prompt-template-pr"])
    assert legit_prompt.bucket == "looks-real"
    assert not any(s.name == "prompt_leakage" and s.fired for s in legit_prompt.all_signals)

    # Prompt leakage + another independent family (e.g., new_account + code_without_tests) reaches likely-slop.
    cfg = SlopfilterConfig()
    slop_leak = PRData(
        number=950,
        title="chore: improve auth helper",
        body="Keep the change narrow so it is straightforward to review. Make sure to follow the repository conventions.",
        author=AuthorInfo(
            login="leak-bot",
            account_age_days=5,
            repo_merged_prs=0,
            total_merged_prs=0,
            author_association="FIRST_TIMER",
        ),
        files=[FileChange(filename="src/auth/tokens.py", additions=20, deletions=5)],
    )
    verdict_slop_leak = score_signals(slop_leak, evaluate_signals(slop_leak, cfg), cfg)
    assert verdict_slop_leak.bucket == "likely-slop"

    # Bot exemption default ON vs explicitly OFF.
    bot_case = cases["real-bot-automated-sync"]
    bot_exempt_verdict = evaluate_fixture_case(bot_case)
    assert bot_exempt_verdict.bucket == "looks-real"
    assert bot_exempt_verdict.bot_exempted is True
    assert bot_exempt_verdict.score == 0
    assert any("Bot exemption" in r for r in bot_exempt_verdict.reasons)

    cfg_no_exempt = SlopfilterConfig.from_dict({"exempt_bots": False})
    bot_unexempt_verdict = score_signals(
        bot_case.pr, evaluate_signals(bot_case.pr, cfg_no_exempt), cfg_no_exempt
    )
    assert bot_unexempt_verdict.bot_exempted is False
    assert bot_unexempt_verdict.bucket == "needs-info"


def test_rate_limit_backoff_and_exhaustion_reporting() -> None:
    """Unit test: GitHubClient backs off on short rate limit and raises clear error when exhausted."""
    slept: list[float] = []

    class RateLimitedSession:
        def __init__(self, responses: list[FakeResponse]) -> None:
            self._responses = responses
            self.idx = 0

        def request(self, *args: Any, **kwargs: Any) -> FakeResponse:
            resp = self._responses[min(self.idx, len(self._responses) - 1)]
            self.idx += 1
            return resp

    ok_session = RateLimitedSession(
        [
            FakeResponse(
                429,
                {"message": "API rate limit exceeded"},
                headers={"x-ratelimit-remaining": "0", "retry-after": "2"},
            ),
            FakeResponse(200, {"number": 1, "title": "Recovered"}),
        ]
    )
    client = GitHubClient(
        token="tok",
        session=ok_session,  # type: ignore[arg-type]
        sleep_fn=slept.append,
        max_backoff_seconds=5.0,
    )
    pr = client.get_pr("acme", "demo", 1)
    assert pr["title"] == "Recovered"
    assert slept == [2.0]

    exhausted_session = RateLimitedSession(
        [
            FakeResponse(
                403,
                {"message": "API rate limit exceeded"},
                headers={"x-ratelimit-remaining": "0", "retry-after": "300"},
            )
        ]
    )
    client2 = GitHubClient(
        token="tok",
        session=exhausted_session,  # type: ignore[arg-type]
        sleep_fn=slept.append,
        max_backoff_seconds=5.0,
    )
    with pytest.raises(GitHubRateLimitError) as exc_info:
        client2.get_pr("acme", "demo", 1)
    assert "x-ratelimit-remaining=0" in str(exc_info.value)


def test_action_dry_run_and_scan_mode() -> None:
    """Unit test: dry-run Action makes zero mutating calls; scan_repository runs read-only."""
    session = _make_slop_session()
    session.open_items = [
        {
            "number": 500,
            "kind": "pr",
            "title": "Code quality improvements",
            "body": session.pr_payload["body"],
            "html_url": session.pr_payload["html_url"],
            "created_at": session.pr_payload["created_at"],
            "pull_request": {},
        }
    ]
    client = GitHubClient(token="tok", session=session)  # type: ignore[arg-type]

    dry_outcome = run_action(
        client=client,
        event_payload={
            "repository": {"full_name": "acme/web-auth"},
            "pull_request": {"number": 500},
        },
        config=SlopfilterConfig(),
        dry_run=True,
    )
    assert dry_outcome.applied is False
    assert not any(c[0] in {"POST", "PATCH", "DELETE"} for c in session.calls)

    scan_outcomes = scan_repository(client, "acme", "web-auth", SlopfilterConfig(), limit=5)
    assert len(scan_outcomes) == 1
    assert scan_outcomes[0].applied is False
    assert not any(c[0] in {"POST", "PATCH", "DELETE"} for c in session.calls)


def test_live_verification_regressions() -> None:
    """Unit tests for bugs discovered during live GitHub verification scans."""
    cfg = SlopfilterConfig()

    cross_repo_pr = PRData(
        number=42381,
        title="docs(core): clarify ModelProfile",
        body="Fixes langchain-ai/docs#4634\n\nClarifies multimodal examples in ModelProfile.",
        repository="langchain-ai/langchain",
        author=AuthorInfo(
            login="npentrel",
            account_age_days=4000,
            repo_merged_prs=1,
            total_merged_prs=None,
            author_association="CONTRIBUTOR",
        ),
        referenced_issues={4634: {"exists": True, "state": "closed"}},
    )
    sigs = {s.name: s for s in evaluate_signals(cross_repo_pr, cfg)}
    assert sigs["no_linked_issue"].fired is False
    assert sigs["invalid_issue_reference"].fired is False
    assert sigs["zero_prior_merged_prs"].fired is False

    monorepo_pr = PRData(
        number=42388,
        title="feat(openai): stream tool call deltas",
        body=(
            "Updated `_finish_custom_tool_call` in `chat_models/base.py`.\n\n"
            "See https://github.com/codecov/codecov-action/blob/main/CHANGELOG.md\n"
            "<details><summary>Release notes</summary>Updated `docs/advanced-usage.md`</details>"
        ),
        repository="langchain-ai/langchain",
        author=AuthorInfo(login="byhow", account_age_days=1000, repo_merged_prs=5, total_merged_prs=20, author_association="MEMBER"),
        repo_tree=["libs/partners/openai/langchain_openai/chat_models/base.py"],
    )
    mono_sigs = {s.name: s for s in evaluate_signals(monorepo_pr, cfg)}
    assert mono_sigs["hallucinated_file_paths"].fired is False

    class MultiResourceSession:
        def request(self, method: str, url: str, headers=None, params=None, json=None, timeout=15.0) -> FakeResponse:
            path = urlparse(url).path
            if path.endswith("/pulls"):
                return FakeResponse(
                    200,
                    [
                        {
                            "number": 1,
                            "title": "Good PR",
                            "body": "Fixes #10",
                            "html_url": "https://github.com/o/r/pull/1",
                            "created_at": "2026-12-01T00:00:00Z",
                            "user": {"login": "member1"},
                            "author_association": "MEMBER",
                            "labels": [],
                            "base": {"sha": "main"},
                            "head": {"sha": "h1"},
                        },
                        {
                            "number": 2,
                            "title": "Blocked PR",
                            "body": "New contributor",
                            "html_url": "https://github.com/o/r/pull/2",
                            "created_at": "2026-12-02T00:00:00Z",
                            "user": {"login": "newuser2"},
                            "author_association": "FIRST_TIME_CONTRIBUTOR",
                            "labels": [],
                            "base": {"sha": "main"},
                            "head": {"sha": "h2"},
                        },
                    ],
                )
            if path == "/search/issues":
                return FakeResponse(
                    429,
                    {"message": "Search rate limit exceeded"},
                    headers={"x-ratelimit-resource": "search", "x-ratelimit-remaining": "0", "retry-after": "60"},
                )
            if path.endswith("/issues"):
                return FakeResponse(200, [])
            if "/git/trees/" in path:
                return FakeResponse(200, {"truncated": True, "tree": [{"type": "blob", "path": "a.py"}]})
            if path.endswith("/pulls/1/files"):
                return FakeResponse(200, [{"filename": "README.md", "additions": 2, "deletions": 1}])
            if path.endswith("/pulls/1/commits"):
                return FakeResponse(200, [{"commit": {"message": "docs", "committer": {"date": "2026-12-01T00:00:00Z"}}}])
            if path.endswith("/check-runs"):
                return FakeResponse(200, {"check_runs": []})
            if path.startswith("/users/"):
                return FakeResponse(
                    200,
                    {"login": path.split("/")[-1], "created_at": "2020-01-01T00:00:00Z", "type": "User"},
                    headers={"x-ratelimit-resource": "core", "x-ratelimit-remaining": "4900", "x-ratelimit-reset": "9999999999"},
                )
            if path.endswith("/issues/10"):
                return FakeResponse(200, {"state": "open"})
            return FakeResponse(200, [])

    client = GitHubClient(token="tok", session=MultiResourceSession(), max_backoff_seconds=5.0)  # type: ignore[arg-type]
    assert client.get_repo_tree("o", "r") == []
    res = scan_repository_with_status(client, "o", "r", cfg, limit=10)
    assert len(res.outcomes) == 1
    assert res.outcomes[0].pr.number == 1
    assert res.stopped_early is True
    assert res.stopped_at_pr == 2
    assert "resource=search" in res.stop_reason
