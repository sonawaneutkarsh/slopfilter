"""Thin GitHub REST API v3 client with per-resource rate-limit tracking."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import subprocess
import time
from typing import Any, Callable
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

COMMENT_MARKER = "<!-- slopfilter -->"


class GitHubAPIError(RuntimeError):
    """Raised on non-retryable GitHub REST API errors."""

    def __init__(self, status_code: int, message: str, url: str = "") -> None:
        self.status_code = status_code
        self.url = url
        super().__init__(f"GitHub API error ({status_code}) for {url}: {message}")


class GitHubRateLimitError(GitHubAPIError):
    """Raised when GitHub rate limits are exhausted and backoff cannot clear them."""

    def __init__(
        self,
        *,
        remaining: int,
        reset_at: int | None,
        message: str,
        url: str = "",
        resource: str = "core",
    ) -> None:
        self.remaining = remaining
        self.reset_at = reset_at
        self.resource = resource
        reset_note = ""
        if reset_at:
            reset_iso = datetime.fromtimestamp(reset_at, tz=timezone.utc).isoformat()
            reset_note = f" (resets at {reset_iso})"
        super().__init__(
            429,
            f"{message}; resource={resource} x-ratelimit-remaining={remaining}{reset_note}",
            url=url,
        )


def resolve_github_token(*, allow_gh_cli: bool = True) -> str | None:
    """Resolve GITHUB_TOKEN from environment, or `gh auth token` in CLI mode.

    In GitHub Action mode, pass `allow_gh_cli=False` so `GITHUB_TOKEN` is the
    sole credential inspected.
    """
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token

    if not allow_gh_cli:
        return None

    try:
        proc = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode == 0:
        cli_token = proc.stdout.strip()
        return cli_token or None
    return None


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class GitHubClient:
    """Thin REST wrapper around GitHub API. Every HTTP call goes through `_request`."""

    def __init__(
        self,
        token: str | None = None,
        *,
        base_url: str = "https://api.github.com",
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_backoff_seconds: float = 15.0,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.token = token
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.sleep_fn = sleep_fn
        self.max_backoff_seconds = max_backoff_seconds
        self.timeout_seconds = timeout_seconds
        self.rate_limit_remaining: int | None = None
        self.rate_limit_reset: int | None = None
        self.resource_limits: dict[str, tuple[int | None, int | None]] = {}
        self._author_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._issue_status_cache: dict[tuple[str, str, int], dict[str, Any]] = {}

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "slopfilter/0.1.0",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _infer_resource(self, path: str, headers: Any) -> str:
        explicit = headers.get("x-ratelimit-resource") or headers.get("X-RateLimit-Resource")
        if explicit:
            return str(explicit).lower()
        if "/search/code" in path:
            return "code_search"
        if "/search/" in path:
            return "search"
        return "core"

    def _update_rate_limit(self, path: str, headers: Any) -> tuple[str, int | None, int | None]:
        resource = self._infer_resource(path, headers)
        raw_rem = headers.get("x-ratelimit-remaining") or headers.get("X-RateLimit-Remaining")
        raw_reset = headers.get("x-ratelimit-reset") or headers.get("X-RateLimit-Reset")
        remaining = int(raw_rem) if raw_rem is not None and str(raw_rem).isdigit() else None
        reset_at = int(raw_reset) if raw_reset is not None and str(raw_reset).isdigit() else None
        self.resource_limits[resource] = (remaining, reset_at)
        if resource == "core":
            if remaining is not None:
                self.rate_limit_remaining = remaining
            if reset_at is not None:
                self.rate_limit_reset = reset_at
        elif self.rate_limit_remaining is None and remaining is not None:
            self.rate_limit_remaining = remaining
            self.rate_limit_reset = reset_at
        return resource, remaining, reset_at

    def get_resource_remaining(self, resource: str = "core") -> tuple[int | None, int | None]:
        return self.resource_limits.get(resource, (None, None))

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        allow_404: bool = False,
        _retried: bool = False,
    ) -> Any:
        url = path if path.startswith("http") else f"{self.base_url}{path}"
        resp = self.session.request(
            method=method.upper(),
            url=url,
            headers=self._headers(),
            params=params,
            json=json_body,
            timeout=self.timeout_seconds,
        )
        resource, remaining, reset_at = self._update_rate_limit(path, resp.headers)

        if resp.status_code in (403, 429):
            body_text = (resp.text or "").lower()
            retry_after_raw = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
            is_rate_limit = (
                resp.status_code == 429
                or remaining == 0
                or retry_after_raw is not None
                or "rate limit" in body_text
            )
            if is_rate_limit:
                wait_seconds = 0.0
                if retry_after_raw and str(retry_after_raw).isdigit():
                    wait_seconds = float(retry_after_raw)
                elif reset_at is not None:
                    # Add a +1.5s cushion past integer Unix reset timestamp to avoid
                    # firing milliseconds before GitHub's edge bucket resets.
                    wait_seconds = max(1.5, float(reset_at) - time.time() + 1.5)
                else:
                    wait_seconds = 2.0

                if not _retried and 0.0 < wait_seconds <= self.max_backoff_seconds:
                    logger.warning(
                        "GitHub %s rate limit hit on %s; backing off %.1fs (remaining=%s)",
                        resource,
                        path,
                        wait_seconds,
                        remaining,
                    )
                    self.sleep_fn(wait_seconds)
                    return self._request(
                        method,
                        path,
                        params=params,
                        json_body=json_body,
                        allow_404=allow_404,
                        _retried=True,
                    )

                raise GitHubRateLimitError(
                    remaining=remaining if remaining is not None else 0,
                    reset_at=reset_at,
                    message=f"Rate limit exceeded on {method.upper()} {path}",
                    url=url,
                    resource=resource,
                )

        if allow_404 and resp.status_code == 404:
            return None

        if resp.status_code >= 400:
            raise GitHubAPIError(resp.status_code, (resp.text or resp.reason or "").strip(), url=url)

        if remaining is not None and remaining <= 3:
            logger.warning(
                "GitHub %s rate limit low: x-ratelimit-remaining=%d (reset=%s)",
                resource,
                remaining,
                reset_at,
            )

        if resp.status_code == 204 or not resp.content:
            return None
        return resp.json()

    def get_pr(self, owner: str, repo: str, number: int) -> dict[str, Any]:
        return self._request("GET", f"/repos/{owner}/{repo}/pulls/{number}")

    def get_issue(self, owner: str, repo: str, number: int) -> dict[str, Any]:
        return self._request("GET", f"/repos/{owner}/{repo}/issues/{number}")

    def list_pr_files(
        self, owner: str, repo: str, number: int, *, max_pages: int = 3
    ) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            batch = self._request(
                "GET",
                f"/repos/{owner}/{repo}/pulls/{number}/files",
                params={"per_page": 100, "page": page},
            )
            if not batch:
                break
            files.extend(batch)
            if len(batch) < 100:
                break
        return files

    def list_pr_commits(
        self, owner: str, repo: str, number: int, *, max_pages: int = 2
    ) -> list[dict[str, Any]]:
        commits: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            batch = self._request(
                "GET",
                f"/repos/{owner}/{repo}/pulls/{number}/commits",
                params={"per_page": 100, "page": page},
            )
            if not batch:
                break
            commits.extend(batch)
            if len(batch) < 100:
                break
        return commits

    def get_pr_ci_summary(
        self,
        owner: str,
        repo: str,
        head_sha: str,
        *,
        commits: list[dict[str, Any]] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Inspect check-runs on head SHA and elapsed time since last commit."""
        if not head_sha:
            return {
                "first_run_failed": False,
                "failing_checks": 0,
                "followup_commits": 0,
                "hours_since_last_commit": 0.0,
            }

        try:
            data = self._request(
                "GET",
                f"/repos/{owner}/{repo}/commits/{head_sha}/check-runs",
                params={"per_page": 100},
                allow_404=True,
            ) or {}
        except GitHubAPIError:
            data = {}

        check_runs = data.get("check_runs", []) if isinstance(data, dict) else []
        failing_conclusions = {"failure", "timed_out", "action_required"}
        failing_checks = sum(
            1 for run in check_runs if run.get("conclusion") in failing_conclusions
        )

        commit_list = commits or []
        followup_commits = max(0, len(commit_list) - 1)
        hours_since_last = 0.0
        if commit_list:
            last_commit = commit_list[-1]
            date_str = (
                (last_commit.get("commit") or {}).get("committer", {}).get("date")
                or (last_commit.get("commit") or {}).get("author", {}).get("date")
            )
            dt = _parse_iso_datetime(date_str)
            if dt is not None:
                ref_now = now or datetime.now(timezone.utc)
                hours_since_last = max(0.0, (ref_now - dt).total_seconds() / 3600.0)

        return {
            "first_run_failed": failing_checks > 0 and followup_commits == 0,
            "failing_checks": failing_checks,
            "followup_commits": followup_commits,
            "hours_since_last_commit": round(hours_since_last, 2),
        }

    def get_author(
        self,
        owner: str,
        repo: str,
        username: str,
        *,
        author_association: str = "NONE",
        now: datetime | None = None,
    ) -> dict[str, Any]:
        assoc = (author_association or "NONE").upper()
        cache_key = (owner, repo, username)
        if cache_key in self._author_cache:
            cached = dict(self._author_cache[cache_key])
            if assoc in {"OWNER", "MEMBER", "COLLABORATOR", "CONTRIBUTOR"}:
                cached["author_association"] = assoc
                cached["repo_merged_prs"] = max(int(cached.get("repo_merged_prs", 0)), 1)
                if cached.get("total_merged_prs") in (None, 0):
                    cached["total_merged_prs"] = 1
            return cached

        user_data = self._request("GET", f"/users/{quote(username)}", allow_404=True) or {}
        created_dt = _parse_iso_datetime(user_data.get("created_at"))
        account_age_days: int | None = None
        if created_dt is not None:
            ref_now = now or datetime.now(timezone.utc)
            account_age_days = max(0, (ref_now - created_dt).days)

        is_bot = (user_data.get("type") == "Bot") or username.lower().endswith("[bot]")

        repo_merged_prs = 0
        total_merged_prs: int | None = 0

        if assoc in {"OWNER", "MEMBER", "COLLABORATOR", "CONTRIBUTOR"} or is_bot:
            repo_merged_prs = 1
            total_merged_prs = 1
        elif assoc == "FIRST_TIMER":
            repo_merged_prs = 0
            total_merged_prs = 0
        else:
            try:
                if assoc == "FIRST_TIME_CONTRIBUTOR":
                    repo_merged_prs = 0
                else:
                    repo_search = self._request(
                        "GET",
                        "/search/issues",
                        params={
                            "q": f"repo:{owner}/{repo} type:pr is:merged author:{username}",
                            "per_page": 1,
                        },
                    )
                    repo_merged_prs = int((repo_search or {}).get("total_count", 0))

                global_search = self._request(
                    "GET",
                    "/search/issues",
                    params={
                        "q": f"type:pr is:merged author:{username}",
                        "per_page": 1,
                    },
                )
                total_merged_prs = int((global_search or {}).get("total_count", 0))
            except GitHubRateLimitError:
                raise
            except GitHubAPIError as exc:
                logger.warning("Author search fallback for %s (%s)", username, exc)
                total_merged_prs = None

        info = {
            "login": username,
            "account_age_days": account_age_days,
            "repo_merged_prs": repo_merged_prs,
            "total_merged_prs": total_merged_prs,
            "author_association": assoc,
            "is_bot": is_bot,
        }
        self._author_cache[cache_key] = info
        return info

    def list_open_prs(
        self, owner: str, repo: str, *, max_items: int = 50
    ) -> list[dict[str, Any]]:
        """List open pull requests directly via `/pulls` (paginated, capped)."""
        prs: list[dict[str, Any]] = []
        per_page = min(100, max_items)
        page = 1
        while len(prs) < max_items:
            core_rem, _ = self.get_resource_remaining("core")
            if core_rem is not None and core_rem <= 2 and page > 1:
                logger.warning("Stopping PR pagination early due to low GitHub core rate limit")
                break
            batch = self._request(
                "GET",
                f"/repos/{owner}/{repo}/pulls",
                params={
                    "state": "open",
                    "per_page": per_page,
                    "page": page,
                    "sort": "created",
                    "direction": "desc",
                },
            )
            if not batch:
                break
            for raw in batch:
                prs.append(
                    {
                        "number": int(raw["number"]),
                        "kind": "pr",
                        "title": raw.get("title") or "",
                        "body": raw.get("body") or "",
                        "html_url": raw.get("html_url") or "",
                        "created_at": raw.get("created_at") or "",
                        "author_login": (raw.get("user") or {}).get("login") or "",
                        "raw": raw,
                    }
                )
                if len(prs) >= max_items:
                    break
            if len(batch) < per_page:
                break
            page += 1
        return prs

    def list_open_items(
        self, owner: str, repo: str, *, max_items: int = 100
    ) -> list[dict[str, Any]]:
        """List open PRs and issues in the repository (paginated, capped)."""
        items: list[dict[str, Any]] = []
        per_page = min(100, max_items)
        page = 1
        while len(items) < max_items:
            core_rem, _ = self.get_resource_remaining("core")
            if core_rem is not None and core_rem <= 2 and page > 1:
                logger.warning("Stopping pagination early due to low GitHub rate limit")
                break
            batch = self._request(
                "GET",
                f"/repos/{owner}/{repo}/issues",
                params={
                    "state": "open",
                    "per_page": per_page,
                    "page": page,
                    "sort": "created",
                    "direction": "desc",
                },
            )
            if not batch:
                break
            for raw in batch:
                user_obj = raw.get("user") or {}
                items.append(
                    {
                        "number": int(raw["number"]),
                        "kind": "pr" if "pull_request" in raw else "issue",
                        "title": raw.get("title") or "",
                        "body": raw.get("body") or "",
                        "html_url": raw.get("html_url") or "",
                        "created_at": raw.get("created_at") or "",
                        "user": user_obj,
                        "author_login": user_obj.get("login") or "",
                        "author_association": raw.get("author_association") or "NONE",
                    }
                )
                if len(items) >= max_items:
                    break
            if len(batch) < per_page:
                break
            page += 1
        return items

    def get_repo_tree(self, owner: str, repo: str, *, ref: str = "HEAD") -> list[str]:
        """List blob paths in the repository tree; returns [] if GitHub truncated it."""
        data = self._request(
            "GET",
            f"/repos/{owner}/{repo}/git/trees/{quote(ref, safe='')}",
            params={"recursive": "1"},
            allow_404=True,
        )
        if not data or "tree" not in data:
            return []
        if data.get("truncated"):
            logger.warning(
                "Repository tree for %s/%s was truncated by GitHub; skipping path existence checks",
                owner,
                repo,
            )
            return []
        return [
            entry["path"]
            for entry in data["tree"]
            if entry.get("type") == "blob" and entry.get("path")
        ]

    def get_issue_status(self, owner: str, repo: str, number: int) -> dict[str, Any]:
        cache_key = (owner, repo, number)
        if cache_key in self._issue_status_cache:
            return self._issue_status_cache[cache_key]

        data = self._request(
            "GET",
            f"/repos/{owner}/{repo}/issues/{number}",
            allow_404=True,
        )
        if data is None:
            status = {"exists": False, "state": None, "is_pr": False}
        else:
            status = {
                "exists": True,
                "state": data.get("state"),
                "is_pr": "pull_request" in data,
            }
        self._issue_status_cache[cache_key] = status
        return status

    def search_code_symbol(self, owner: str, repo: str, symbol: str) -> bool | None:
        """Check if a symbol exists via GitHub Code Search when no local tree is available."""
        if not self.token:
            return None
        cs_rem, _ = self.get_resource_remaining("code_search")
        if cs_rem is not None and cs_rem <= 1:
            return None
        try:
            data = self._request(
                "GET",
                "/search/code",
                params={"q": f'"{symbol}" repo:{owner}/{repo}', "per_page": 1},
            )
            return int((data or {}).get("total_count", 0)) > 0
        except GitHubAPIError:
            return None

    def add_labels(self, owner: str, repo: str, number: int, labels: list[str]) -> list[dict[str, Any]]:
        if not labels:
            return []
        return self._request(
            "POST",
            f"/repos/{owner}/{repo}/issues/{number}/labels",
            json_body={"labels": labels},
        ) or []

    def remove_label(self, owner: str, repo: str, number: int, label: str) -> None:
        encoded = quote(label, safe="")
        self._request(
            "DELETE",
            f"/repos/{owner}/{repo}/issues/{number}/labels/{encoded}",
            allow_404=True,
        )

    def list_comments(
        self, owner: str, repo: str, number: int, *, max_pages: int = 5
    ) -> list[dict[str, Any]]:
        comments: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            batch = self._request(
                "GET",
                f"/repos/{owner}/{repo}/issues/{number}/comments",
                params={"per_page": 100, "page": page},
            )
            if not batch:
                break
            comments.extend(batch)
            if len(batch) < 100:
                break
        return comments

    def create_comment(self, owner: str, repo: str, number: int, body: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/repos/{owner}/{repo}/issues/{number}/comments",
            json_body={"body": body},
        )

    def update_comment(self, owner: str, repo: str, comment_id: int, body: str) -> dict[str, Any]:
        return self._request(
            "PATCH",
            f"/repos/{owner}/{repo}/issues/comments/{comment_id}",
            json_body={"body": body},
        )

    def upsert_comment(
        self,
        owner: str,
        repo: str,
        number: int,
        body: str,
        *,
        marker: str = COMMENT_MARKER,
    ) -> dict[str, Any]:
        """Update existing Slopfilter comment in place if marker found, else create one."""
        existing = self.list_comments(owner, repo, number)
        for comment in existing:
            if marker in (comment.get("body") or ""):
                comment_id = comment.get("id")
                updated = self.update_comment(owner, repo, int(comment_id), body)
                return {"action": "updated", "comment_id": comment_id, "comment": updated}

        created = self.create_comment(owner, repo, number, body) or {}
        return {"action": "created", "comment_id": created.get("id"), "comment": created}

    def close_item(self, owner: str, repo: str, number: int, *, is_pr: bool = True) -> dict[str, Any]:
        endpoint = (
            f"/repos/{owner}/{repo}/pulls/{number}"
            if is_pr
            else f"/repos/{owner}/{repo}/issues/{number}"
        )
        return self._request("PATCH", endpoint, json_body={"state": "closed"})
