"""GitHub Actions entrypoint for Slopfilter (`pull_request` and `issues` events)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from slopfilter.config import SlopfilterConfig, load_config
from slopfilter.github import GitHubClient, resolve_github_token
from slopfilter.models import ItemKind
from slopfilter.triage import TriageOutcome, triage_item


def _parse_bool(raw: str | None) -> bool:
    return (raw or "").strip().lower() in {"1", "true", "yes", "on"}


def _extract_event_target(
    payload: dict[str, Any], event_name: str | None = None
) -> tuple[str, str, int, ItemKind]:
    repo_full = (
        (payload.get("repository") or {}).get("full_name")
        or os.environ.get("GITHUB_REPOSITORY")
        or ""
    )
    if "/" not in repo_full:
        raise ValueError("Unable to determine repository owner/repo from event payload or GITHUB_REPOSITORY")
    owner, repo = repo_full.split("/", 1)

    if "pull_request" in payload and isinstance(payload["pull_request"], dict):
        pr_num = int(payload["pull_request"]["number"])
        return owner, repo, pr_num, "pr"
    if "issue" in payload and isinstance(payload["issue"], dict):
        issue_obj = payload["issue"]
        kind: ItemKind = "pr" if "pull_request" in issue_obj else "issue"
        return owner, repo, int(issue_obj["number"]), kind

    raise ValueError(
        f"Unsupported GitHub event '{event_name or 'unknown'}': expected 'pull_request' or 'issue' payload"
    )


def _write_github_output(output_path: str | None, outcome: TriageOutcome) -> None:
    if not output_path:
        return
    path = Path(output_path)
    signals_json = json.dumps([s.to_dict() for s in outcome.verdict.fired_signals])
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"score={outcome.verdict.score}\n")
        fh.write(f"label={outcome.verdict.label}\n")
        fh.write(f"signals={signals_json}\n")


def run_action(
    *,
    client: GitHubClient | None = None,
    event_payload: dict[str, Any] | None = None,
    config: SlopfilterConfig | None = None,
    dry_run: bool | None = None,
    local_repo_path: Path | None = None,
) -> TriageOutcome:
    """Execute Slopfilter triage for a GitHub Actions PR or issue event."""
    if event_payload is None:
        event_path = os.environ.get("GITHUB_EVENT_PATH")
        if not event_path or not Path(event_path).is_file():
            raise FileNotFoundError("GITHUB_EVENT_PATH is missing or does not point to an event file")
        event_payload = json.loads(Path(event_path).read_text(encoding="utf-8"))

    event_name = os.environ.get("GITHUB_EVENT_NAME")
    owner, repo, number, kind = _extract_event_target(event_payload, event_name)

    workspace_env = os.environ.get("GITHUB_WORKSPACE")
    workspace_dir = Path(workspace_env) if workspace_env else None
    if local_repo_path is None and workspace_dir is not None and workspace_dir.is_dir():
        local_repo_path = workspace_dir

    if config is None:
        config_path = os.environ.get("SLOPFILTER_CONFIG") or None
        config = load_config(config_path, workspace_dir=workspace_dir)

    if dry_run is None:
        dry_run = _parse_bool(os.environ.get("SLOPFILTER_DRY_RUN"))

    if client is None:
        # Action mode strictly reads GITHUB_TOKEN only (never external CLIs or other keys).
        token = resolve_github_token(allow_gh_cli=False)
        client = GitHubClient(token=token)

    outcome = triage_item(
        client,
        owner,
        repo,
        number,
        config,
        kind=kind,
        dry_run=dry_run,
        scan_mode=False,
        local_repo_path=local_repo_path,
    )

    _write_github_output(os.environ.get("GITHUB_OUTPUT"), outcome)

    mode_str = "DRY-RUN" if dry_run else "APPLIED"
    print(
        f"[slopfilter] ({mode_str}) {owner}/{repo}#{number} ({kind}) -> "
        f"{outcome.verdict.label} (score={outcome.verdict.score}/100)"
    )
    for sig in outcome.verdict.fired_signals:
        print(f"[slopfilter]   signal {sig.name} (+{sig.weight}): {sig.evidence}")
    if outcome.closed:
        print(f"[slopfilter]   auto-closed #{number} (score >= {config.auto_close_threshold})")

    return outcome


def main() -> int:
    run_action()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
