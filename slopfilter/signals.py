"""Deterministic, zero-LLM triage signals over PR/issue metadata and diffs.

Opinionated trade-off: precision beats recall. Every signal here is auditable
against exact repository facts and diff numbers so a maintainer can verify
a flag in seconds without trusting a model black box.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from slopfilter.config import SlopfilterConfig
from slopfilter.models import OpenItem, PRData, SignalResult

GENERIC_FILLER_PHRASES: tuple[str, ...] = (
    "improves code quality and maintainability",
    "enhances code quality and maintainability",
    "improves readability and maintainability",
    "enhances readability and maintainability",
    "makes the code cleaner and more maintainable",
    "ensures better maintainability",
    "enhances overall code quality",
    "improves overall code quality",
    "improves overall performance and reliability",
    "enhances overall system stability",
    "in summary, this pull request",
    "this pull request aims to",
    "comprehensive solution",
    "robust and scalable",
    "seamless integration",
    "adheres to best practices",
    "follows industry best practices",
    "aligns with industry standards",
    "clean, modular, and maintainable",
    "refactor for better maintainability",
    "various improvements and bug fixes",
)

# Explicit, auditable list of coding-agent prompt instructions accidentally
# pasted into PR/issue descriptions (modeled on real leaked-prompt PRs).
PROMPT_LEAKAGE_PHRASES: tuple[str, ...] = (
    "keep the change narrow",
    "keep changes minimal and scoped",
    "keep this scoped to",
    "scoped to the relevant implementation",
    "straightforward to review",
    "if any function parameters or returns are missing",
    "if any type annotations are missing",
    "do not modify unrelated",
    "only modify files directly related",
    "make sure all existing tests pass",
    "make sure to run the test suite",
    "avoid unnecessary refactoring",
    "follow the repository conventions",
    "below is a summary of the changes requested",
    "as instructed in the task",
    "per your instructions",
)

PROMPT_LEAKAGE_IMPERATIVE_RE = re.compile(
    r"(?:"
    r"\byou should (?:also |always |only |first |make sure|ensure|avoid|refactor|update|add|keep|check|verify)\b"
    r"|\bensure that (?:the |all |your )?(?:changes|tests|types|type annotations|implementation|diff|code|patch)\b"
    r"|\bmake sure to (?:keep|preserve|follow|avoid|include tests|add type|verify all|only modify)\b"
    r")",
    re.IGNORECASE,
)

PROMPT_LEAKAGE_HEADER_RE = re.compile(
    r"^#{1,6}\s*(?:Task Instructions|System Instructions|Agent Instructions|"
    r"Coding Guidelines|Instructions for Review|Prompt Instructions)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "n/a",
        "na",
        "tbd",
        "todo",
        "none",
        "null",
        "nil",
        "-",
        "--",
        "...",
        "placeholder",
        "describe your changes",
        "describe your changes here",
        "add description here",
        "insert description here",
        "what does this pr do",
        "fixes #",
        "closes #",
        "resolves #",
    }
)

DOC_OR_CONFIG_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".rst",
        ".txt",
        ".adoc",
        ".yml",
        ".yaml",
        ".json",
        ".toml",
        ".ini",
        ".cfg",
        ".lock",
        ".csv",
        ".svg",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".pdf",
    }
)

SOURCE_EXTENSIONS: frozenset[str] = frozenset(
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
        ".ex",
        ".exs",
        ".sh",
    }
)

CODE_PREFIXES: tuple[str, ...] = ("src/", "lib/", "app/", "pkg/", "internal/", "cmd/")

COMMON_TECH_CAMELCASE: frozenset[str] = frozenset(
    {
        "GitHub",
        "GitLab",
        "TypeScript",
        "JavaScript",
        "CoffeeScript",
        "PyTorch",
        "TensorFlow",
        "FastAPI",
        "SQLAlchemy",
        "PostgreSQL",
        "MySQL",
        "MongoDB",
        "GraphQL",
        "OAuth",
        "OpenSSL",
        "OpenAPI",
        "PullRequest",
        "DevTools",
        "WebSocket",
        "WebSockets",
        "MacOS",
        "CloudFlare",
        "Slopfilter",
    }
)

COMMON_BUILTIN_FUNCS: frozenset[str] = frozenset(
    {
        "print",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "range",
        "enumerate",
        "zip",
        "map",
        "filter",
        "sorted",
        "main",
        "init",
        "setup",
        "run",
        "test",
        "get",
        "post",
        "put",
        "delete",
        "patch",
        "super",
        "isinstance",
        "getattr",
        "setattr",
    }
)

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
BLOCKQUOTE_LINE_RE = re.compile(r"^\s*>.*$", re.MULTILINE)
HEADING_LINE_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$")
UNCHECKED_BOX_RE = re.compile(r"^\s*[-*]\s*\[ \]\s*.*$")
CHECKED_BOX_RE = re.compile(r"^\s*[-*]\s*\[[xX]\]\s*")
WORD_RE = re.compile(r"[A-Za-z0-9_]+")
ISSUE_REF_RE = re.compile(
    r"(?:^|[\s(\[])(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#(\d+)\b"
    r"|https?://github\.com/[^/\s]+/[^/\s]+/issues/(\d+)\b"
)
CLOSING_ISSUE_RE = re.compile(
    r"(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s+"
    r"(?:(?:([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?#(\d+)"
    r"|https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/(\d+))",
    re.IGNORECASE,
)
DETAILS_BLOCK_RE = re.compile(r"<details\b[^>]*>.*?</details>", re.IGNORECASE | re.DOTALL)
URL_RE = re.compile(r"https?://[^\s)>\]\"']+")
PATH_WITH_SLASH_RE = re.compile(
    r"(?<![A-Za-z0-9_/:.])"
    r"([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\."
    r"(?:py|js|jsx|ts|tsx|go|rs|java|kt|rb|php|c|cc|cpp|h|hpp|cs|yml|yaml|json|toml|md|sh|sql|css|html|txt))\b"
)
BACKTICK_FILE_RE = re.compile(
    r"`([A-Za-z0-9_.-]+\.(?:py|js|jsx|ts|tsx|go|rs|java|kt|rb|php|c|cc|cpp|h|hpp|cs))`"
)
FUNC_CALL_RE = re.compile(r"(?:`([A-Za-z_][A-Za-z0-9_]*)\(\)`|\b([a-z][a-z0-9_]*_[a-z0-9_]*)\(\))")
CLASS_DECL_RE = re.compile(
    r"(?:`([A-Z][a-z0-9]+[A-Z][A-Za-z0-9_]*)`|\b(?:class|struct|interface)\s+([A-Z][A-Za-z0-9_]+)\b)"
)
BACKTICK_SNAKE_RE = re.compile(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`")
DEF_SYMBOL_RE = re.compile(
    r"(?:\b(?:def|func)\s+([A-Za-z_][A-Za-z0-9_]+)\b|\bfunction\s+([a-z_][a-z0-9_]*_[a-z0-9_]+)\b)"
)
AI_DISCLOSURE_CHECKBOX_RE = re.compile(
    r"^\s*[-*]\s*\[[xX]\]\s*[^\n]*(?:\bai\b|llm|copilot|claude|assist|generat|disclos|no\s+ai)",
    re.IGNORECASE | re.MULTILINE,
)
AI_DISCLOSURE_HEADING_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s*|\*\*)(?:ai\s+disclosure|ai\s+usage|ai\s+assistance)(?:\*\*)?\s*\n+(.+?)(?=\n#{1,6}\s|\Z)",
    re.IGNORECASE | re.DOTALL,
)
AI_DISCLOSURE_INLINE_RE = re.compile(
    r"(?:ai\s+disclosure\s*:|ai[- ]assisted\s*:|no\s+ai\s+was\s+used|written\s+without\s+ai|generated\s+(?:with|using)\s+ai)",
    re.IGNORECASE,
)


def _strip_comments(text: str) -> str:
    return HTML_COMMENT_RE.sub("", text or "")


def count_meaningful_words(body: str) -> int:
    """Count non-boilerplate words after removing HTML comments and markdown headings."""
    cleaned = _strip_comments(body)
    kept_lines: list[str] = []
    for line in cleaned.splitlines():
        if HEADING_LINE_RE.match(line.strip()):
            continue
        if UNCHECKED_BOX_RE.match(line):
            continue
        stripped = CHECKED_BOX_RE.sub("", line).strip()
        if stripped.lower() in PLACEHOLDER_VALUES:
            continue
        kept_lines.append(stripped)
    return len(WORD_RE.findall(" ".join(kept_lines)))


def is_test_file(path: str) -> bool:
    norm = path.replace("\\", "/").lower()
    parts = [p for p in norm.split("/") if p]
    if any(part in {"test", "tests", "__tests__", "spec", "specs"} for part in parts[:-1]):
        return True
    name = parts[-1] if parts else ""
    if name.startswith("test_") or name.startswith("spec_"):
        return True
    stem = Path(name).stem
    if stem.endswith(("_test", "_spec", ".test", ".spec")):
        return True
    return False


def is_behavior_file(path: str) -> bool:
    norm = path.replace("\\", "/").lstrip("./")
    lower = norm.lower()
    if is_test_file(norm):
        return False
    if lower.startswith(".github/") or Path(lower).name in {
        "readme",
        "readme.md",
        "license",
        "changelog.md",
        ".gitignore",
    }:
        return False
    suffix = Path(lower).suffix
    if suffix in DOC_OR_CONFIG_EXTENSIONS:
        return False
    if lower.startswith(CODE_PREFIXES) or suffix in SOURCE_EXTENSIONS:
        return True
    return False


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").strip().lstrip("./")


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _is_earlier_item(other: OpenItem, current: PRData) -> bool:
    other_dt = _parse_dt(other.created_at)
    cur_dt = _parse_dt(current.created_at)
    if other_dt is not None and cur_dt is not None and other_dt != cur_dt:
        return other_dt < cur_dt
    return other.number < current.number


def signal_first_time_contributor(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["first_time_contributor"]
    assoc = (pr.author.author_association or "NONE").upper()
    is_trusted_member = assoc in {"OWNER", "MEMBER", "COLLABORATOR"}
    fired = pr.author.repo_merged_prs == 0 and not is_trusted_member
    evidence = (
        f"Author @{pr.author.login} has {pr.author.repo_merged_prs} prior merged PR(s) "
        f"in this repository (association: {assoc})."
    )
    return SignalResult(
        name="first_time_contributor",
        family="author",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_new_account(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["new_account"]
    min_days = cfg.first_time_contributor_limits.min_account_age_days
    age = pr.author.account_age_days
    if age is None:
        return SignalResult(
            name="new_account",
            family="author",
            fired=False,
            weight=weight,
            evidence=f"Account age unavailable (threshold: < {min_days} days).",
        )
    fired = age < min_days
    evidence = f"GitHub account age is {age} day(s) (threshold: < {min_days} days)."
    return SignalResult(
        name="new_account",
        family="author",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_zero_prior_merged_prs(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["zero_prior_merged_prs"]
    assoc = (pr.author.author_association or "NONE").upper()
    is_trusted_member = assoc in {"OWNER", "MEMBER", "COLLABORATOR", "CONTRIBUTOR"}
    if pr.author.total_merged_prs is None:
        return SignalResult(
            name="zero_prior_merged_prs",
            family="author",
            fired=False,
            weight=weight,
            evidence=f"Global merged PR count unavailable for @{pr.author.login} (search restricted).",
        )
    fired = pr.author.total_merged_prs == 0 and not is_trusted_member
    evidence = (
        f"Author @{pr.author.login} has {pr.author.total_merged_prs} merged PR(s) "
        f"visible across GitHub."
    )
    return SignalResult(
        name="zero_prior_merged_prs",
        family="author",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_large_diff_sparse_desc(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["large_diff_sparse_desc"]
    if pr.kind == "issue":
        return SignalResult(
            name="large_diff_sparse_desc",
            family="shape",
            fired=False,
            weight=weight,
            evidence="Not applicable to issues (0 diff lines).",
        )
    lines_changed = sum(f.additions + f.deletions for f in pr.files)
    word_count = count_meaningful_words(pr.body)
    max_lines = cfg.shape.large_diff_lines
    if pr.author.repo_merged_prs == 0:
        max_lines = min(max_lines, cfg.first_time_contributor_limits.max_diff_lines)
    min_words = cfg.shape.min_words_for_large_diff
    fired = lines_changed > max_lines and word_count < min_words
    evidence = (
        f"Diff modifies {lines_changed} lines across {len(pr.files)} file(s) with "
        f"{word_count} meaningful word(s) in description (thresholds: >{max_lines} lines, <{min_words} words)."
    )
    return SignalResult(
        name="large_diff_sparse_desc",
        family="shape",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_many_files_touched(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["many_files_touched"]
    if pr.kind == "issue":
        return SignalResult(
            name="many_files_touched",
            family="shape",
            fired=False,
            weight=weight,
            evidence="Not applicable to issues (0 files touched).",
        )
    file_count = len(pr.files)
    max_files = cfg.shape.max_files_touched
    if pr.author.repo_merged_prs == 0:
        max_files = min(max_files, cfg.first_time_contributor_limits.max_files_touched)
    fired = file_count > max_files
    evidence = f"PR touches {file_count} files (threshold: >{max_files} files)."
    return SignalResult(
        name="many_files_touched",
        family="shape",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_code_without_tests(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["code_without_tests"]
    if pr.kind == "issue":
        return SignalResult(
            name="code_without_tests",
            family="shape",
            fired=False,
            weight=weight,
            evidence="Not applicable to issues (0 files touched).",
        )
    behavior_files = [f.filename for f in pr.files if is_behavior_file(f.filename)]
    test_files = [f.filename for f in pr.files if is_test_file(f.filename)]
    fired = len(behavior_files) > 0 and len(test_files) == 0
    sample = ", ".join(behavior_files[:3]) if behavior_files else "none"
    evidence = (
        f"Touched {len(behavior_files)} behavior-changing file(s) ({sample}) "
        f"with {len(test_files)} test file(s) touched."
    )
    return SignalResult(
        name="code_without_tests",
        family="shape",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def _analyze_template_sections(body: str) -> tuple[int, int, int]:
    """Return (total_sections, empty_or_placeholder_sections, meaningful_words)."""
    cleaned = _strip_comments(body)
    meaningful_words = count_meaningful_words(body)

    sections: list[list[str]] = []
    current_lines: list[str] | None = None
    for line in cleaned.splitlines():
        if HEADING_LINE_RE.match(line.strip()):
            if current_lines is not None:
                sections.append(current_lines)
            current_lines = []
        elif current_lines is not None:
            current_lines.append(line)
    if current_lines is not None:
        sections.append(current_lines)

    empty_sections = 0
    for sec_lines in sections:
        meaningful_lines: list[str] = []
        has_checked_box = False
        for line in sec_lines:
            stripped = line.strip()
            if not stripped:
                continue
            if CHECKED_BOX_RE.match(stripped):
                has_checked_box = True
                meaningful_lines.append(CHECKED_BOX_RE.sub("", stripped).strip())
                continue
            if UNCHECKED_BOX_RE.match(stripped):
                continue
            if stripped.lower() in PLACEHOLDER_VALUES:
                continue
            meaningful_lines.append(stripped)
        text = " ".join(meaningful_lines).strip()
        if not text and not has_checked_box:
            empty_sections += 1
        elif text.lower() in PLACEHOLDER_VALUES:
            empty_sections += 1

    return len(sections), empty_sections, meaningful_words


def signal_empty_template(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["empty_template"]
    total_sections, empty_sections, words = _analyze_template_sections(pr.body)
    fired = words < 5 or empty_sections >= 2 or (empty_sections >= 1 and words < 15)
    if total_sections > 0:
        evidence = (
            f"Found {empty_sections} empty/placeholder template section(s) out of "
            f"{total_sections} section(s), with {words} meaningful word(s)."
        )
    else:
        evidence = f"Description contains {words} meaningful word(s) (minimum expected: >=5 words)."
    return SignalResult(
        name="empty_template",
        family="description",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def extract_issue_references(text: str) -> list[int]:
    refs: list[int] = []
    for match in ISSUE_REF_RE.finditer(text or ""):
        num_str = match.group(1) or match.group(2)
        if num_str:
            num = int(num_str)
            if num not in refs:
                refs.append(num)
    return refs


def extract_closing_issue_references(text: str, *, repository: str = "") -> list[int]:
    """Extract issue numbers from closing keywords, ignoring cross-repo references."""
    refs: list[int] = []
    repo_norm = repository.strip().lower()
    for match in CLOSING_ISSUE_RE.finditer(text or ""):
        ref_repo = match.group(1) or match.group(3)
        num_str = match.group(2) or match.group(4)
        if not num_str:
            continue
        if ref_repo and repo_norm and ref_repo.strip().lower() != repo_norm:
            continue
        if ref_repo and not repo_norm:
            continue
        num = int(num_str)
        if num not in refs:
            refs.append(num)
    return refs


def signal_no_linked_issue(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["no_linked_issue"]
    if pr.kind == "issue":
        return SignalResult(
            name="no_linked_issue",
            family="description",
            fired=False,
            weight=weight,
            evidence="Not applicable to issues.",
        )
    combined = f"{pr.title}\n{pr.body}"
    refs = extract_issue_references(combined)
    refs = [n for n in refs if n != pr.number]
    fired = len(refs) == 0
    words = count_meaningful_words(pr.body)
    evidence = (
        f"Found {len(refs)} linked issue reference(s) in PR title/body ({words} meaningful words)."
    )
    return SignalResult(
        name="no_linked_issue",
        family="description",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_generic_filler(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["generic_filler"]
    normalized = " ".join(_strip_comments(pr.body).lower().split())
    matched = [phrase for phrase in GENERIC_FILLER_PHRASES if phrase in normalized]
    fired = len(matched) > 0
    quoted = ", ".join(f'"{m}"' for m in matched[:3]) if matched else "none"
    evidence = f"Matched {len(matched)} generic filler phrase(s) in description ({quoted})."
    return SignalResult(
        name="generic_filler",
        family="description",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_prompt_leakage(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    """Detect leaked coding-agent instructions pasted into PR/issue narrative prose.

    Strips fenced code blocks, blockquotes, <details>, and inline code spans first
    so PRs legitimately editing or quoting LLM prompt templates do not false-flag.
    """
    weight = cfg.weights["prompt_leakage"]
    prose = _strip_comments(pr.body)
    prose = DETAILS_BLOCK_RE.sub(" ", prose)
    prose = FENCED_CODE_RE.sub(" ", prose)
    prose = BLOCKQUOTE_LINE_RE.sub(" ", prose)
    prose = INLINE_CODE_RE.sub(" ", prose)

    matched: list[str] = []
    normalized = " ".join(prose.lower().split())
    for phrase in PROMPT_LEAKAGE_PHRASES:
        if phrase in normalized and phrase not in matched:
            matched.append(phrase)

    for match in PROMPT_LEAKAGE_IMPERATIVE_RE.finditer(prose):
        snippet = " ".join(match.group(0).strip().lower().split())
        if snippet not in matched:
            matched.append(snippet)

    for match in PROMPT_LEAKAGE_HEADER_RE.finditer(prose):
        header_txt = match.group(0).strip()
        if header_txt not in matched:
            matched.append(header_txt)

    fired = len(matched) > 0
    quoted = ", ".join(f'"{m}"' for m in matched[:3]) if matched else "none"
    evidence = f"Detected {len(matched)} leaked prompt instruction pattern(s) ({quoted})."
    return SignalResult(
        name="prompt_leakage",
        family="description",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_invalid_issue_reference(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["invalid_issue_reference"]
    closing_refs = [
        n
        for n in extract_closing_issue_references(
            f"{pr.title}\n{pr.body}", repository=pr.repository
        )
        if n != pr.number
    ]
    invalid: list[str] = []
    for num in closing_refs:
        status = pr.referenced_issues.get(num)
        if status is None:
            continue
        if not status.get("exists", True):
            invalid.append(f"#{num} (does not exist)")
        elif status.get("state") == "closed":
            invalid.append(f"#{num} (already closed)")

    fired = len(invalid) > 0
    evidence = (
        f"Claims to fix {len(invalid)} invalid/closed issue reference(s) out of "
        f"{len(closing_refs)} closing reference(s): {', '.join(invalid) if invalid else 'none'}."
    )
    return SignalResult(
        name="invalid_issue_reference",
        family="description",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def _extract_candidate_paths(text: str) -> list[str]:
    cleaned = URL_RE.sub(" ", DETAILS_BLOCK_RE.sub(" ", text or ""))
    candidates: list[str] = []
    for match in PATH_WITH_SLASH_RE.finditer(cleaned):
        raw = match.group(1)
        start = match.start(1)
        prefix_ctx = cleaned[max(0, start - 4) : start].lower()
        if prefix_ctx.endswith("/"):
            continue
        if raw.startswith(("path/to/", "example/", "tmp/")):
            continue
        norm = _normalize_path(raw)
        if norm not in candidates:
            candidates.append(norm)

    for match in BACKTICK_FILE_RE.finditer(cleaned):
        raw = _normalize_path(match.group(1))
        if raw not in candidates:
            candidates.append(raw)
    return candidates


def signal_hallucinated_file_paths(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["hallucinated_file_paths"]
    if not pr.repo_tree:
        return SignalResult(
            name="hallucinated_file_paths",
            family="hallucination",
            fired=False,
            weight=weight,
            evidence="Repository tree unavailable (0 paths checked).",
        )

    known_paths = {_normalize_path(p) for p in pr.repo_tree} | {
        _normalize_path(f.filename) for f in pr.files
    }
    known_basenames = {Path(p).name for p in known_paths}

    text = "\n".join([_strip_comments(pr.body), *pr.commits])
    candidates = _extract_candidate_paths(text)
    missing: list[str] = []
    for cand in candidates:
        if "/" in cand:
            if cand not in known_paths and not any(
                p.endswith("/" + cand) for p in known_paths
            ):
                missing.append(cand)
        else:
            if cand not in known_basenames and cand not in known_paths:
                missing.append(cand)

    fired = len(missing) > 0
    evidence = (
        f"Found {len(missing)} mentioned file path(s) absent from the {len(known_paths)}-file "
        f"repository tree: {', '.join(missing[:5]) if missing else 'none'}."
    )
    return SignalResult(
        name="hallucinated_file_paths",
        family="hallucination",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def _extract_candidate_symbols(text: str) -> list[str]:
    candidates: list[str] = []

    def add(sym: str | None) -> None:
        if not sym:
            return
        if sym in COMMON_TECH_CAMELCASE or sym in COMMON_BUILTIN_FUNCS:
            return
        if len(sym) < 4:
            return
        if sym not in candidates:
            candidates.append(sym)

    for match in FUNC_CALL_RE.finditer(text):
        add(match.group(1) or match.group(2))
    for match in CLASS_DECL_RE.finditer(text):
        add(match.group(1) or match.group(2))
    for match in BACKTICK_SNAKE_RE.finditer(text):
        add(match.group(1))
    for match in DEF_SYMBOL_RE.finditer(text):
        add(match.group(1) or match.group(2))

    return candidates


def _identifiers_in_patches(files: Iterable) -> set[str]:
    found: set[str] = set()
    for f in files:
        if f.patch:
            found.update(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", f.patch))
    return found


def signal_hallucinated_symbols(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["hallucinated_symbols"]
    has_local_files = bool(pr.repo_files)
    has_symbol_set = pr.repo_symbols is not None
    has_lookup = pr.symbol_lookup is not None

    if not (has_local_files or has_symbol_set or has_lookup):
        return SignalResult(
            name="hallucinated_symbols",
            family="hallucination",
            fired=False,
            weight=weight,
            evidence="Repository symbol index unavailable (0 symbols checked).",
        )

    text = "\n".join([_strip_comments(pr.body), *pr.commits])
    candidates = _extract_candidate_symbols(text)
    if not candidates:
        return SignalResult(
            name="hallucinated_symbols",
            family="hallucination",
            fired=False,
            weight=weight,
            evidence="0 explicit function/class symbol references extracted from PR text.",
        )

    diff_ids = _identifiers_in_patches(pr.files)
    missing: list[str] = []
    checked = 0

    for sym in candidates[:8]:
        if sym in diff_ids:
            checked += 1
            continue

        exists: bool | None = None
        if has_symbol_set and pr.repo_symbols is not None:
            exists = sym in pr.repo_symbols
        elif has_local_files:
            pattern = re.compile(rf"\b{re.escape(sym)}\b")
            exists = any(pattern.search(content) for content in pr.repo_files.values())
        elif pr.symbol_lookup is not None and checked < 4:
            exists = pr.symbol_lookup(sym)

        if exists is not None:
            checked += 1
            if not exists:
                missing.append(sym)

    fired = len(missing) > 0
    evidence = (
        f"Referenced {len(missing)} symbol(s) not found across {checked} checked in repository grep: "
        f"{', '.join(missing[:5]) if missing else 'none'}."
    )
    return SignalResult(
        name="hallucinated_symbols",
        family="hallucination",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_duplicate_pr(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["duplicate_pr"]
    threshold = cfg.duplication.similarity_threshold
    assoc = (pr.author.author_association or "NONE").upper()
    if assoc in {"MEMBER", "OWNER", "COLLABORATOR"}:
        return SignalResult(
            name="duplicate_pr",
            family="duplication",
            fired=False,
            weight=weight,
            evidence=f"Duplicate check skipped for repository {assoc} @{pr.author.login} (0 duplicate flags).",
        )

    current_doc = f"{pr.title}\n{_strip_comments(pr.body)}".strip()
    current_tokens = WORD_RE.findall(current_doc)
    current_login = (pr.author.login or "").strip().lower()

    eligible: list[OpenItem] = []
    for item in pr.open_items:
        if item.number == pr.number:
            continue
        # Stacked PRs and multi-package release PRs share an author and boilerplate.
        other_login = (item.author_login or "").strip().lower()
        if current_login and other_login and current_login == other_login:
            continue
        if not _is_earlier_item(item, pr):
            continue
        other_doc = f"{item.title}\n{_strip_comments(item.body)}".strip()
        if len(WORD_RE.findall(other_doc)) < 5:
            continue
        eligible.append(item)

    if len(current_tokens) < 5 or not eligible:
        return SignalResult(
            name="duplicate_pr",
            family="duplication",
            fired=False,
            weight=weight,
            evidence=f"Compared against {len(eligible)} earlier open item(s); max similarity 0.00 (threshold >= {threshold:.2f}).",
        )

    corpus = [current_doc] + [f"{it.title}\n{_strip_comments(it.body)}".strip() for it in eligible]
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return SignalResult(
            name="duplicate_pr",
            family="duplication",
            fired=False,
            weight=weight,
            evidence=f"Compared against {len(eligible)} earlier open item(s); empty token vocabulary (threshold >= {threshold:.2f}).",
        )

    sims = cosine_similarity(matrix[0:1], matrix[1:])[0]
    best_idx = int(sims.argmax())
    best_sim = float(sims[best_idx])
    best_item = eligible[best_idx]
    link = best_item.html_url or f"#{best_item.number}"
    fired = best_sim >= threshold

    evidence = (
        f"TF-IDF cosine similarity is {best_sim:.2f} against open {best_item.kind.upper()} "
        f"#{best_item.number} ({link}), threshold >= {threshold:.2f} ({len(eligible)} open items checked)."
    )
    return SignalResult(
        name="duplicate_pr",
        family="duplication",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def _has_ai_disclosure(body: str) -> bool:
    cleaned = _strip_comments(body)
    if AI_DISCLOSURE_CHECKBOX_RE.search(cleaned):
        return True
    if AI_DISCLOSURE_INLINE_RE.search(cleaned):
        return True
    match = AI_DISCLOSURE_HEADING_RE.search(cleaned)
    if match:
        section_text = match.group(1).strip()
        words = WORD_RE.findall(section_text)
        if section_text.lower() not in PLACEHOLDER_VALUES and len(words) >= 1:
            return True
    return False


def signal_missing_ai_disclosure(pr: PRData, cfg: SlopfilterConfig) -> SignalResult:
    weight = cfg.weights["missing_ai_disclosure"]
    words = count_meaningful_words(pr.body)
    if not cfg.require_ai_disclosure:
        return SignalResult(
            name="missing_ai_disclosure",
            family="disclosure",
            fired=False,
            weight=weight,
            evidence="AI disclosure not required by repository config (0 required).",
        )
    has_disclosure = _has_ai_disclosure(pr.body)
    fired = not has_disclosure
    found_count = 1 if has_disclosure else 0
    evidence = (
        f"AI disclosure required by config; found {found_count} disclosure section/checkbox "
        f"in {words}-word description."
    )
    return SignalResult(
        name="missing_ai_disclosure",
        family="disclosure",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def signal_stale_failing_ci(
    pr: PRData, cfg: SlopfilterConfig, *, scan_mode: bool = False
) -> SignalResult:
    weight = cfg.weights["stale_failing_ci"]
    stale_hours = cfg.ci.stale_hours
    if not scan_mode or pr.kind == "issue" or pr.ci is None:
        return SignalResult(
            name="stale_failing_ci",
            family="ci",
            fired=False,
            weight=weight,
            evidence=f"CI staleness only evaluated in scan mode (threshold: >= {stale_hours:.0f}h).",
        )
    ci = pr.ci
    fired = (
        ci.first_run_failed
        and ci.failing_checks > 0
        and ci.followup_commits == 0
        and ci.hours_since_last_commit >= stale_hours
    )
    evidence = (
        f"Initial CI has {ci.failing_checks} failing check(s) with {ci.followup_commits} "
        f"follow-up commit(s) after {ci.hours_since_last_commit:.1f}h (threshold: >= {stale_hours:.0f}h)."
    )
    return SignalResult(
        name="stale_failing_ci",
        family="ci",
        fired=fired,
        weight=weight,
        evidence=evidence,
    )


def evaluate_signals(
    pr: PRData,
    cfg: SlopfilterConfig,
    *,
    scan_mode: bool = False,
) -> list[SignalResult]:
    """Run all deterministic signals over a PR or issue."""
    return [
        signal_first_time_contributor(pr, cfg),
        signal_new_account(pr, cfg),
        signal_zero_prior_merged_prs(pr, cfg),
        signal_large_diff_sparse_desc(pr, cfg),
        signal_many_files_touched(pr, cfg),
        signal_code_without_tests(pr, cfg),
        signal_empty_template(pr, cfg),
        signal_no_linked_issue(pr, cfg),
        signal_generic_filler(pr, cfg),
        signal_prompt_leakage(pr, cfg),
        signal_invalid_issue_reference(pr, cfg),
        signal_hallucinated_file_paths(pr, cfg),
        signal_hallucinated_symbols(pr, cfg),
        signal_duplicate_pr(pr, cfg),
        signal_missing_ai_disclosure(pr, cfg),
        signal_stale_failing_ci(pr, cfg, scan_mode=scan_mode),
    ]
