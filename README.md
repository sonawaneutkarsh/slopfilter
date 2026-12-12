# Slopfilter

Deterministic, zero-LLM pull request and issue triage gate for open-source maintainers.

Slopfilter scores every incoming PR (and issue) using transparent, auditable heuristics from the GitHub REST API and the diff itself, labeling items `likely-slop`, `needs-info`, or `looks-real` and maintaining a single up-to-date comment explaining the exact signals that fired.

- **No LLM, no local model, no API keys** — only `GITHUB_TOKEN` (automatically provided in GitHub Actions, or read from `gh auth token` locally).
- **Conservative by default** — labels and comments only; never auto-closes unless a maintainer explicitly opts in.
- **Precision-first** — `likely-slop` requires corroboration from at least two independent signal families, and returning contributors with a merged PR in the repo have a hard trust floor (`needs-info` max).

---

## Install as a GitHub Action

Create `.github/workflows/slopfilter.yml` in your repository:

```yaml
name: Slopfilter Triage

on:
  pull_request:
    types: [opened, synchronize, reopened, edited]
  issues:
    types: [opened, edited]

permissions:
  contents: read
  pull-requests: write
  issues: write

jobs:
  triage:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: sonawaneutkarsh/slopfilter@v0.1.0
        with:
          github-token: ${{ secrets.GITHUB_TOKEN }}
          dry-run: "false"
```

### Action Inputs & Outputs

| Input | Default | Description |
|---|---|---|
| `github-token` | `${{ github.token }}` | GitHub REST API token (`pull-requests: write`, `issues: write`). |
| `dry-run` | `"false"` | If `"true"`, logs the verdict and signals without modifying labels or comments. |
| `config-path` | `".slopfilter.yml"` | Path to configuration file in the checked-out repository. |

Outputs: `score` (`0-100`), `label`, and `signals` (JSON array of fired signals).

---

## Local CLI & Dry-Run Audit

Install from PyPI (Python 3.12+):

```bash
pip install slopfilter
```

Run an offline dry-run against the bundled fixture suite (zero network, no token needed):

```bash
slopfilter scan --fixtures
slopfilter check --fixtures --case slop-huge-diff-short-generic-new-account
```

Audit a live repository's open PRs in dry-run mode before enabling labels in CI (uses `GITHUB_TOKEN` from environment or `gh auth token`):

```bash
slopfilter scan owner/repo
slopfilter check owner/repo#123 --show-comment
```

---

## Configuration (`.slopfilter.yml`)

Place `.slopfilter.yml` in the root of your repository. All fields are optional and fall back to these conservative defaults:

```yaml
thresholds:
  likely_slop: 60
  needs_info: 30

labels:
  likely_slop: likely-slop
  needs_info: needs-info
  looks_real: looks-real

require_ai_disclosure: false
exempt_bots: true

first_time_contributor_limits:
  min_account_age_days: 30
  max_files_touched: 20
  max_diff_lines: 1000

shape:
  large_diff_lines: 1000
  min_words_for_large_diff: 50
  max_files_touched: 20

duplication:
  similarity_threshold: 0.80

ci:
  stale_hours: 48

auto_close: false
auto_close_threshold: 80
```

You can also override individual signal weights under a top-level `weights:` mapping.

---

## Signals & Default Weights

| Signal | Family | Weight | Trigger Condition |
|---|---|---|---|
| `first_time_contributor` | `author` | +8 | Author has 0 prior merged PRs in this repo (excluding maintainers/collaborators). |
| `new_account` | `author` | +13 | GitHub account age < 30 days. |
| `zero_prior_merged_prs` | `author` | +7 | Author has 0 merged PRs visible anywhere on GitHub. |
| `large_diff_sparse_desc` | `shape` | +25 | Diff modifies > 1,000 lines with < 50 meaningful words in the description. |
| `many_files_touched` | `shape` | +15 | PR touches > 20 files. |
| `code_without_tests` | `shape` | +15 | Behavior-changing code files touched (`src/`, etc.) with 0 test files touched. |
| `empty_template` | `description` | +20 | PR/issue body is < 5 words or leaves template sections empty/placeholder (`TBD`, `N/A`). |
| `no_linked_issue` | `description` | +8 | PR title and body contain 0 issue references (`#123`, `Fixes #123`). |
| `generic_filler` | `description` | +20 | Body matches known generic boilerplate phrases (e.g. `"improves code quality and maintainability"`). |
| `prompt_leakage` | `description` | +30 | Top-level prose contains pasted coding-agent instructions (ignoring quoted code/blockquotes). |
| `invalid_issue_reference` | `description` | +25 | Claims to fix/close a same-repo issue number that does not exist or is already closed. |
| `hallucinated_file_paths` | `hallucination` | +25 | Description or commit messages cite file paths missing from the repository tree and PR diff. |
| `hallucinated_symbols` | `hallucination` | +20 | Description or commit messages cite functions/classes absent from a repository grep and PR diff. |
| `duplicate_pr` | `duplication` | +35 | TF-IDF cosine similarity >= 0.80 against an earlier open PR/issue by a different author (`MEMBER`/`OWNER`/`COLLABORATOR` exempt). |
| `missing_ai_disclosure` | `disclosure` | +0 (floor `needs-info`) | When `require_ai_disclosure: true`, no disclosure section or checked AI box is present. |
| `stale_failing_ci` | `ci` | +20 | Scan mode only: initial CI checks failed with 0 follow-up commits after >= 48h. |

### Guardrails

1. **Multi-family corroboration**: A single signal or single signal family can never reach `likely-slop`; at least two independent families must fire.
2. **Returning contributor trust floor**: Any author with >= 1 prior merged PR in the repository (or maintainer/collaborator association) is capped at `needs-info` and never labeled `likely-slop`.
3. **Bot exemption**: When `exempt_bots: true` (default), accounts ending in `[bot]` are scored `looks-real` with an explicit note.
4. **Idempotent comments**: Slopfilter embeds `<!-- slopfilter -->` and updates its existing comment in place on re-runs.

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest -s
```

All tests run 100% offline with mocked GitHub HTTP transport and `fixtures/cases.json`.
