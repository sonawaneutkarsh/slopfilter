# Slopfilter 2-Minute Demo Script

## 0:00–0:20 — Setup
> "Open-source maintainers spend 5 to 10 minutes reviewing pull requests that took 10 seconds to generate. Slopfilter is a triage gate that sorts incoming PRs into `likely-slop`, `needs-info`, and `looks-real` using only deterministic signals from the GitHub API and the diff — no AI, no embeddings, and no API key."

Show `.github/workflows/slopfilter.yml` (one composite action step using `${{ github.token }}`).

## 0:20–1:00 — The Scan
Run the offline dry-run scan over the fixture backlog (or `slopfilter scan owner/repo` on a live repo):

```bash
slopfilter scan --fixtures
```

Walk through the output table:
- Point out the three buckets (`likely-slop`, `needs-info`, `looks-real`) and how fast the dry-run audit completes before a maintainer turns on labels.
- Inspect one `likely-slop` PR directly:

```bash
slopfilter check --fixtures --case slop-hallucinated-paths-and-symbols
```

Read the fired evidence aloud:
- Brand-new account age in days, 0 prior merged PRs.
- Behavior-changing files touched (`src/auth/middleware.py`) with 0 test files.
- 2 nonexistent file paths (`src/auth/quantum_guard.py`, `utils/session_legacy.py`) missing from the repository tree and unknown symbols (`LegacyTokenValidator`, `purge_expired_shards`) missing from a simple grep.
- Explicit boilerplate filler phrase matches.

## 1:00–1:40 — The Comment & Trust Floor
Show the rendered PR comment preview from `slopfilter check`:
- Hidden `<!-- slopfilter -->` marker so re-runs update one comment in place instead of spamming.
- Exact score, fired signals with numeric evidence, and polite concrete steps (`Add tests covering the behavior changes`, `Verify that every file path mentioned exists in the repository`).
- Now inspect the returning contributor refactor case:

```bash
slopfilter check --fixtures --case trust-floor-returning-huge-refactor
```

Point out: raw score is 83/100 across 2,100+ changed lines and an empty template, yet the trust floor recognizes 12 prior merged PRs in the repo and caps the verdict at `needs-info` — never `likely-slop`, never auto-closed.

## 1:40–2:00 — Punchline
> "No model judged this. Every flag is a fact from the GitHub API or the diff that you can verify in two seconds — and the whole gate runs for free in GitHub Actions with `GITHUB_TOKEN`."

Note: this line exists to verify the Slopfilter Action in write mode on its own repo.
Second line to trigger a synchronize event for comment idempotency.
