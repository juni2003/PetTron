# PetTron 🤖

> **A daily AI agent that runs entirely on GitHub Actions — 100% free, zero servers.**

PetTron wakes up once a day, audits your GitHub repositories for bugs and security issues, opens Pull Requests with verified fixes, and scouts GitHub for freelance opportunities — all while you sleep.

---

## What it does

| Part | Task | Output |
|---|---|---|
| **A — Repo Auditor** | Randomly picks 1–3 of your public repos (never the excluded live ones), scans for bugs; if none, makes one small GUI/README improvement | A verified PR, **auto-merged** by PetTron itself |
| **B — Community Helper** | Finds small, recent open-source issues/discussions and posts a short helpful reply (feature idea or something-to-try), ending with Junaid's assistant sign-off + email | 2–3 comments posted, once per thread, listed in the digest |
| **Notifier** | Creates a daily digest Issue in your private log repo | GitHub Mobile push notification |

---

## Architecture

```
GitHub Actions (cron 6AM UTC daily)
         │
         ▼
   src/main.py (orchestrator)
    ┌────┴─────────────────────────────┐
    │                                  │
    ▼                                  ▼
PART A                             PART B
repo_auditor.py                    opportunity_scout.py
    │  GitHub API → fetch files         │  GitHub Search API
    ▼                                   ▼
llm_client.py                      llm_client.py
    │  Gemini 2.0 Flash                 │  Rank top 3, draft replies
    │  (Groq fallback)                  │
    ▼                                   │
verifier.py                            │
    │  Clone → patch → pytest/lint      │
    ▼                                   │
pr_manager.py                          │
    │  Open PR via GitHub API           │
    └──────────────┬────────────────────┘
                   ▼
             notifier.py
         Create Issue in pettron-logs
         → GitHub Mobile notification
```

---

## Setup Guide

### Prerequisites
- A GitHub account
- Python 3.12+ (for local testing only)
- Free API keys: Google AI Studio + GroqCloud

### Step 1 — Fork / Create Repos

1. Create the **bot repo** (this one): make it **PUBLIC** for unlimited free Actions minutes.
2. Create a **private log repo** (e.g. `YOUR_USERNAME/pettron-logs`) — set to **Private**.

### Step 2 — Get Your Free API Keys

| Service | URL | Time |
|---|---|---|
| Gemini API (Primary LLM) | [aistudio.google.com](https://aistudio.google.com) → Get API Key | ~1 min |
| Groq API (Fallback LLM) | [console.groq.com](https://console.groq.com) → API Keys | ~2 min |

### Step 3 — Create GitHub Personal Access Token

1. GitHub → **Settings** → **Developer settings** → **Tokens (classic)** → **Generate new token**
2. Name: `PetTron Bot Token`
3. Expiration: `No expiration`
4. Tick these scopes: ✅ `repo` ✅ `workflow` ✅ `read:discussion`
5. Copy the token (shown once only)

### Step 4 — Add GitHub Secrets

Go to: `PetTron repo → Settings → Secrets and variables → Actions`

| Secret Name | Value |
|---|---|
| `GH_PAT` | Your Personal Access Token |
| `GEMINI_API_KEY` | From Google AI Studio |
| `GROQ_API_KEY` | From GroqCloud |
| `PRIVATE_REPO_FOR_LOG` | `YOUR_USERNAME/pettron-logs` |

### Step 5 — Configure Your Target Repos

Edit `config/repos.yaml` and update the repo names to match your actual GitHub username and repos:

```yaml
repositories:
  - name: "YOUR_USERNAME/YourRepoName"
    branch: "main"
    language: "python"
    verify_cmd: "python -m compileall . -q"
    last_checked: null
```

### Step 6 — First Run

Push all files to GitHub, then:

```
PetTron repo → Actions tab → "PetTron Daily Agent" → Run workflow → Run workflow
```

Check your `pettron-logs` repo — a new Issue should appear within ~5 minutes.

---

## Running Tests Locally

```bash
pip install -r requirements.txt
pytest tests/ -v
```

---

## Troubleshooting the LLM (Gemini / Groq)

If `state/run_state.json` shows
`Opportunity Scout failed: Both Gemini and Groq failed after all retries`,
run the self-test first — it tells you in seconds whether the problem is a
key, a retired model, or a schema:

```bash
# locally
export GEMINI_API_KEY=... GROQ_API_KEY=...
python -m src.llm_client
```

Or on GitHub: **Actions → PetTron Daily Agent → Run workflow** and tick
`diagnose_llm`. The self-test runs before the agent, so the log shows exactly
which provider/model failed and with what error.

Common causes:

| Symptom in the log | Fix |
|---|---|
| `API key not valid` / `401` | Re-paste the secret in **Settings → Secrets** (stray spaces or quotes are stripped automatically now) |
| `404 NOT_FOUND` / `model not found` | The model id was retired. Handled automatically: the client lists the models your key can use and continues (see below) |
| `JSON mode is not enabled for api version v1` | Fixed — the client pins `v1beta`, which is the only version that serves structured output |
| `400 INVALID_ARGUMENT` | Schema mismatch: pass `response_schema=<Pydantic class>`, never a raw `model_json_schema()` dict |
| `429 RESOURCE_EXHAUSTED` / `Quota exceeded ... limit: 20` | Free-tier daily quota for that model is gone (it resets on Google's clock, often ~12h). The client now treats quota errors as non-retryable and moves to the next model instead of sleeping. Add billing or set `GEMINI_MODEL` to a model with quota left |
| `413 Request too large` / `tokens per minute (TPM): Limit 8000` | The audit prompt outgrew Groq's free-tier limit. Now capped at 6 files × 2200 chars (`MAX_FILES_PER_ANALYSIS`, `MAX_CHARS_PER_FILE` in `src/repo_auditor.py`); raise them only if your key is on a paid tier |
| `verify_cmd fails on the unmodified repo` | The repo's `verify_cmd` is broken before any patch, so PetTron cannot judge a patch. Fix `config/repos.yaml`, or set `baseline_verify: false` for that repo to skip the check |
| `patched <file> does not parse` / `matches <file> only in the middle of a line` | The patch was refused on purpose: a `search_block` must quote whole lines, and the patched Python file must still compile. The bot asks the model once more for a correct block instead of opening a PR with broken code. |

Non-retryable errors (400/401/403, bad key, 429/quota) now fail in one attempt
instead of burning ~2 minutes of exponential backoff before the fallback is
tried. A rejected API key stops that provider at once instead of trying every
model.

### When a patch does not match the file

A model sometimes re-types the code instead of copying it, so an exact
`search_block` is not found. PetTron no longer throws the PR away immediately:

1. an indentation/whitespace-only difference is applied when exactly one region
   in the file matches (ambiguous or missing matches still fail);
2. otherwise the LLM is shown the real file once and asked to redo the patch;
3. only a second failure ends the audit, and the digest lists the repo as
   failed with the reason.

Before any patch is applied, `verify_cmd` is run on the pristine clone, so a
repo whose checks were already broken is reported as such instead of looking
like a patch the bot broke. Bytecode caches are deleted before every run: the
baseline leaves `__pycache__` behind, and `compileall` decides freshness from
the source mtime in whole seconds, so a patch written in the same second as the
baseline was never recompiled and a broken file "passed".

`verify_cmd` is the only behavioural gate, so a default of
`python -m compileall . -q` proves the patch parses and nothing more. Give a
repo a real command in `config/repos.yaml` (`verify_cmd: "pytest -q"`) if you
want the bot's PRs held to the repo's own tests. A repo whose own checks are red
is skipped with that reason every run until they are green — that is the gate
working, not a PetTron failure.

### A failed audit no longer looks like a clean day

When the LLM could not analyse a repo, `repo_auditor` used to record it as
"no issue found", so the digest said *"Repos audited (no issues found)"* while
nothing had been audited at all. Failed audits are now listed under
**Repos that could NOT be audited** in Part A and repeated in the errors
section, and the rotation still moves on to the next repo.

### Editing the workflow file

`.github/workflows/daily_agent.yml` can only be pushed by a token that has the
`workflow` scope, which a normal `repo`-scoped token does not. The canonical
copy lives at `docs/daily_agent.workflow.yml`: edit it there, then open the live
workflow in GitHub and paste the file in (or push it with a `workflow`-scoped
token). Keep the two identical — the state-commit step at the end of the file
rebases before pushing, which is what stops a run from failing with
`! [rejected] main -> main (non-fast-forward)` after anyone has pushed during
the run.

### Model ids are preferences, not requirements

Google and Groq retire model ids without notice (`gemini-2.0-flash` and
`llama-3.1-8b-instant` are already gone). The first time a configured model
answers `404`, the client calls `models.list()`, keeps the chat-capable Gemini
models (embeddings, image, TTS and similar are filtered out) and retries with
those. Nothing has to be edited for a retired model, and discovery costs one
extra request per run at most.

To pin models yourself, set any of these — comma-separated for the lists:

| Variable | Default |
|---|---|
| `GEMINI_MODEL` | `gemini-2.5-flash` |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.8-flash,gemini-flash-latest` |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` |
| `GROQ_FALLBACK_MODELS` | `llama-3.1-8b-instant,openai/gpt-oss-20b` |
| `GEMINI_API_VERSION` | `v1beta` (do not change: `v1` refuses JSON mode) |

Blank values are ignored, so an unset GitHub Actions `vars` entry is safe.

---

## Free Tier Limits (why this stays free forever)

| Resource | Limit | PetTron's daily usage |
|---|---|---|
| GitHub Actions (public repo) | ♾️ Unlimited | ~3-5 minutes/day |
| Gemini 2.0 Flash | 1,500 req/day, 1M TPM | ~4 calls/day |
| Groq Llama 3.1 8B | 14,400 req/day | Fallback only |
| GitHub Search API | 30 req/min | ~10 calls/day |

---

## Daily behaviour

- Runs **once a day** (cron `0 6 * * *` UTC) plus manual dispatch.
- Part A picks **1–3 repos at random** from all eligible public repos (config + discovered), excluding the two live repos above. It keeps trying fresh repos until at least one PR is **merged** that day when possible.
- If a repo has no bug/feature worth fixing, PetTron falls back to **one small GUI line change or a README improvement** instead of doing nothing.
- Part B picks **2–3 small, new threads** (≤5 comments) and posts a helpful comment as Junaid's assistant; the digest in `pettron-logs` lists every PR merged and every comment posted.

## Safety Rules

- ✅ Auto-merges **only** PRs whose patch passed the repo's own verify_cmd on the unmodified baseline check
- ✅ Auto-posts **one** helpful comment per small thread — never twice on the same thread (posted URLs persist in `run_state.json`, and the bot's own earlier comments are checked too)
- 🚫 **Never touches** `juni2003/NexusAI-Fashion-Assistant` or `juni2003/Junaid-Portfolio` (enforced in code: `NEVER_TOUCH_REPOS` in `src/schemas.py`, checked by the auditor, verifier and PR manager)
- 🚫 **Never** touches `.github/workflows/` or `.env` files
- ✅ All patches verified by running the actual test/lint command before a PR is opened
- ✅ Self-correction loop: if a patch breaks tests, the LLM gets one chance to fix it; if it fails again, no PR is opened

---

## Project Structure

```
PetTron/
├── .github/workflows/daily_agent.yml   # Cron job + keep-alive commit
├── docs/daily_agent.workflow.yml       # Canonical copy of the workflow above
├── config/
│   ├── repos.yaml                      # Your target repos & verify commands
│   └── profile.json                    # Your skills, projects, pricing
├── src/
│   ├── main.py                         # Orchestrator entry point
│   ├── llm_client.py                   # Gemini + Groq with fallback
│   ├── schemas.py                      # Pydantic data models
│   ├── repo_auditor.py                 # Repo rotation + file fetching + LLM analysis
│   ├── verifier.py                     # Safe patching + verification gate
│   ├── pr_manager.py                   # Branch + commit + PR creation
│   ├── opportunity_scout.py            # GitHub Search + LLM ranking + reply drafts
│   └── notifier.py                     # Daily digest GitHub Issue
├── state/run_state.json                # Rotation state (auto-updated daily)
├── tests/test_patcher.py               # Unit tests for patching logic
├── tests/test_llm.py                   # LLM client: schema, fallback, retries, live self-test
├── tests/test_verifier.py              # Forbidden paths, secret redaction, patching
├── tests/test_opportunity_scout.py     # Search filters, dedupe, Discussions, prompts
├── tests/test_notifier.py              # Digest formatting + one-issue-per-day
└── requirements.txt
```

---

*Built with ❤️ by Junaid Mohi-Ud-Din*
