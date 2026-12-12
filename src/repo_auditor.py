"""
repo_auditor.py — PetTron Part A: Repository Auditor
======================================================
Responsible for:
  1. Reading config/repos.yaml and state/run_state.json to decide WHICH
     repos to audit today (rotation-based, 1-2 per run).
  2. Skipping repos that already have an open bot/fix-* PR.
  3. Fetching source file contents from GitHub via PyGithub API
     (no local clone needed for reading — clean & fast).
  4. Filtering out noise (node_modules, binaries, lockfiles, >50KB files).
  5. Sending the filtered file content to the LLM for analysis.
  6. Returning a CodeAnalysisResult for each audited repo.
"""

import base64
import logging
import os
import random
from datetime import date, datetime
from pathlib import PurePosixPath
from typing import Optional

import yaml
from github import Github, GithubException
from github.Repository import Repository

from src.llm_client import LLMClient
from src.schemas import NEVER_TOUCH_REPOS, CodeAnalysisResult

logger = logging.getLogger(__name__)

# ── File filtering constants ──────────────────────────────────────────────────

# Directory names to skip entirely (prune the whole subtree)
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__",
    ".next", ".nuxt", "dist", "build", ".cache", "coverage",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
}

# File extensions considered binary or irrelevant
SKIP_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp",
    ".mp4", ".mp3", ".wav", ".pdf", ".zip", ".tar", ".gz",
    ".woff", ".woff2", ".ttf", ".eot",
    ".pyc", ".pyo", ".class", ".exe", ".dll", ".so",
    ".db", ".sqlite", ".sqlite3",
}

# Specific filenames to always skip
SKIP_FILENAMES = {
    "package-lock.json", "yarn.lock", "poetry.lock",
    "pnpm-lock.yaml", "Pipfile.lock", "composer.lock",
    ".DS_Store", "Thumbs.db",
}

# Source file extensions to prioritise for analysis
SOURCE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".go", ".rs", ".java", ".cpp", ".c", ".h",
    ".sh", ".yaml", ".yml", ".toml", ".env.example",
    ".md", ".txt",
}

MAX_FILE_SIZE_BYTES = 50_000   # 50 KB
MAX_FILES_PER_ANALYSIS = 6     # Max files sent to LLM in one call

# Groq's free tier allows 8000 tokens per minute; a 10 x 3000-char prompt is
# ~8.7k tokens and is refused with 413 "Request too large". 6 x 2200 chars is
# ~4k tokens and still enough context to find one real bug.
MAX_CHARS_PER_FILE = 2200      # Per-file slice included in the prompt
MAX_PROMPT_FILE_CHARS = 16_000  # Hard ceiling for all file content together


class RepoAuditor:
    """
    Orchestrates the daily repo audit cycle for Part A.

    Usage (from main.py):
        auditor = RepoAuditor(gh_client, llm_client, repos_config, run_state)
        results = auditor.run()
        # results → list of (repo_name, CodeAnalysisResult)
    """

    def __init__(
        self,
        gh: Github,
        llm: LLMClient,
        repos_config: dict,
        run_state: dict,
    ) -> None:
        self.gh = gh
        self.llm = llm
        self.repos_config = repos_config
        self.run_state = run_state
        self.skipped_repos: list[str] = []
        # repo_name -> error message, for audits that never produced a verdict.
        # Kept separate from the results so the digest can say "could not audit"
        # instead of the misleading "no issues found".
        self.failed_repos: dict[str, str] = {}
        self._files_by_repo: dict[str, dict[str, str]] = {}
        self._discovered: list[dict] | None = None

    def run(self) -> list[tuple[str, dict, CodeAnalysisResult]]:
        """
        Main entry point. Returns a list of tuples:
            (repo_name, repo_config_dict, CodeAnalysisResult)

        Only repos where result.issue_found == True are interesting —
        the caller (main.py) will pass those to verifier.py and pr_manager.py.
        """
        repos_to_audit = self._select_repos()
        results = []

        for repo_cfg in repos_to_audit:
            repo_name = repo_cfg["name"]
            logger.info(f"[Auditor] Starting audit of: {repo_name}")
            try:
                result = self._audit_repo(repo_cfg)
                results.append((repo_name, repo_cfg, result))
                # Mark this repo as checked today
                repo_cfg["last_checked"] = date.today().isoformat()
                logger.info(
                    f"[Auditor] {repo_name} → issue_found={result.issue_found}"
                    + (f", category={result.category}" if result.issue_found else "")
                )
            except Exception as exc:
                logger.error(f"[Auditor] Failed to audit {repo_name}: {exc}")
                self.failed_repos[repo_name] = str(exc) or exc.__class__.__name__
                # Advance the rotation anyway: a repo the LLM cannot audit must
                # not pin today's slot forever.
                repo_cfg["last_checked"] = date.today().isoformat()
                # Return a "no issue" result so the run continues; main.py
                # surfaces the failure from self.failed_repos.
                results.append((
                    repo_name,
                    repo_cfg,
                    CodeAnalysisResult(issue_found=False, reasoning=f"Audit error: {exc}"),
                ))

        return results

    # ── Private methods ────────────────────────────────────────────────────────

    # ── Selection: random, never-touch aware, 1-3 repos ─────────────────────

    def excluded_repos(self) -> set[str]:
        extra = self.repos_config.get("excluded_repos", []) or []
        return set(NEVER_TOUCH_REPOS) | {str(x).strip().lower() for x in extra}

    def is_never_touch(self, repo_name: str) -> bool:
        return repo_name.strip().lower() in self.excluded_repos()

    def _eligible_repos(self) -> list[dict]:
        """Config repos (with hand-set verify_cmd) + discovered public repos."""
        excluded = self.excluded_repos()
        by_name: dict[str, dict] = {}
        for cfg in self.repos_config.get("repositories", []) or []:
            name = str(cfg.get("name", "")).strip()
            if name and name.lower() not in excluded:
                by_name[name.lower()] = cfg
        if self.repos_config.get("rotation", {}).get("discover_repos", True):
            for cfg in self._discover_repos():
                by_name.setdefault(cfg["name"].lower(), cfg)
        return list(by_name.values())

    def _discover_repos(self) -> list[dict]:
        if self._discovered is not None:
            return self._discovered
        found: list[dict] = []
        excluded = self.excluded_repos()
        try:
            user = self.gh.get_user()
            for repo in user.get_repos(type="owner", visibility="public"):
                name = repo.full_name
                if name.lower() in excluded or repo.fork or repo.archived:
                    continue
                if name.rsplit("/", 1)[-1].lower() in {"pettron", "pettron-logs"}:
                    continue
                found.append({
                    "name": name,
                    "branch": repo.default_branch or "main",
                    "language": repo.language or "",
                    "verify_cmd": self._guess_verify_cmd(repo),
                    "last_checked": None,
                })
        except Exception as exc:  # mocked/odd clients in tests, rate limits…
            logger.warning(f"[Auditor] Repo discovery unavailable, using config only: {exc}")
        self._discovered = found
        logger.info(f"[Auditor] Discovered {len(found)} eligible public repo(s).")
        return found

    @staticmethod
    def _guess_verify_cmd(repo) -> str:
        """Best-effort verify command for a repo with no config entry."""
        try:
            names = {item.path for item in repo.get_git_tree(repo.default_branch, recursive=False).tree}
        except Exception:
            names = set()
        if "package.json" in names:
            return "npm install --silent && npm run build --if-present"
        return "python -m compileall . -q"

    def _select_repos(self) -> list[dict]:
        """Randomly pick 1-3 eligible repos (config min/max), never-touch excluded."""
        rot = self.repos_config.get("rotation", {}) or {}
        lo = int(rot.get("repos_per_run_min", 1))
        hi = int(rot.get("repos_per_run_max", 3))
        if "repos_per_run" in rot:  # legacy exact count still honoured as the max
            hi = max(lo, int(rot["repos_per_run"]))
        skip_if_open_pr: bool = rot.get("skip_if_open_bot_pr", True)
        pool = self._eligible_repos()
        random.shuffle(pool)
        selected: list[dict] = []
        for repo_cfg in pool:
            if len(selected) >= hi:
                break
            if skip_if_open_pr and self._has_open_bot_pr(repo_cfg["name"]):
                logger.info(f"[Auditor] Skipping {repo_cfg['name']} — open bot PR exists.")
                self.skipped_repos.append(repo_cfg["name"])
                continue
            selected.append(repo_cfg)
        if pool and hi > lo and len(pool) > lo:
            keep = random.randint(lo, min(hi, len(selected))) if len(selected) > lo else len(selected)
            selected = selected[:keep]
        logger.info(f"[Auditor] Selected {len(selected)} repo(s) for today: {[r['name'] for r in selected]}")
        return selected

    def extra_candidates(self, exclude: set[str], n: int = 1) -> list[dict]:
        """Fresh random repos not yet tried — used until today's PR quota is met."""
        pool = [c for c in self._eligible_repos() if c["name"].lower() not in exclude]
        random.shuffle(pool)
        out = []
        for cfg in pool:
            if len(out) >= n:
                break
            if self._has_open_bot_pr(cfg["name"]):
                self.skipped_repos.append(cfg["name"])
                continue
            out.append(cfg)
        return out

    def audit_one(self, repo_cfg: dict) -> CodeAnalysisResult:
        if self.is_never_touch(repo_cfg["name"]):
            raise RuntimeError(f"{repo_cfg['name']} is a never-touch repo")
        return self._audit_repo(repo_cfg)

    def fallback_improvement(self, repo_name: str) -> CodeAnalysisResult | None:
        """When no bug/feature is found, propose ONE small GUI or README change.

        Priority: a tiny UI tweak in a frontend file that was actually fetched,
        otherwise a concrete README improvement. Returns None (never invents)
        when the fetched files offer nothing safe to change.
        """
        files = self._files_by_repo.get(repo_name) or {}
        if not files:
            return None
        ui = {k: v for k, v in files.items() if k.lower().rsplit(".", 1)[-1] in {"tsx", "jsx", "ts", "js", "css", "html", "vue", "svelte"}}
        docs = {k: v for k, v in files.items() if k.lower().endswith((".md", ".markdown", ".rst"))}
        chosen = ui or docs
        kind = "GUI/UI" if ui else "README/documentation"
        if not chosen:
            return None
        blocks = "\n\n".join(f"### FILE: {path}\n{content[:2200]}" for path, content in list(chosen.items())[:3])
        prompt = (
            f"No bug worth fixing was found in {repo_name}. Propose ONE small, safe "
            f"{kind} improvement instead: add or remove/change a single line — e.g. a "
            "missing label, a clearer button text, a spacing/layout class, or in the README "
            "a missing run instruction or fixing inaccurate text. It must be real content "
            "from the files below, quoted exactly as whole lines.\n"
            'Return category="improvement", issue_found=true, target_file, the exact '
            "search_block (whole lines) and replace_block, a pr_title starting with "
            '"improvement:" and reasoning. If nothing safe can be changed, return '
            "issue_found=false.\n\n" + blocks
        )
        try:
            result: CodeAnalysisResult = self.llm.call(prompt, CodeAnalysisResult)
        except Exception as exc:
            logger.warning(f"[Auditor] Fallback improvement failed for {repo_name}: {exc}")
            return None
        if result and result.issue_found and result.target_file and result.search_block and result.replace_block:
            if result.category not in {"improvement", "bug", "error_handling", "performance", "security"}:
                result.category = "improvement"
            return result
        return None

    def _has_open_bot_pr(self, repo_name: str) -> bool:
        """Return True if the repo already has an open PR from this bot."""
        try:
            repo: Repository = self.gh.get_repo(repo_name)
            open_prs = repo.get_pulls(state="open")
            for pr in open_prs:
                if pr.head.ref.startswith("bot/fix-"):
                    logger.info(f"[Auditor] Found open bot PR in {repo_name}: #{pr.number}")
                    return True
        except GithubException as exc:
            logger.warning(f"[Auditor] Could not check PRs for {repo_name}: {exc}")
        return False

    def _audit_repo(self, repo_cfg: dict) -> CodeAnalysisResult:
        """Fetch files, filter them, build a prompt, and call the LLM."""
        repo_name = repo_cfg["name"]
        branch = repo_cfg.get("branch", "main")

        repo: Repository = self.gh.get_repo(repo_name)
        files_content = self._fetch_source_files(repo, branch)
        self._files_by_repo[repo_name] = files_content

        if not files_content:
            logger.warning(f"[Auditor] No source files found in {repo_name}.")
            return CodeAnalysisResult(
                issue_found=False,
                reasoning="No suitable source files found after filtering.",
            )

        prompt = self._build_analysis_prompt(repo_name, files_content)
        result: CodeAnalysisResult = self.llm.call(prompt, CodeAnalysisResult)
        return result

    def _fetch_source_files(
        self, repo: Repository, branch: str
    ) -> dict[str, str]:
        """
        Walk the repo tree via GitHub API and return a dict of
        {relative_path: file_content} for files that pass all filters.

        Caps at MAX_FILES_PER_ANALYSIS to stay within LLM token limits.
        """
        try:
            branch_ref = repo.get_branch(branch)
            tree = repo.get_git_tree(sha=branch_ref.commit.sha, recursive=True).tree
        except GithubException as exc:
            raise RuntimeError(f"Could not read repo tree for branch '{branch}': {exc}") from exc

        files_content: dict[str, str] = {}

        def _priority(item):
            path = item.path.lower()
            if path.endswith(("readme.md", "readme.rst")):
                return 0
            if path.rsplit(".", 1)[-1] in {"tsx", "jsx", "css", "html", "vue", "svelte", "ts", "js"}:
                return 1
            return 2

        for item in sorted(tree, key=_priority):
            if item.type != "blob":
                continue
            path = item.path

            # ── Filter checks ───────────────────────────────────────────
            if self._should_skip_path(path):
                continue
            if item.size and item.size > MAX_FILE_SIZE_BYTES:
                logger.debug(f"[Filter] Skipping large file: {path} ({item.size} bytes)")
                continue
            if len(files_content) >= MAX_FILES_PER_ANALYSIS:
                break

            # ── Fetch content ────────────────────────────────────────────
            try:
                file_obj = repo.get_contents(path, ref=branch)
                # GitHub API returns base64-encoded content
                content = base64.b64decode(file_obj.content).decode("utf-8", errors="replace")

                # Binary file check: look for null bytes
                if "\x00" in content[:1024]:
                    logger.debug(f"[Filter] Skipping binary file: {path}")
                    continue

                files_content[path] = content
            except Exception as exc:
                logger.debug(f"[Filter] Could not read {path}: {exc}")
                continue

        logger.info(f"[Auditor] Collected {len(files_content)} file(s) for analysis.")
        return files_content

    @staticmethod
    def _should_skip_path(path: str) -> bool:
        """Return True if this file path should be excluded from analysis."""
        parts = PurePosixPath(path).parts

        # Skip if any path component is a blacklisted directory
        for part in parts[:-1]:  # All except the filename itself
            if part in SKIP_DIRS:
                return True

        filename = parts[-1]
        suffix = PurePosixPath(filename).suffix.lower()

        if filename in SKIP_FILENAMES:
            return True
        if suffix in SKIP_EXTENSIONS:
            return True
        # Only analyse known source file types
        if suffix and suffix not in SOURCE_EXTENSIONS:
            return True

        return False

    @staticmethod
    def _build_analysis_prompt(repo_name: str, files: dict[str, str]) -> str:
        """
        Build the full prompt sent to the LLM for code analysis.
        """
        files_section = ""
        budget = MAX_PROMPT_FILE_CHARS
        for path, content in list(files.items())[:MAX_FILES_PER_ANALYSIS]:
            if budget <= 0:
                break
            snippet = content[: min(MAX_CHARS_PER_FILE, budget)]
            budget -= len(snippet)
            files_section += f"\n\n### FILE: {path}\n```\n{snippet}\n```"

        return f"""You are PetTron, an expert code review AI agent. Your task is to audit
the following source files from the GitHub repository "{repo_name}" and identify
ONE high-value, clearly fixable issue.

FOCUS ON finding real issues in this priority order:
  1. SECURITY: SQL injection, hardcoded secrets, unsafe deserialization, missing auth checks
  2. BUG: Logic errors, unhandled exceptions, off-by-one errors, wrong return values
  3. ERROR_HANDLING: Missing try/except blocks around I/O, network, or file operations
  4. PERFORMANCE: Obvious N+1 queries, unnecessary re-computation inside loops

RULES:
  - Only report issue_found=true if you find a REAL, specific, fixable issue.
  - Do NOT report style nits, missing docstrings, or personal preference changes.
  - The patch MUST change behaviour: control flow, exception handling, a condition,
    a return value or an API call. Rewording a docstring, comment or user-facing
    message is NOT a fix and will be rejected.
  - Never use JavaScript literals in Python: write True / False / None.
  - Keep the app working: a patch must not disable or lock down an existing
    route, and when it reads a new setting from the environment the app must
    still run with that variable unset (a missing API_KEY must not 401 every
    request). Only the repo's own verify_cmd checks the patch, so a change no
    test can exercise belongs in the PR description, not in the code.
  - The search_block must be an EXACT copy of the lines you want to replace
    (copy-paste from the file content above, preserve indentation exactly).
  - The replace_block must be a complete, correct drop-in replacement.
  - If you find nothing meaningful, return issue_found=false.
  - pr_description must use Markdown with sections:
    ## 🔍 What Was Found
    ## 🛠️ What Was Changed
    ## ✅ Why This Fix Is Safe

SOURCE FILES TO REVIEW:
{files_section}
"""

