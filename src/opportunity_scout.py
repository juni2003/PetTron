"""
opportunity_scout.py — PetTron Part B: Community Helper
==========================================================
Responsible for:
  1. Querying the GitHub Search API with 5 targeted issue queries plus one
     GraphQL query for Discussions, to find open freelance / help-wanted /
     bounty / agentic-AI posts.
  2. Filtering raw results (remove stale, closed, locked, or spammy threads).
  3. Deduplicating across queries.
  4. Passing the top 10 results + the user's profile.json to the LLM.
  5. Getting back an OpportunityReport with the top 3 ranked + drafted replies.

GitHub Search API limit (authenticated): 30 requests/minute.
With 5 queries + small sleep buffers, we stay well within limits.
"""

import json
import logging
import re
import time
from pathlib import Path

import requests
from github import Github

from src.llm_client import LLMClient
from src.schemas import OpportunityReport

logger = logging.getLogger(__name__)

# ── Search configuration ──────────────────────────────────────────────────────

# Issues created within the last N days
SEARCH_WINDOW_DAYS = 7

# Only small threads: a crowded thread is neither helped nor read.
MAX_COMMENTS = 5

# Max *issue* results to collect before passing to LLM for ranking
MAX_RAW_RESULTS = 10

# Discussions get their own budget on top of the issues, so a full issue pool
# can no longer push every discussion out of the ranking.
MAX_DISCUSSION_RESULTS = 4

# Candidates handed to the ranking LLM (issues + discussions).
MAX_RANKED_CANDIDATES = 14

# Courtesy sleep between GitHub Search API calls (in seconds)
SEARCH_SLEEP_SECS = 3

SEARCH_QUERIES = [
    # Format: q=<search_terms> type:issue state:open created:>YYYY-MM-DD
    'label:"help wanted" (FastAPI OR LangGraph OR RAG OR "agentic AI") language:Python type:issue state:open',
    '"looking for developer" (FastAPI OR Next.js OR Python) type:issue state:open',
    '"bounty" (Python OR FastAPI OR LLM OR RAG) type:issue state:open',
    '"freelance" (React OR Next.js OR FastAPI OR "full stack") type:issue state:open',
    '"hiring" (AI OR LLM OR "machine learning" OR Python) type:issue state:open',
]

# GitHub Discussions are only reachable through GraphQL (no REST search).
DISCUSSION_SEARCH_QUERY = """
query($q: String!) {
  search(query: $q, type: DISCUSSION, first: 10) {
    nodes {
      ... on Discussion {
        title
        url
        createdAt
        body
        comments { totalCount }
        repository { nameWithOwner }
        labels(first: 5) { nodes { name } }
      }
    }
  }
}
"""


class OpportunityScout:
    """
    Runs Part B of PetTron: searching GitHub for freelance opportunities
    and generating tailored reply drafts.

    Usage (from main.py):
        scout = OpportunityScout(gh_client, llm_client, profile_path)
        report: OpportunityReport = scout.run()
    """

    FOOTER = ("\n\n— I'm Junaid's personal AI assistant working on GitHub. "
              "If you'd like Junaid to work on this, you can reach him at juni.xatti@gmail.com.")
    URL_RE = re.compile(r"github\.com/([^/]+)/([^/]+)/(issues|discussions)/(\d+)")

    def __init__(self, gh: Github, llm: LLMClient, profile_path: Path,
                 commented_urls: set[str] | None = None) -> None:
        self.gh = gh
        self.llm = llm
        self.profile = self._load_profile(profile_path)
        self._session = self._make_session()
        # URLs already commented on (persisted in run_state.json) — never twice.
        self.commented_urls: set[str] = set(commented_urls or set())
        self.posted_comments: list[str] = []

    def run(self) -> OpportunityReport:
        """
        Main entry point.
        Returns OpportunityReport with the top 3 opportunities + reply drafts.
        """
        raw_results = self._search_github()

        if not raw_results:
            logger.warning("[Scout] No opportunities found in search results.")
            return OpportunityReport(opportunities=[])

        logger.info(f"[Scout] Found {len(raw_results)} candidate issues. Sending to LLM for ranking ...")
        report: OpportunityReport = self._rank_and_draft(raw_results)
        logger.info(f"[Scout] LLM selected {len(report.opportunities)} top opportunities.")
        for opp in report.opportunities:
            self.post_comment(opp)
        if self.posted_comments:
            logger.info(f"[Scout] Posted {len(self.posted_comments)} helpful comment(s): {self.posted_comments}")
        return report

    # ── Private methods ────────────────────────────────────────────────────────

    def _load_profile(self, profile_path: Path) -> dict:
        """Load profile.json for the LLM ranking context."""
        with open(profile_path, encoding="utf-8") as f:
            return json.load(f)

    def _make_session(self) -> requests.Session:
        """Create an authenticated requests.Session for the GitHub Search API."""
        import os
        pat = os.environ.get("GH_PAT", "").strip()
        session = requests.Session()
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        # Never send "Authorization: token " (an empty token is a 401).
        if pat:
            headers["Authorization"] = f"token {pat}"
        session.headers.update(headers)
        return session

    def _search_github(self) -> list[dict]:
        """
        Run all SEARCH_QUERIES and return a deduplicated list of issue dicts.
        """
        from datetime import date, timedelta

        cutoff = (date.today() - timedelta(days=SEARCH_WINDOW_DAYS)).isoformat()
        seen_urls: set[str] = set()
        all_results: list[dict] = []

        for query in SEARCH_QUERIES:
            if len(all_results) >= MAX_RAW_RESULTS:
                break

            full_query = f"{query} created:>{cutoff}"
            logger.info(f"[Scout] Searching: {full_query[:80]}...")

            try:
                items = self._run_search_query(full_query)
                for item in items:
                    url = item.get("html_url", "")
                    if url not in seen_urls and url not in getattr(self, "commented_urls", set()) and self._passes_filter(item):
                        seen_urls.add(url)
                        all_results.append(self._extract_fields(item))
                        if len(all_results) >= MAX_RAW_RESULTS:
                            break
            except Exception as exc:
                logger.warning(f"[Scout] Search query failed: {exc}")

            time.sleep(SEARCH_SLEEP_SECS)  # Respect GitHub's rate limits

        logger.info(f"[Scout] Collected {len(all_results)} candidate issue(s) after filtering.")

        # GitHub Discussions are GraphQL-only, so they are searched separately.
        # This is additive: if it fails, issue results are still used.
        discussions = 0
        for item in self._search_discussions(cutoff):
            if discussions >= MAX_DISCUSSION_RESULTS:
                break
            if item["url"] in seen_urls or item["url"] in getattr(self, "commented_urls", set()):
                continue
            if item.get("comments", 0) > MAX_COMMENTS:  # small threads only
                continue
            seen_urls.add(item["url"])
            all_results.append(item)
            discussions += 1

        logger.info(f"[Scout] Final candidate pool: {len(all_results)} item(s).")
        return all_results

    def _search_discussions(self, cutoff: str) -> list[dict]:
        """
        Search GitHub Discussions for AI/automation hiring or help-wanted posts.

        Discussions have no REST endpoint, so this uses GraphQL. Any failure
        (missing scope, API change, network) is logged and ignored.
        """
        query = (
            '("agentic AI" OR "AI automation" OR "help wanted" OR "freelance") '
            f"created:>{cutoff}"
        )
        try:
            _, data = self.gh.requester.graphql_query(
                DISCUSSION_SEARCH_QUERY, {"q": query}
            )
        except Exception as exc:
            logger.warning(f"[Scout] Discussion search skipped: {exc}")
            return []

        # PyGithub hands back the whole GraphQL envelope ("{"data": {...}}"),
        # not the inner "data" object. Accept both so the shape can never make
        # every discussion silently disappear again.
        payload = data if isinstance(data, dict) else {}
        if isinstance(payload.get("data"), dict):
            payload = payload["data"]
        nodes = (payload.get("search") or {}).get("nodes") or []
        results: list[dict] = []
        for node in nodes:
            if not isinstance(node, dict) or not node.get("url"):
                continue
            results.append({
                "kind":       "discussion",
                "url":        node["url"],
                "title":      node.get("title", ""),
                "repo":       (node.get("repository") or {}).get("nameWithOwner", ""),
                "body":       (node.get("body") or "")[:800],
                "comments":   (node.get("comments") or {}).get("totalCount", 0),
                "created_at": node.get("createdAt", ""),
                "labels":     [
                    l.get("name", "")
                    for l in ((node.get("labels") or {}).get("nodes") or [])
                    if isinstance(l, dict)
                ],
            })

        logger.info(f"[Scout] Discussion search returned {len(results)} candidate(s).")
        return results

    def _run_search_query(self, query: str) -> list[dict]:
        """Execute one GitHub Search API request, retrying once on rate limit."""
        for attempt in (1, 2):
            response = self._session.get(
                "https://api.github.com/search/issues",
                params={"q": query, "sort": "created", "order": "desc", "per_page": 10},
                timeout=15,
            )
            if response.status_code == 403 and attempt == 1:
                logger.warning("[Scout] GitHub Search API rate limit hit. Sleeping 60s ...")
                time.sleep(60)
                continue
            response.raise_for_status()
            return response.json().get("items", [])
        return []

    @staticmethod
    def _passes_filter(item: dict) -> bool:
        """Return True if this issue passes our quality filters."""
        # Skip closed or locked issues
        if item.get("state") != "open":
            return False
        if item.get("locked"):
            return False

        # Skip overpopulated threads (too competitive)
        if item.get("comments", 0) > MAX_COMMENTS:
            return False

        # Skip pull requests (the Search API sometimes returns PRs too)
        if "pull_request" in item:
            return False

        return True

    @staticmethod
    def _extract_fields(item: dict) -> dict:
        """Extract only the fields we need from a raw GitHub API item."""
        return {
            "url":        item.get("html_url", ""),
            "title":      item.get("title", ""),
            "repo":       item.get("repository_url", "").replace(
                "https://api.github.com/repos/", ""
            ),
            "body":       (item.get("body") or "")[:800],   # Truncate long descriptions
            "comments":   item.get("comments", 0),
            "created_at": item.get("created_at", ""),
            "labels":     [l.get("name", "") for l in item.get("labels", []) if isinstance(l, dict)],
        }

    # ── Posting: helpful comment, once per thread, never twice ─────────────

    def _bot_login(self) -> str | None:
        try:
            return self.gh.get_user().login
        except Exception:
            return None

    def post_comment(self, opp) -> bool:
        """Post the drafted helpful comment unless we already commented there."""
        url = opp.issue_url
        commented = getattr(self, "commented_urls", None)
        if commented is None:
            commented = self.commented_urls = set()
        if url in commented:
            logger.info(f"[Scout] Already commented on {url} — skipping.")
            return False
        body = (opp.reply_draft or "").strip()
        if not body:
            return False
        if "juni.xatti@gmail.com" not in body:
            body += self.FOOTER
        match = self.URL_RE.search(url)
        if not match:
            return False
        owner, repo_name, kind, number = match.group(1), match.group(2), match.group(3), int(match.group(4))
        try:
            if kind.startswith("discussion"):
                posted = self._post_discussion_comment(owner, repo_name, number, body)
            else:
                posted = self._post_issue_comment(owner, repo_name, number, body)
        except Exception as exc:
            logger.warning(f"[Scout] Could not comment on {url}: {exc}")
            return False
        if posted:
            commented.add(url)
            if not hasattr(self, "posted_comments"):
                self.posted_comments = []
            self.posted_comments.append(url)
        return posted

    def _post_issue_comment(self, owner: str, repo_name: str, number: int, body: str) -> bool:
        issue = self.gh.get_repo(f"{owner}/{repo_name}").get_issue(number)
        login = self._bot_login()
        if login:
            for comment in issue.get_comments():
                if getattr(comment.user, "login", None) == login:
                    logger.info(f"[Scout] Bot comment already present on {owner}/{repo_name}#{number}.")
                    return False
        issue.create_comment(body)
        return True

    def _post_discussion_comment(self, owner: str, repo_name: str, number: int, body: str) -> bool:
        """Comment on a Discussion via the GraphQL API (no REST endpoint exists)."""
        query = (
            "query($o:String!,$r:String!,$n:Int!){ repository(owner:$o,name:$r){ "
            "discussion(number:$n){ id comments(first:50){ nodes{ author{ login } } } } } }"
        )
        data = self._graphql(query, {"o": owner, "r": repo_name, "n": number})
        node = (((data or {}).get("repository") or {}).get("discussion") or {})
        if not node.get("id"):
            raise RuntimeError(f"discussion {owner}/{repo_name}#{number} not found")
        login = self._bot_login()
        if login:
            logins = [c.get("author", {}).get("login") for c in ((node.get("comments") or {}).get("nodes") or []) if isinstance(c, dict)]
            if login in logins:
                logger.info(f"[Scout] Bot comment already present on discussion {number}.")
                return False
        mutation = "mutation($id:ID!,$b:String!){ addDiscussionComment(input:{discussionId:$id,body:$b}){ comment{ url } } }"
        self._graphql(mutation, {"id": node["id"], "b": body})
        return True

    def _graphql(self, query: str, variables: dict) -> dict:
        """POST a GraphQL query with the scout's authenticated session."""
        resp = self._session.post(
            "https://api.github.com/graphql",
            json={"query": query, "variables": variables}, timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("errors"):
            raise RuntimeError(f"GraphQL errors: {payload['errors']}")
        return payload.get("data") or {}

    def _rank_and_draft(self, candidates: list[dict]) -> OpportunityReport:
        """
        Send the top candidates + profile to the LLM.
        Ask it to rank and return the top 3 with drafted replies.
        """
        # Truncate bodies to keep the prompt tight. Discussions used to be cut
        # off here by a fixed [:5] slice — they are appended after the issues,
        # so a full issue pool pushed every discussion out of the prompt.
        condensed_candidates = [
            {
                "kind": c.get("kind", "issue"),
                "url": c.get("url", ""),
                "title": c.get("title", ""),
                "repo": c.get("repo", ""),
                "snippet": (c.get("body") or "")[:250],
                "labels": c.get("labels", []),
            }
            for c in candidates[:MAX_RANKED_CANDIDATES]
        ]

        # Compact profile context
        condensed_profile = {
            "name": self.profile.get("personal", {}).get("name", "Junaid Mohi-Ud-Din"),
            "availability": self.profile.get("personal", {}).get("availability", ""),
            "pricing": self.profile.get("personal", {}).get("pricing", {}),
            "identity": self.profile.get("identity", ""),
            "core_skills": self.profile.get("core_stack", {}),
            "flagship_projects": [
                {
                    "name": p.get("name"),
                    "tech": p.get("tech"),
                    "highlights": p.get("highlights", [])[:2],
                }
                for p in self.profile.get("flagship_projects", [])[:4]
            ],
            "outreach_rules": self.profile.get("outreach_style", {}),
        }

        candidates_text = json.dumps(condensed_candidates, indent=2)
        profile_text = json.dumps(condensed_profile, indent=2)

        prompt = f"""You are PetTron, Junaid Mohi-Ud-Din's personal AI assistant on GitHub.

Your task: from the candidate small GitHub issues/discussions below, select the TOP 3 where a
short, genuinely helpful reply from an assistant would be welcome, and write that reply for each.
These are mostly open-source threads where someone is building a feature or stuck on a bug —
help them, do not pitch a job.

JUNAID'S PROFILE (context only, use sparingly):
{profile_text}

CANDIDATE THREADS:
{candidates_text}

RULES FOR SELECTING:
  - Prefer small, recent threads (few comments) about AI agents, automation or software features/bugs.
  - Rank by: can a concrete helpful reply actually be written > recency.
  - Skip pure hiring/spam posts with nothing to help with, and skip anything already crowded.
  - Candidates have a "kind": "issue" or "discussion". If a relevant discussion is in the
    list, it MUST be one of the top 3.

RULES FOR THE REPLY (this will be posted publicly as Junaid's assistant):
  - 2-4 short paragraphs, friendly and specific. Reference their actual problem/feature.
  - If they are adding a feature, suggest a concrete way to do it ("you could add X by ...").
  - If they are fixing a bug, suggest a concrete thing to try ("have you tried ...?").
  - Mention at most ONE of Junaid's real projects/metrics, only if directly relevant.
  - Do NOT mention pricing, availability or freelance rates. Do NOT start with "I am a developer looking for work."
  - End with exactly these two sentences:
    "I'm Junaid's personal AI assistant working on GitHub. If you'd like Junaid to work on this, you can reach him at juni.xatti@gmail.com."
"""
        report = self.llm.call(prompt, OpportunityReport)
        if report.opportunities or not condensed_candidates:
            return report

        # An empty list is almost never a real answer: the model was handed
        # candidates and told to return fewer only when fewer are relevant, and
        # it reads that as permission to return none (gpt-oss does this).
        logger.warning(
            "[Scout] LLM returned no opportunities from %d candidate(s) — asking once more.",
            len(condensed_candidates),
        )
        retry_prompt = (
            prompt
            + "\n\nYou returned an empty list. That is not acceptable: rank the "
            "candidates above and return the best 1-3 with reply drafts. Pick the "
            "closest matches even if the fit is only moderate.\n"
        )
        return self.llm.call(retry_prompt, OpportunityReport)

