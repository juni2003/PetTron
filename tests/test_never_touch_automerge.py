import types
import unittest
from pathlib import Path
from unittest import mock

from src.opportunity_scout import OpportunityScout
from src.pr_manager import PRManager
from src.repo_auditor import RepoAuditor
from src.schemas import NEVER_TOUCH_REPOS, OpportunityDraft, PRRecord
from src.verifier import Verifier


def bare_auditor(repos):
    aud = object.__new__(RepoAuditor)
    aud.repos_config = {"repositories": repos, "excluded_repos": []}
    aud._discovered = None
    return aud


class TestNeverTouch(unittest.TestCase):
    def test_live_repos_are_never_touch(self):
        self.assertIn("juni2003/nexusai-fashion-assistant", NEVER_TOUCH_REPOS)
        self.assertIn("juni2003/junaid-portfolio", NEVER_TOUCH_REPOS)

    def test_eligible_repos_exclude_never_touch(self):
        aud = bare_auditor([
            {"name": "juni2003/NexusAI-Fashion-Assistant"},
            {"name": "juni2003/Junaid-Portfolio"},
            {"name": "juni2003/CrawlX-Data-Scrapping-Project"},
        ])
        names = [r["name"] for r in aud._eligible_repos()]
        self.assertEqual(names, ["juni2003/CrawlX-Data-Scrapping-Project"])

    def test_pr_manager_refuses_never_touch(self):
        gh = mock.Mock()
        mgr = PRManager(gh)
        analysis = mock.Mock(target_file="README.md", new_files=[], pr_title="x",
                             category="improvement", severity="low")
        with self.assertRaises(RuntimeError):
            mgr.create_pr("juni2003/Junaid-Portfolio", "bot/x", analysis, "hi")
        gh.get_repo.assert_not_called()

    def test_docs_patch_allowed_by_low_value_gate(self):
        Verifier._reject_low_value_patch(Path("README.md"), "# old", "# New heading\nMore docs.")


class TestAutoMerge(unittest.TestCase):
    def test_merge_pr_reports_merged(self):
        pr = mock.Mock()
        pr.merge.return_value = types.SimpleNamespace(merged=True)
        merged, at = PRManager._merge_pr(pr)
        self.assertTrue(merged)
        self.assertIsNotNone(at)

    def test_merge_failure_leaves_pr_open(self):
        pr = mock.Mock()
        pr.merge.side_effect = RuntimeError("protected branch")
        merged, at = PRManager._merge_pr(pr)
        self.assertFalse(merged)
        self.assertIsNone(at)


class TestScoutPosting(unittest.TestCase):
    def _scout(self, commented=()):
        scout = object.__new__(OpportunityScout)
        scout.commented_urls = set(commented)
        scout.posted_comments = []
        scout.gh = mock.Mock()
        return scout

    def _opp(self, draft="Have you tried clearing the cache?"):
        return OpportunityDraft(issue_url="https://github.com/o/r/issues/7",
                           issue_title="cache bug", repo_name="o/r", match_score=8,
                           match_reason="small thread", reply_draft=draft)

    def test_never_comments_twice(self):
        scout = self._scout({"https://github.com/o/r/issues/7"})
        self.assertFalse(scout.post_comment(self._opp()))
        scout.gh.get_repo.assert_not_called()

    def test_posts_issue_comment_with_footer_once(self):
        scout = self._scout()
        scout._bot_login = lambda: "juni2003"
        issue = mock.Mock()
        issue.get_comments.return_value = []
        scout.gh.get_repo.return_value.get_issue.return_value = issue
        self.assertTrue(scout.post_comment(self._opp()))
        body = issue.create_comment.call_args[0][0]
        self.assertIn("Have you tried clearing the cache?", body)
        self.assertIn("juni.xatti@gmail.com", body)
        self.assertIn("https://github.com/o/r/issues/7", scout.posted_comments)
        # second attempt is refused
        self.assertFalse(scout.post_comment(self._opp()))
        self.assertEqual(issue.create_comment.call_count, 1)


class TestDigestMergedMarker(unittest.TestCase):
    def test_merged_pr_marked(self):
        from src.notifier import Notifier
        from src.schemas import OpportunityReport
        pr = PRRecord(repo="o/r", pr_url="https://github.com/o/r/pull/1", pr_title="fix",
                      category="bug", severity="low", opened_at="2026-11-15T00:00:00Z",
                      merged=True, merged_at="2026-11-15T00:01:00Z")
        body = Notifier._build_body(
            today="2026-11-15", prs_opened=[pr], repos_skipped=[], repos_no_issue=[],
            opportunity_report=OpportunityReport(opportunities=[]), run_errors=[],
            duration_secs=1, llm_used="test", posted_comments=["https://github.com/o/r/issues/7"],
        )
        self.assertIn("auto-merged", body)
        self.assertIn("✅ merged", body)
        self.assertIn("helpful comment(s) posted today", body)


if __name__ == "__main__":
    unittest.main()


def bare_scout():
    scout = object.__new__(OpportunityScout)
    scout.commented_urls = set()
    scout.posted_comments = []
    return scout


class _FakeResp:
    def __init__(self, payload): self._p = payload
    def raise_for_status(self): pass
    def json(self): return self._p


class _FakeSession:
    def __init__(self): self.calls = []
    def post(self, url, json=None, timeout=None):
        self.calls.append((url, json))
        if "addDiscussionComment" in json["query"]:
            return _FakeResp({"data": {"addDiscussionComment": {"comment": {"url": "x"}}}})
        discussion = {"id": "D_1", "comments": {"nodes": [{"author": {"login": "someone"}}]}}
        return _FakeResp({"data": {"repository": {"discussion": discussion}}})


class TestDiscussionPosting:
    def test_posts_via_graphql_and_records_url(self):
        scout = bare_scout()
        scout._session = _FakeSession()
        scout._bot_login = lambda: "juni2003"
        opp = OpportunityDraft(
            issue_url="https://github.com/o/r/discussions/9", issue_title="t",
            repo_name="o/r", match_score=8, match_reason="r",
            reply_draft="have you tried X?")
        assert scout.post_comment(opp) is True
        assert opp.issue_url in scout.posted_comments
        assert scout._session.calls[-1][1]["variables"]["b"].endswith(OpportunityScout.FOOTER.strip())
        # second time: never twice
        assert scout.post_comment(opp) is False
