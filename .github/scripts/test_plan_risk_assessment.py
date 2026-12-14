"""Tests for plan_risk_assessment.py. Run with: python -m unittest discover -s .github/scripts -p 'test_*.py'"""

import json
import os
import subprocess
import tempfile
import unittest
from collections.abc import Callable
from unittest import mock

import plan_risk_assessment as plan
from post_risk_assessment import FAILED_TITLE

OK, FAILED, NEW, OTHER, ADMIN = 'a' * 40, 'b' * 40, 'c' * 40, 'd' * 40, 'e' * 40


def fake_gh(pulls: str, titles: dict[str, list[str]], permissions: dict[str, str] | None = None) -> Callable[..., str]:
    """gh that lists pulls, the titles of the check runs on each commit, and users' permissions."""

    def gh(*args: str) -> str:
        path = args[1] if args[1].startswith('repos/') else args[2]
        if path.startswith('repos/o/r/pulls?'):
            return pulls
        if path.startswith('repos/o/r/collaborators/'):
            login = path.split('/')[4]
            if login not in (permissions or {}):
                raise subprocess.CalledProcessError(1, 'gh')
            return (permissions or {})[login] + '\n'
        return '\n'.join(titles.get(path.split('/')[4], []))

    return gh


class AssessmentTest(unittest.TestCase):
    def assessment(self, *titles: str) -> bool | None:
        with mock.patch.object(plan, 'gh', fake_gh('', {OK: list(titles)})):
            return plan.assessment('o/r', OK)

    def test_states(self) -> None:
        self.assertIsNone(self.assessment())
        self.assertFalse(self.assessment('2 humans required'))
        self.assertTrue(self.assessment(FAILED_TITLE))

    def test_a_verdict_clears_a_failure_of_the_same_commit(self) -> None:
        self.assertFalse(self.assessment(FAILED_TITLE, '1 human is enough'))


class ScheduledPrsTest(unittest.TestCase):
    def scheduled(self, retry_failed: bool) -> list[int]:
        pulls = (
            f'1\tme\tme/r\t{OK}\n'
            f'2\tclaude[bot]\to/r\t{FAILED}\n'
            f'3\tme\tme/r\t{NEW}\n'
            f'4\treader\treader/r\t{OTHER}\n'
            f'5\toutsider\toutsider/r\t{OTHER}\n'
            f'6\tadmin\tadmin/r\t{ADMIN}\n'
        )
        titles = {OK: ['2 humans required'], FAILED: [FAILED_TITLE]}
        permissions = {'me': 'write', 'admin': 'admin', 'reader': 'read'}
        with mock.patch.object(plan, 'gh', fake_gh(pulls, titles, permissions)), mock.patch('builtins.print'):
            return plan.scheduled_prs('o/r', retry_failed=retry_failed)

    def test_skips_assessed_failed_and_read_only_authors(self) -> None:
        self.assertEqual(self.scheduled(retry_failed=False), [3, 6])

    def test_retry_failed_adds_failed_heads(self) -> None:
        self.assertEqual(self.scheduled(retry_failed=True), [2, 3, 6])


class DispatchedPrsTest(unittest.TestCase):
    def test_lists_several_prs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            event_path = os.path.join(tmp, 'event.json')
            with open(event_path, 'w', encoding='utf-8') as f:
                json.dump({'inputs': {'pr': ' 2122 2097,2105 ', 'retry_failed': 'false'}}, f)
            with mock.patch.dict(os.environ, {'GITHUB_EVENT_PATH': event_path}):
                self.assertEqual(plan.dispatched_prs('o/r'), [2122, 2097, 2105])


if __name__ == '__main__':
    unittest.main()
