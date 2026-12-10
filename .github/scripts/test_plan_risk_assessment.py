"""Tests for plan_risk_assessment.py. Run with: python -m unittest discover -s .github/scripts -p 'test_*.py'"""

import json
import os
import tempfile
import unittest
from collections.abc import Callable
from unittest import mock

import plan_risk_assessment as plan
from post_risk_assessment import MARKER, with_assessed_sha

OK, FAILED, NEW, OTHER = 'a' * 40, 'b' * 40, 'c' * 40, 'd' * 40


def comment(sha: str, failed: bool = False) -> str:
    return with_assessed_sha(f'{MARKER}\n## Risk assessment', sha, failed=failed)


def fake_gh(pulls: str, comments: dict[int, str]) -> Callable[..., str]:
    def gh(*args: str) -> str:
        path = args[2]
        if path.startswith('repos/o/r/pulls?'):
            return pulls
        return comments.get(int(path.split('/')[4]), '')

    return gh


class AssessedShasTest(unittest.TestCase):
    def assessed(self, *bodies: str) -> dict[str, bool]:
        with mock.patch.object(plan, 'gh', fake_gh('', {1: '\n'.join(bodies)})):
            return plan.assessed_shas('o/r', 1)

    def test_flags(self) -> None:
        self.assertEqual(self.assessed(comment(OK), comment(FAILED, failed=True)), {OK: False, FAILED: True})

    def test_success_clears_a_failure_of_the_same_commit(self) -> None:
        self.assertEqual(self.assessed(comment(OK, failed=True), comment(OK)), {OK: False})


class ScheduledPrsTest(unittest.TestCase):
    def scheduled(self, retry_failed: bool) -> list[int]:
        pulls = f'1\tme\t{OK}\n2\tme\t{FAILED}\n3\tme\t{NEW}\n4\tsomeone\t{OTHER}\n'
        comments = {1: comment(OK), 2: comment(FAILED, failed=True)}
        with mock.patch.object(plan, 'gh', fake_gh(pulls, comments)), mock.patch('builtins.print'):
            return plan.scheduled_prs('o/r', {'me'}, retry_failed=retry_failed)

    def test_skips_assessed_and_failed_heads(self) -> None:
        self.assertEqual(self.scheduled(retry_failed=False), [3])

    def test_retry_failed_adds_failed_heads(self) -> None:
        self.assertEqual(self.scheduled(retry_failed=True), [2, 3])


class DispatchedPrsTest(unittest.TestCase):
    def test_lists_several_prs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            event_path = os.path.join(tmp, 'event.json')
            with open(event_path, 'w', encoding='utf-8') as f:
                json.dump({'inputs': {'pr': ' 2122 2097,2105 ', 'retry_failed': 'false'}}, f)
            with mock.patch.dict(os.environ, {'GITHUB_EVENT_PATH': event_path}):
                self.assertEqual(plan.dispatched_prs('o/r', {'me'}), [2122, 2097, 2105])


if __name__ == '__main__':
    unittest.main()
