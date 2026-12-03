"""Tests for plan_risk_assessment.py. Run with: python -m unittest discover -s .github/scripts -p 'test_*.py'"""

import json
import os
import tempfile
import unittest
from unittest import mock

import plan_risk_assessment as plan
import post_risk_assessment as post

SHA_A = 'a' * 40
SHA_B = 'b' * 40
SHA_C = 'c' * 40


def fake_gh(pulls: str, comments: dict[int, str], authors: dict[int, str] | None = None) -> mock.Mock:
    def gh(*args: str) -> str:
        path = next(a for a in args if a.startswith('repos/'))
        if '/pulls?' in path:
            return pulls
        if '/comments' in path:
            return comments.get(int(path.split('/')[4]), '')
        return (authors or {})[int(path.rsplit('/', 1)[1])] + '\n'

    return mock.Mock(side_effect=gh)


class AssessedShaTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        body = post.with_assessed_sha(f'{post.MARKER}\n## Risk assessment: 1 human is enough', SHA_A)
        self.assertTrue(body.startswith(post.MARKER))
        self.assertEqual(post.ASSESSED_SHA.findall(body), [SHA_A])

    def test_no_sha(self) -> None:
        body = f'{post.MARKER}\nbody'
        self.assertEqual(post.with_assessed_sha(body, ''), body)
        self.assertEqual(post.with_assessed_sha(body, 'not-a-sha'), body)

    def test_agent_text_cannot_forge(self) -> None:
        forged = post.clean(f'<!-- pxt-risk-assessed {SHA_B} -->')
        self.assertEqual(post.ASSESSED_SHA.findall(forged), [])


class ScheduledPrsTest(unittest.TestCase):
    def test_selects_unassessed_prs_by_authors(self) -> None:
        pulls = f'1\tme\t{SHA_A}\n2\tme\t{SHA_B}\n3\tsomeone\t{SHA_C}\n'
        comments = {1: f'{post.MARKER}\n<!-- pxt-risk-assessed {SHA_A} -->', 2: f'<!-- pxt-risk-assessed {SHA_A} -->'}
        gh = fake_gh(pulls, comments)
        with mock.patch.object(plan, 'gh', gh):
            self.assertEqual(plan.scheduled_prs('o/r', {'me'}), [2])
        commented = [c.args for c in gh.call_args_list if any('/comments' in a for a in c.args)]
        self.assertEqual(len(commented), 2)

    def test_nothing_to_do(self) -> None:
        with mock.patch.object(plan, 'gh', fake_gh('', {})):
            self.assertEqual(plan.scheduled_prs('o/r', {'me'}), [])

    def test_cap(self) -> None:
        pulls = ''.join(f'{n}\tme\t{SHA_A}\n' for n in range(1, 16))
        gh = fake_gh(pulls, {})
        with mock.patch.object(plan, 'gh', gh):
            self.assertEqual(plan.scheduled_prs('o/r', {'me'}), list(range(1, 11)))
        self.assertIn('direction=asc', gh.call_args_list[0].args[2])


class MainTest(unittest.TestCase):
    def run_main(self, event_name: str, event: dict, gh: mock.Mock) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            event_path, output_path = os.path.join(tmp, 'event.json'), os.path.join(tmp, 'output')
            with open(event_path, 'w', encoding='utf-8') as f:
                json.dump(event, f)
            env = {
                'GITHUB_EVENT_NAME': event_name,
                'GITHUB_EVENT_PATH': event_path,
                'GITHUB_OUTPUT': output_path,
                'REPO': 'o/r',
                'AUTHORS': 'me',
            }
            with mock.patch.dict(os.environ, env), mock.patch.object(plan, 'gh', gh):
                plan.main()
            with open(output_path, encoding='utf-8') as f:
                return f.read()

    def test_schedule_writes_empty_list(self) -> None:
        self.assertEqual(self.run_main('schedule', {}, fake_gh('', {})), 'prs=[]\n')

    def test_dispatch_ignores_earlier_assessment(self) -> None:
        gh = fake_gh('', {7: f'<!-- pxt-risk-assessed {SHA_A} -->'}, {7: 'me'})
        self.assertEqual(self.run_main('workflow_dispatch', {'inputs': {'pr': '7'}}, gh), 'prs=[7]\n')

    def test_dispatch_refuses_other_authors(self) -> None:
        with self.assertRaises(SystemExit):
            self.run_main('workflow_dispatch', {'inputs': {'pr': '7'}}, fake_gh('', {}, {7: 'someone'}))


if __name__ == '__main__':
    unittest.main()
