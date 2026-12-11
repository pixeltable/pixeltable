"""Tests for post_risk_assessment.py. Run with: python -m unittest discover -s .github/scripts -p 'test_*.py'"""

import os
import tempfile
import unittest
from unittest import mock

import post_risk_assessment as post


class InvariantLinkTest(unittest.TestCase):
    def test_links_ids_only(self) -> None:
        url = 'https://github.com/o/r/blob/HEAD/docs/design/critical-components.md'
        self.assertEqual(post.invariant_link('CATALOG-2', 'o/r'), f'[CATALOG-2]({url}#catalog-2)')
        self.assertEqual(post.invariant_link('UNREGISTERED', 'o/r'), 'UNREGISTERED')
        self.assertEqual(post.invariant_link('CATALOG-2](x)', 'o/r'), 'CATALOG-2\\](x)')


class DryRunTest(unittest.TestCase):
    def test_writes_the_summary_and_posts_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = os.path.join(tmp, 'summary.md')
            env = {'DRY_RUN': 'true', 'GITHUB_STEP_SUMMARY': summary}
            with mock.patch.dict(os.environ, env), mock.patch.object(post, 'gh') as gh, mock.patch('builtins.print'):
                self.assertTrue(post.upsert('o/r', '7', 'the body'))
            gh.assert_not_called()
            with open(summary, encoding='utf-8') as f:
                self.assertIn('the body', f.read())


if __name__ == '__main__':
    unittest.main()
