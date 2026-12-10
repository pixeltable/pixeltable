"""Tests for post_risk_assessment.py. Run with: python -m unittest discover -s .github/scripts -p 'test_*.py'"""

import os
import pathlib
import re
import tempfile
import unittest
from unittest import mock

import post_risk_assessment as post

REGISTER = pathlib.Path(__file__).resolve().parents[2] / 'docs' / 'design' / 'critical-components.md'


class RegisterAnchorsTest(unittest.TestCase):
    def test_every_invariant_heading_has_its_anchor(self) -> None:
        headings = re.findall(r'^### (.*)$', REGISTER.read_text(encoding='utf-8'), re.M)
        self.assertTrue(headings)
        for heading in headings:
            with self.subTest(heading=heading):
                m = re.fullmatch(r'<a id="([a-z_]+-\d+)"></a>([A-Z_]+-\d+): .+', heading)
                assert m is not None
                self.assertEqual(m[1], m[2].lower())
                self.assertRegex(m[2], post.INVARIANT_ID)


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
