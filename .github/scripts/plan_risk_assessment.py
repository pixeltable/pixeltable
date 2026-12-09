"""Choose the PRs that the risk assessment workflow assesses.

On a schedule, chooses the open, non-draft PRs by an author in AUTHORS whose head commit has no assessment comment
yet, at most MAX_PRS of them, least recently updated first. On workflow_dispatch with a pr input, chooses that PR if its
author is in AUTHORS, even when its head commit was already assessed. On workflow_dispatch without one, chooses PRs as
a schedule does, and with the retry_failed input also those whose head commit has only an assessment that did not
complete. Reads GITHUB_EVENT_NAME, GITHUB_EVENT_PATH, GITHUB_OUTPUT, REPO and AUTHORS (logins separated by spaces)
from the environment; `gh` authenticates with GH_TOKEN. Writes prs, a JSON list of PR numbers, to GITHUB_OUTPUT.
"""

import json
import os
import subprocess
import sys

from post_risk_assessment import ASSESSED_SHA, COMMENT_AUTHOR, FAILURE_HEADING

MAX_PRS = 10


def gh(*args: str) -> str:
    return subprocess.run(['gh', *args], check=True, capture_output=True, text=True).stdout


def assessed_shas(repo: str, pr: int) -> dict[str, bool]:
    """Maps each assessed commit of the PR to whether its assessment failed."""
    bodies = gh(
        'api',
        '--paginate',
        f'repos/{repo}/issues/{pr}/comments?per_page=100',
        '--jq',
        f'.[] | select(.user.login == "{COMMENT_AUTHOR}") | .body | @json',
    ).splitlines()
    shas: dict[str, bool] = {}
    for body in map(json.loads, bodies):
        for sha in ASSESSED_SHA.findall(body):
            shas[sha] = shas.get(sha, True) and FAILURE_HEADING in body
    return shas


def scheduled_prs(repo: str, authors: set[str], retry_failed: bool) -> list[int]:
    lines = gh(
        'api',
        '--paginate',
        f'repos/{repo}/pulls?state=open&sort=updated&direction=asc&per_page=100',
        '--jq',
        '.[] | select(.draft == false) | [.number, .user.login, .head.sha] | @tsv',
    ).splitlines()
    prs = []
    for line in lines:
        number, author, head_sha = line.split('\t')
        if author not in authors:
            continue
        assessed = assessed_shas(repo, int(number))
        if head_sha in assessed and not (retry_failed and assessed[head_sha]):
            print(f'#{number}: {head_sha[:10]} is already assessed')
            continue
        print(f'#{number}: {head_sha[:10]} needs {"another" if head_sha in assessed else "an"} assessment')
        prs.append(int(number))
        if len(prs) == MAX_PRS:
            break
    return prs


def dispatched_prs(repo: str, authors: set[str]) -> list[int]:
    with open(os.environ['GITHUB_EVENT_PATH'], encoding='utf-8') as f:
        inputs = json.load(f)['inputs']
    if not str(inputs.get('pr') or '').strip():
        return scheduled_prs(repo, authors, retry_failed=str(inputs.get('retry_failed')).lower() == 'true')
    pr = int(inputs['pr'])
    author = gh('api', f'repos/{repo}/pulls/{pr}', '--jq', '.user.login').strip()
    if author not in authors:
        print(f'::error::PR #{pr} is by {author}; the check runs only on PRs by {", ".join(sorted(authors))}.')
        sys.exit(1)
    return [pr]


def main() -> None:
    repo = os.environ['REPO']
    authors = set(os.environ['AUTHORS'].split())
    if os.environ['GITHUB_EVENT_NAME'] == 'workflow_dispatch':
        prs = dispatched_prs(repo, authors)
    else:
        prs = scheduled_prs(repo, authors, retry_failed=False)
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as f:
        f.write(f'prs={json.dumps(prs)}\n')


if __name__ == '__main__':
    main()
