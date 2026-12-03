"""Choose the PRs that the risk assessment workflow assesses.

On a schedule, chooses the open, non-draft PRs by an author in AUTHORS whose head commit has no assessment comment
yet, at most MAX_PRS of them, least recently updated first. On workflow_dispatch, chooses the PR in the pr input if its
author is in AUTHORS, even when its head commit was already assessed. Reads GITHUB_EVENT_NAME, GITHUB_EVENT_PATH,
GITHUB_OUTPUT, REPO and AUTHORS (logins separated by spaces) from the environment; `gh` authenticates with GH_TOKEN.
Writes prs, a JSON list of PR numbers, to GITHUB_OUTPUT.
"""

import json
import os
import subprocess
import sys

from post_risk_assessment import ASSESSED_SHA, COMMENT_AUTHOR

MAX_PRS = 10


def gh(*args: str) -> str:
    return subprocess.run(['gh', *args], check=True, capture_output=True, text=True).stdout


def assessed_shas(repo: str, pr: int) -> set[str]:
    bodies = gh(
        'api',
        '--paginate',
        f'repos/{repo}/issues/{pr}/comments?per_page=100',
        '--jq',
        f'.[] | select(.user.login == "{COMMENT_AUTHOR}") | .body',
    )
    return set(ASSESSED_SHA.findall(bodies))


def scheduled_prs(repo: str, authors: set[str]) -> list[int]:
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
        if head_sha in assessed_shas(repo, int(number)):
            print(f'#{number}: {head_sha[:10]} is already assessed')
            continue
        print(f'#{number}: {head_sha[:10]} needs an assessment')
        prs.append(int(number))
        if len(prs) == MAX_PRS:
            break
    return prs


def dispatched_pr(repo: str, authors: set[str]) -> list[int]:
    with open(os.environ['GITHUB_EVENT_PATH'], encoding='utf-8') as f:
        pr = int(json.load(f)['inputs']['pr'])
    author = gh('api', f'repos/{repo}/pulls/{pr}', '--jq', '.user.login').strip()
    if author not in authors:
        print(f'::error::PR #{pr} is by {author}; the check runs only on PRs by {", ".join(sorted(authors))}.')
        sys.exit(1)
    return [pr]


def main() -> None:
    repo = os.environ['REPO']
    authors = set(os.environ['AUTHORS'].split())
    if os.environ['GITHUB_EVENT_NAME'] == 'workflow_dispatch':
        prs = dispatched_pr(repo, authors)
    else:
        prs = scheduled_prs(repo, authors)
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as f:
        f.write(f'prs={json.dumps(prs)}\n')


if __name__ == '__main__':
    main()
