"""Choose the PRs that the risk assessment workflow assesses.

On a schedule, chooses the open, non-draft PRs by an author in AUTHORS whose head commit has no risk assessment check
run yet, at most MAX_PRS of them, least recently updated first. On workflow_dispatch with a pr input, chooses the PRs it
lists, whatever their author and state, even when their head commits were already assessed. On workflow_dispatch
without one, chooses PRs as a schedule does, and with the retry_failed input also those whose head commit has only
failed assessments, check runs titled FAILED_TITLE. Reads GITHUB_EVENT_NAME, GITHUB_EVENT_PATH, GITHUB_OUTPUT, REPO and
AUTHORS (logins separated by spaces) from the environment; `gh` authenticates with GH_TOKEN. Writes prs, a JSON list of
PR numbers, to GITHUB_OUTPUT.
"""

import json
import os
import subprocess
import urllib.parse

from post_risk_assessment import CHECK_NAME, FAILED_TITLE

MAX_PRS = 10


def gh(*args: str) -> str:
    return subprocess.run(['gh', *args], check=True, capture_output=True, text=True).stdout


def assessment(repo: str, sha: str) -> bool | None:
    """None if the commit has no risk assessment check run, else whether every one of them failed."""
    titles = gh(
        'api',
        '--paginate',
        f'repos/{repo}/commits/{sha}/check-runs?check_name={urllib.parse.quote(CHECK_NAME)}&per_page=100',
        '--jq',
        '.check_runs[] | select(.app.slug == "github-actions" and .status == "completed") | .output.title',
    ).splitlines()
    if not titles:
        return None
    return all(title == FAILED_TITLE for title in titles)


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
        failed = assessment(repo, head_sha)
        if failed is not None and not (retry_failed and failed):
            print(f'#{number}: {head_sha[:10]} is already assessed')
            continue
        print(f'#{number}: {head_sha[:10]} needs {"an" if failed is None else "another"} assessment')
        prs.append(int(number))
        if len(prs) == MAX_PRS:
            break
    return prs


def dispatched_prs(repo: str, authors: set[str]) -> list[int]:
    with open(os.environ['GITHUB_EVENT_PATH'], encoding='utf-8') as f:
        inputs = json.load(f)['inputs']
    if not str(inputs.get('pr') or '').strip():
        return scheduled_prs(repo, authors, retry_failed=str(inputs.get('retry_failed')).lower() == 'true')
    return [int(pr) for pr in str(inputs['pr']).replace(',', ' ').split()]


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
