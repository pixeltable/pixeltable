"""Choose the PRs that the risk assessment workflow assesses.

On a schedule, chooses the open, non-draft team PRs whose head commit has no risk assessment check run yet, at most
MAX_PRS of them, least recently updated first. A team PR is one whose author has write access to the repository, or
whose branch is in the repository itself, which only accounts with write access can push to; this includes PRs that
GitHub Apps such as Claude open. Write access is looked up rather than read from author_association, because
GITHUB_TOKEN sees a member whose organization membership is private as a CONTRIBUTOR. Other PRs are never chosen on a
schedule. On workflow_dispatch with a pr input, chooses the PRs it lists, whatever their author and state, even when
their head commits were already assessed. On workflow_dispatch without one, chooses PRs as a schedule does, and with the
retry_failed input also those whose head commit has only failed assessments, check runs titled FAILED_TITLE. Reads
GITHUB_EVENT_NAME, GITHUB_EVENT_PATH, GITHUB_OUTPUT and REPO from the environment; `gh` authenticates with GH_TOKEN.
Writes prs, a JSON list of PR numbers, to GITHUB_OUTPUT.
"""

import json
import os
import subprocess
import urllib.parse

from post_risk_assessment import CHECK_NAME, FAILED_TITLE

MAX_PRS = 10
WRITE_PERMISSIONS = {'admin', 'write'}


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


def has_write_access(repo: str, login: str) -> bool:
    try:
        permission = gh('api', f'repos/{repo}/collaborators/{login}/permission', '--jq', '.permission').strip()
    except subprocess.CalledProcessError:
        return False
    return permission in WRITE_PERMISSIONS


def scheduled_prs(repo: str, retry_failed: bool) -> list[int]:
    lines = gh(
        'api',
        '--paginate',
        f'repos/{repo}/pulls?state=open&sort=updated&direction=asc&per_page=100',
        '--jq',
        '.[] | select(.draft == false) | [.number, .user.login, .head.repo.full_name // "", .head.sha] | @tsv',
    ).splitlines()
    prs = []
    writers: dict[str, bool] = {}
    for line in lines:
        number, login, head_repo, head_sha = line.split('\t')
        if head_repo != repo:
            if login not in writers:
                writers[login] = has_write_access(repo, login)
            if not writers[login]:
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


def dispatched_prs(repo: str) -> list[int]:
    with open(os.environ['GITHUB_EVENT_PATH'], encoding='utf-8') as f:
        inputs = json.load(f)['inputs']
    if not str(inputs.get('pr') or '').strip():
        return scheduled_prs(repo, retry_failed=str(inputs.get('retry_failed')).lower() == 'true')
    return [int(pr) for pr in str(inputs['pr']).replace(',', ' ').split()]


def main() -> None:
    repo = os.environ['REPO']
    if os.environ['GITHUB_EVENT_NAME'] == 'workflow_dispatch':
        prs = dispatched_prs(repo)
    else:
        prs = scheduled_prs(repo, retry_failed=False)
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as f:
        f.write(f'prs={json.dumps(prs)}\n')


if __name__ == '__main__':
    main()
