# Contribute to Pixeltable

We welcome community contributions to Pixeltable. If there's a new feature or integration that you'd like to see and
you're motivated to make it happen, this guide will help you get started.

Pixeltable uses the standard fork-and-pull contribution model: fork the Pixeltable repo, clone the fork, create a
branch for your changes, and then submit the changes via a pull request. This guide will walk you through how to do
this step-by-step. Here are some guidelines to keep in mind for your first contributions:

* Familiarize yourself with the Pixeltable documentation and codebase. Look through the Pixeltable
    [community issues](https://github.com/pixeltable/pixeltable/issues) and
    [discussions](https://github.com/orgs/pixeltable/discussions) to see if it's a problem or feature that's been
    discussed before. Issues that are marked `good first issue` are particularly suitable for first-time contributors.
* If it's your first or second contribution, it's easiest to start out by adding a new UDF or integration, rather than
    trying to improve some core Pixeltable feature or make changes to our process or workflow. Once you've become more
    familiar with Pixeltable engineering, you'll be able to contribute to those areas as well.
* Please make an effort to ensure that your code and documentation conventions are consistent with those used elsewhere
    in the Pixeltable codebase. (For example, if you are contributing a new integration in the pixeltable.functions
    package, take some time to familiarize yourself with a few related modules in that package.)
* Pixeltable adheres to rigorous coding and engineering standards. If you submit a PR, expect to see a healthy amount
    of commentary. We strive to ensure that every change or new feature is adequately tested, so it's advisable to
    include unit tests in the `tests` package alongside any code changes in the `pixeltable` package.
* If you're not sure how to proceed or where something should go, or if you have any other questions, don't hesistate
    to open a conversation on the [discussions](https://github.com/orgs/pixeltable/discussions) page. We're here to
    help!

## AI-Assisted Contributions

We welcome the use of AI coding assistants as part of your development workflow. However, the same high bar for quality,
correctness, test and documentation coverage applies to all contributions, regardless of how the code was produced.

As the human author of a PR, you are responsible for every line of code in it. You must fully understand what the code
does and be able to answer questions about it during review. Before submitting a PR, make sure you have read and
understood every change in it.

The remainder of this document guides you through setting up your dev environment and creating your first PR.

## Setting up a Dev Environment

Before making a contribution, you'll first need to set up a Pixeltable development environment. It's assumed that you
already have standard developer tools such as `git` and `make` installed on your machine.

1. Set up your Python environment for Pixeltable

    * Install Miniforge:

        * <https://github.com/conda-forge/miniforge>

    * Create your conda environment:

        * `mamba create --name pxt python=3.11`
        * For development, we use Python 3.11 (the minimum supported version) to ensure compatibility.

    * Activate the conda environment:

        * `mamba activate pxt`

2. Install Pixeltable

    * Fork the `pixeltable` git repo:

        * <https://github.com/pixeltable/pixeltable>

    * Clone your fork locally:

        * `git clone https://github.com/my-username/pixeltable`

    * Install dependencies:

        * `cd pixeltable`
        * `make install`

    * Verify that everything is working:

        * `make test`

We recommend VSCode for development: <https://code.visualstudio.com/>

## Test tiers

CI runs the tests (`.github/workflows/pytest.yml`) on a PR, in the merge queue, daily, and weekly on Tuesdays. A manual
dispatch runs the daily jobs, or the weekly ones with "Run on all platforms" selected. Four independent pytest markers
decide where a test runs:

| Marker | PR | Merge queue | Daily | Weekly |
|---|---|---|---|---|
| none | Yes | Yes | Yes | Yes |
| `skip_merge_queue` | | | Yes | Yes |
| `expensive` | | One job | One job | One job |
| `very_expensive` | | | | One job |
| `resource_intensive` | | | Large runner | Large runner |

* `skip_merge_queue`: live calls to services not reliable enough for the merge queue, model and dataset downloads,
    and external object stores.
* `expensive`: paid API calls too costly for every job. They run only on `standard+`, or `standard++` on the weekly
    run.
* `very_expensive`: the costliest API calls, such as video generation. They run only on `standard++`.
* `resource_intensive`: more memory, disk or CPU time than a standard GitHub-hosted runner has. They run only on the
    `resource-intensive` job, on a paid large runner, which runs nothing else.

A test with several markers runs only where all of them allow: most paid providers are `skip_merge_queue` and
`expensive`, so they run on `standard+` daily and `standard++` weekly. `very_expensive` and `resource_intensive` never
run on PRs or in the merge queue, so they need no `skip_merge_queue`. PRs have no API keys, so tests that need one
skip there. The marker descriptions in `pyproject.toml` and `.github/instructions/tests.instructions.md` say which
marker a new test takes.

The notebooks under `docs/release` take the same markers, or `skip` if CI never runs them, each with a reason, in
`tests/notebook_markers.py`. `notebooks+`, `notebooks++` and `resource-intensive-notebooks` run on the same triggers
as `standard+`, `standard++` and `resource-intensive`.

`pip-install-tests` tests the latest release as pip installs it, on Mondays, Wednesdays and Fridays. Its Python 3.11
jobs install different optional packages, and each runs the `expensive` tests for its packages, and every third Monday
the `very_expensive` ones, so each test runs once. `TestBedrock` needs only core dependencies, so it runs in one job.
The `resource_intensive` tests run only in one job on a large runner, with the `transformers` packages, which runs
nothing else. One isolated notebook job runs the `expensive` notebooks, and every third Monday the `very_expensive`
ones. No notebook job runs the `resource_intensive` ones.

Locally, `make test` runs only the tests with none of these markers, and `make fullpytest` runs all of them. To choose
tiers, pass `-m`: for example, `pytest -m 'not resource_intensive' tests/functions/test_openai.py`.

## Building and Serving Documentation Locally

Pixeltable uses [Mintlify](https://mintlify.com) for documentation. If you're contributing to the docs, you may want to build and preview them locally before submitting a PR.

### Working with the Docs

If you've followed the installation instructions above (`make install`), you already have everything you need to build and serve the documentation locally. Node.js and the Mintlify CLI are automatically installed into your conda environment.

Use these Makefile commands to work with the documentation:

* `make` - Print Makefile help with all available commands
* `make docs` - Build the docs locally
* `make docs-serve` - Build the docs locally, start a local Mintlify server, and open a browser tab

The `make docs-serve` command will automatically open your browser to `http://localhost:3000` where you can preview your changes. Any changes you make to your documentation files will be reflected in real-time in your browser.

### Adding New SDK Features to Documentation

If you're adding new functions, classes, or other SDK features, you'll need to update two configuration files to ensure they appear in the documentation:

1. **Update `docs/public_api.opml`**: Add entries for your new SDK features in this file. This file controls which API elements are documented.

2. **Update `docs/release/docs.json`**: Add entries for your new SDK pages in this file. This file controls the documentation site's navigation structure and determines which pages appear in the SDK reference section.

After updating these files, rebuild the docs with `make docs` to verify that your new SDK features appear correctly in the documentation.

## Crafting a pull request

Once you've set up your dev environment, you're ready to start contributing PRs.

1. Create a branch for your PR

    * First make sure your `main` branch is up-to-date with the repo:

        * `git checkout main`
        * `git pull home main`

    * Create a branch:

        * `git checkout -b my-branch`

2. Write some code!

    * Don't worry about making small, incremental commits to your branch; they'll be squash-committed when it
        eventually gets merged to `main`.
    * Use `make format` to format your Python code, and `make check` for static checks. These checks are
        enforced by CI during pull request.
    * If you're updating documentation, use `make docs-serve` to preview your changes locally before submitting
        your PR (requires Node.js and Mintlify CLI installation - see "Building and Serving Documentation Locally"
        section above).

3. Create a pull request

    * `git checkout my-branch`
    * `git push -u origin my-branch`
    * Now visit the Pixeltable repo on github; you'll see a banner with an option to create a PR. Click it.
    * Once the PR is created, you can continue working; to update the PR with any changes, simply do a
        `git push` from your branch.

4. Periodically sync your branch with `home/main` (you may need to do this occasionally if your branch becomes
    out of sync with other changes to `main`):

    * Update your local main:

        * `git checkout main`
        * `git pull home main`

    * Merge changes from `main` into your PR branch:

        * `git checkout my-branch`
        * `git merge main`

    * Resolve merge conflicts (if any):

        * If there's a merge conflict in `uv.lock`, follow the steps below.
        * Resolve all other merge conflicts manually.
        * When all conflicts are resolved: `git commit` to complete the process.

    * To resolve a merge conflict in `uv.lock`:

        * First resolve merge conflicts in `pyproject.toml` (if any).
        * `git checkout --theirs uv.lock`
        * `uv lock`
        * `git add uv.lock`

5. Code review

    * Once you submit your PR, a Pixeltable maintainer will review it.
    * Claude reviews your open PR when someone with write access comments `claude review`, `agent review`, or
        `agents review` on it (or the plural `reviews`); the last two also ask Grok and Muse. To name a focus, add it
        after a colon, a comma, or a dash, or on the next line, or start it with "focus":
        `claude review focus on function signatures` or `claude review: error paths`. Claude reacts to the comment
        with a thumbs-up when the review starts, and posts its summary and inline comments as one review. A request
        while a Claude review of the PR runs starts no other. The comment-triggered review cannot push code.
    * When a scheduled `tests`, `stress-tests`, or `pip-install-tests` run on `main` fails, the same workflow starts a
        separate CI-fix job with Opus. That job may open one fix PR per workflow from a `claude/ci-fix-<workflow>-<run>`
        branch. The workflow then comments `agent review` on the PR, which is meant for Grok and Muse, and runs the
        Claude review above on it as a sibling job; the review job still cannot push. A person addresses the findings
        and merges. The job does not auto-fix core catalog, transaction, or concurrency failures, and it does not
        reopen a PR a person closed. `pip-install-tests` tests the `release` tag, so a fix on `main` does not clear it
        until the next release.
    * To have your coding agent review a PR or branch, ask it to `review <PR or branch> with structure-review`, or
        run `/structure-review <PR or branch>` in Claude Code. The agent drafts the review and posts nothing unless
        you ask. Reviewing a PR requires the GitHub CLI, authenticated with `gh auth login`.
    * The erosion check is currently commented out in `claude-review.yml`. When it runs, on every commit it measures
        how your PR changes code erosion and verbosity, as defined in
        [SlopCodeBench](https://arxiv.org/abs/2603.24755), and Claude judges up to 10 functions whose complexity, not
        counting asserts, is above 10 and grew. If Claude suggests restructuring a function, or leaves one unjudged,
        the check posts one comment and updates it on later commits.
    * Respond to any comments on your PR. If you need to make changes, follow the workflow in Steps 3-4 above.
    * Once your PR is approved, click the green "Squash and merge" button on your PR page to squash-commit it into
        `main`.
    * You can now safely delete your PR branch. To delete it in your local clone: `git branch -d my-branch`

6. Congratulations! You're now a Pixeltable contributor.
