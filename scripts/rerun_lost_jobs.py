"""Start the lost jobs of a scheduled test run again, once. A job is lost when GitHub never gave it a runner.

Usage: rerun_lost_jobs.py [--dry-run] RUN_ID
Reads the run through the gh command, in the repository that GITHUB_REPOSITORY names, and prints one line that says
what it decided and why. Data that GitHub has not finished yet is read again, twice at most. Exit 0 when it decided,
1 when a call to GitHub failed or the run was still unfinished at the last read, 2 when it was started wrongly.
Standard library only (Python 3.11 or newer)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from time import sleep
from typing import Any

RUN_ID_PATTERN = re.compile(r"[0-9]+")
REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
# Only this annotation tells a lost job from one that somebody cancelled in the queue. The notice about long macOS
# queues does not: a job that ran can carry it too.
LOST_MESSAGE = "not acquired by Runner"
# What a run must be before its jobs are read. run_attempt is what stops a loop: a second attempt is never repeated.
REQUIRED = (("event", "schedule"), ("run_attempt", 1))
PAGE_SIZE = 100  # the most that GitHub returns at once
# The script starts seconds after a run ends, when GitHub may not have written down everything about it.
MAX_READS = 3
SECONDS_BETWEEN_READS = 20


class GitHubError(Exception):
    """A call to GitHub that failed. It must never read as an empty answer."""


class Unfinished(Exception):
    """GitHub's data about the run is not final yet, so another read may change the decision."""


def one_line(text: str) -> str:
    """text without line breaks and without "##[", which the runner would read as a command."""
    return " ".join(text.split()).replace("##[", "# #[")


def gh_api(*arguments: str) -> str:
    """The output of "gh api" with these arguments."""
    try:
        done = subprocess.run(["gh", "api", *arguments], capture_output=True, text=True, check=False)
    except OSError as exc:
        raise GitHubError(f"can't run gh: {exc}") from exc
    if done.returncode != 0:
        raise GitHubError(f"gh api {arguments[-1]} failed: {done.stderr.strip()}")
    return done.stdout


def get(path: str) -> Any:
    try:
        return json.loads(gh_api(path))
    except json.JSONDecodeError as exc:
        raise GitHubError(f"gh api {path} did not answer with JSON: {exc}") from exc


def run_jobs(run_path: str) -> list[dict[str, Any]]:
    """Every job of the run, from all pages."""
    jobs: list[dict[str, Any]] = []
    page = 1
    while True:
        answer = get(f"{run_path}/jobs?per_page={PAGE_SIZE}&page={page}")
        jobs += answer["jobs"]
        if len(jobs) >= answer["total_count"]:
            return jobs
        if not answer["jobs"]:
            raise GitHubError(f"GitHub listed {len(jobs)} of the run's {answer['total_count']} jobs")
        page += 1


def never_started(job: dict[str, Any]) -> bool:
    """True when the job was cancelled before a runner took it, by GitHub or by somebody."""
    return job["conclusion"] == "cancelled" and not job["steps"] and not job["runner_id"]


def is_lost(repository: str, job: dict[str, Any], *, last_read: bool) -> bool:
    """True when GitHub cancelled the job, which never started, because it found no runner for it."""
    # The id of a job is also the id of its check run.
    annotations = get(f"repos/{repository}/check-runs/{job['id']}/annotations?per_page={PAGE_SIZE}")
    if any(LOST_MESSAGE in (annotation.get("message") or "") for annotation in annotations):
        return True
    if not last_read:
        raise Unfinished(f"job {job['name']!r} has no annotation with the runner message")
    return False


def decide_once(repository: str, run_path: str, *, last_read: bool) -> tuple[bool, str]:
    """(start the run's jobs again, the reason), from one read of the run."""
    run = get(run_path)
    for field, wanted in REQUIRED:
        if run[field] != wanted:
            return False, f"its {field} is {run[field]!r}, not {wanted!r}"
    if run["status"] != "completed":
        raise Unfinished(f"its status is {run['status']!r}, not 'completed'")
    jobs = run_jobs(run_path)
    for job in jobs:
        if job["conclusion"] is None:
            raise Unfinished(f"job {job['name']!r} has no conclusion")
    not_passed = [job for job in jobs if job["conclusion"] not in ("success", "skipped")]
    # Jobs that did start come first: they decide without their annotations, which may still be missing on others.
    for job in sorted(not_passed, key=never_started):
        if not never_started(job) or not is_lost(repository, job, last_read=last_read):
            # GitHub starts all failed jobs together, so a real failure would be repeated along with the lost ones.
            return False, f"job {job['name']!r} ended {job['conclusion']!r} and is not a lost job"
    if not not_passed:
        return False, "no job was lost"
    names = ", ".join(repr(job["name"]) for job in not_passed)
    return True, f"{len(not_passed)} job(s) never got a runner: {names}"


def decide(repository: str, run_path: str) -> tuple[bool, str]:
    """(start the run's jobs again, the reason). Reads everything again while GitHub's data is not final."""
    for _ in range(MAX_READS - 1):
        try:
            return decide_once(repository, run_path, last_read=False)
        except Unfinished:
            sleep(SECONDS_BETWEEN_READS)
    return decide_once(repository, run_path, last_read=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the lost jobs of a scheduled test run again, once.")
    parser.add_argument("--dry-run", action="store_true", help="say what would be done, and start nothing")
    parser.add_argument("run_id", metavar="RUN_ID", help="the id of the workflow run, digits only")
    options = parser.parse_args(argv)
    if not RUN_ID_PATTERN.fullmatch(options.run_id):
        parser.error(one_line(f"RUN_ID must be digits only, got {options.run_id!r}"))
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    if not REPOSITORY_PATTERN.fullmatch(repository):
        parser.error(one_line(f"GITHUB_REPOSITORY must be owner/name, got {repository!r}"))
    run_path = f"repos/{repository}/actions/runs/{options.run_id}"
    try:
        rerun, reason = decide(repository, run_path)
        if rerun and not options.dry_run:
            gh_api("--method", "POST", f"{run_path}/rerun-failed-jobs")
    except (GitHubError, Unfinished) as exc:
        about = f"run {options.run_id} is still unfinished after {MAX_READS} reads: "
        print(one_line(f"rerun_lost_jobs: {about if isinstance(exc, Unfinished) else ''}{exc}"), file=sys.stderr)
        return 1
    decision = "no re-run" if not rerun else "dry run, would re-run" if options.dry_run else "re-run"
    print(one_line(f"rerun_lost_jobs: run {options.run_id}: {decision}: {reason}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
