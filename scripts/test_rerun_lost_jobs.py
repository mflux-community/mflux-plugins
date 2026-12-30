"""Tests for scripts/rerun_lost_jobs.py. The gh command is replaced where the script starts it, by a small GitHub that
serves one run, its jobs and their annotations, and records each re-run request. The wait between two reads is replaced
too. Nothing here uses the network or waits."""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

import rerun_lost_jobs

RUN_ID = "51797830423"
RUN = f"repos/octo/plugins/actions/runs/{RUN_ID}"
RERUN = f"{RUN}/rerun-failed-jobs"
NOT_ACQUIRED = {
    "annotation_level": "failure",
    "message": "The job was not acquired by Runner of type hosted even after multiple attempts",
}
CAPACITY = {
    "annotation_level": "notice",
    "message": "Due to capacity constraints, jobs targeting macOS arm64 runners may experience longer queue times.",
}
START_PROCESS = subprocess.run  # the real one: the github fixture replaces subprocess.run


class FakeGitHub:
    """Answers "gh api" calls the way GitHub does, with pages, and keeps the paths that were posted to. later holds what
    happens on GitHub during the first wait, the second, and so on."""

    def __init__(self) -> None:
        self.run = {"id": int(RUN_ID), "event": "schedule", "status": "completed", "run_attempt": 1}
        self.run["conclusion"] = "failure"
        self.jobs: list[dict] = []
        self.annotations: dict[int, list[dict]] = {}
        self.total_count: int | None = None
        self.failing = ""
        self.failure = "gh: Server Error (HTTP 502)\n"
        self.garbled = ""
        self.calls: list[list[str]] = []
        self.posts: list[str] = []
        self.waits: list[float] = []
        self.later: list[Callable[[], object]] = []

    def reads(self) -> int:
        """How many times the script asked for the run itself."""
        return sum(command[-1] == RUN for command in self.calls)

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        assert len(self.waits) < 10, "the script never stops reading"
        if self.later:
            self.later.pop(0)()

    def add(self, name: str, conclusion: str | None, **fields: object) -> dict:
        """A job that had a runner and ran a step, unless fields says otherwise."""
        job = {"id": 160133850495 + len(self.jobs), "name": name, "status": "completed", "conclusion": conclusion}
        job |= {"steps": [{"name": "Set up job", "conclusion": conclusion}], "runner_id": 1000001234} | fields
        self.jobs.append(job)
        return job

    def add_lost(self, name: str, **fields: object) -> dict:
        """A job that GitHub gave up on before any runner took it, with its annotations in GitHub's order."""
        job = self.add(name, "cancelled", **({"steps": [], "runner_id": 0, "runner_name": ""} | fields))
        self.annotations[job["id"]] = [NOT_ACQUIRED, CAPACITY]
        return job

    def __call__(self, command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        assert isinstance(command, list) and command[:2] == ["gh", "api"] and not options.get("shell")
        assert options.get("capture_output") and options.get("text"), "the answer would not come back as text"
        self.calls.append(command)
        url = urlsplit(command[-1])
        query = parse_qs(url.query, keep_blank_values=True)
        assert query.keys() <= {"per_page", "page"}, f"unexpected query: {command}"
        if self.failing and url.path.endswith(self.failing):
            # gh prints GitHub's answer on stdout for a failed call too, and its own message on stderr.
            body = json.dumps({"message": "Server Error", "status": "502"})
            if options.get("check"):
                raise subprocess.CalledProcessError(1, command, body, self.failure)
            return subprocess.CompletedProcess(command, 1, body, self.failure)
        if self.garbled and url.path.endswith(self.garbled):
            return subprocess.CompletedProcess(command, 0, "<html>", "")
        if command[2:-1] == ["--method", "POST"]:
            self.posts.append(command[-1])
            return subprocess.CompletedProcess(command, 0, "{}", "")
        assert command[2:-1] == [], f"unexpected options: {command}"
        return subprocess.CompletedProcess(command, 0, json.dumps(self.read(url.path, query)), "")

    def read(self, path: str, query: dict[str, list[str]]) -> object:
        size, page = int(query.get("per_page", ["30"])[0]), int(query.get("page", ["1"])[0])
        assert size <= 100, "GitHub serves at most 100 items a page"
        if path == RUN:
            return self.run
        if path == f"{RUN}/jobs":
            total = len(self.jobs) if self.total_count is None else self.total_count
            return {"total_count": total, "jobs": self.jobs[(page - 1) * size : page * size]}
        for job in self.jobs:
            if path == f"repos/octo/plugins/check-runs/{job['id']}/annotations":
                return self.annotations.get(job["id"], [])[(page - 1) * size : page * size]
        raise AssertionError(f"unexpected path: {path}")


@pytest.fixture(autouse=True)
def github(monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:
    fake = FakeGitHub()
    monkeypatch.setattr(rerun_lost_jobs.subprocess, "run", fake)
    monkeypatch.setattr(rerun_lost_jobs, "sleep", fake.sleep)
    monkeypatch.setenv("GITHUB_REPOSITORY", "octo/plugins")
    return fake


def said(capsys: pytest.CaptureFixture[str]) -> str:
    """The decision: the one line the script printed, without its fixed start."""
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1, lines
    start = f"rerun_lost_jobs: run {RUN_ID}: "
    assert lines[0].startswith(start), lines
    return lines[0].removeprefix(start)


def test_a_run_whose_jobs_were_all_lost_is_started_again_once(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: the script decides but never sends the request, sends it twice, or posts to the endpoint that starts every
    job again."""
    github.add_lost("mflux-main")
    github.add_lost("mlx-taef-main")
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == [RERUN]
    assert said(capsys) == "re-run: 2 job(s) never got a runner: 'mflux-main', 'mlx-taef-main'"


def test_lost_jobs_next_to_green_and_skipped_ones_are_started_again(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: a job that passed or was skipped counts as a reason not to re-run, so only a run that lost every job is
    started again."""
    github.add("test (3.11)", "success")
    github.add_lost("mlx-taef-main")
    github.add("publish", "skipped", steps=[], runner_id=0)
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == [RERUN]
    assert said(capsys) == "re-run: 1 job(s) never got a runner: 'mlx-taef-main'"


def test_a_lost_job_whose_runner_id_is_null_is_started_again(github: FakeGitHub) -> None:
    """Bug: only runner_id 0 counts as "no runner", and the null that GitHub's API also allows does not."""
    github.add_lost("mlx-taef-main", runner_id=None)
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == [RERUN]


def test_the_runner_message_counts_wherever_it_stands(github: FakeGitHub) -> None:
    """Bug: only the first annotation of a job is read, so a lost job whose notice comes first stays lost."""
    job = github.add_lost("mlx-taef-main")
    github.annotations[job["id"]] = [CAPACITY, NOT_ACQUIRED]
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == [RERUN]


@pytest.mark.parametrize(
    ("conclusion", "lost_first"),
    [
        ("failure", True),
        ("failure", False),
        ("timed_out", True),
        ("neutral", True),
        ("action_required", True),
        ("stale", True),
        ("startup_failure", True),
    ],
)
def test_a_job_that_ended_any_other_way_stops_the_re_run(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str], conclusion: str, lost_first: bool
) -> None:
    """Bug: one lost job is enough to re-run, so a real failure next to it is started again and may turn green before
    anybody reads it."""
    if lost_first:
        github.add_lost("mlx-taef-main")
    github.add("mflux-main", conclusion)
    if not lost_first:
        github.add_lost("mlx-taef-main")
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == []
    assert said(capsys) == f"no re-run: job 'mflux-main' ended {conclusion!r} and is not a lost job"


def test_a_run_with_only_a_real_failure_is_left_alone(github: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """Bug: any failed scheduled run is started again, so a real break is hidden for a day."""
    github.add("test (3.11)", "success")
    github.add("mflux-main", "failure")
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == []
    assert said(capsys) == "no re-run: job 'mflux-main' ended 'failure' and is not a lost job"


def test_a_green_run_is_left_alone(github: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """Bug: "no job failed for real" alone is read as a reason to re-run, so every green run is started again."""
    github.add("test (3.11)", "success")
    github.add("mflux-main", "skipped")
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == []
    assert said(capsys) == "no re-run: no job was lost"


@pytest.mark.parametrize(
    "unread",
    [{"annotation_level": "failure", "message": None}, {"annotation_level": "failure"}],
    ids=["null", "missing"],
)
def test_an_annotation_without_a_message_is_passed_over(github: FakeGitHub, unread: dict) -> None:
    """Bug: a message that is null or missing ends the script with a traceback, so the lost job stays lost."""
    job = github.add_lost("mlx-taef-main")
    github.annotations[job["id"]] = [unread, NOT_ACQUIRED]
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == [RERUN]


@pytest.mark.parametrize("annotations", [[], [CAPACITY]], ids=["none", "capacity-notice-only"])
def test_a_cancelled_job_without_the_runner_message_stops_the_re_run(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str], annotations: list[dict]
) -> None:
    """Bug: any job cancelled before its first step counts as lost (or the notice about long queues is enough), so a run
    that a maintainer cancelled in the queue comes back. The script reads three times before it gives up on the
    message."""
    github.add_lost("mlx-taef-main")
    job = github.add_lost("mflux-main")
    github.annotations[job["id"]] = annotations
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == []
    assert github.waits == [20, 20]
    assert said(capsys) == "no re-run: job 'mflux-main' ended 'cancelled' and is not a lost job"


def unfinished_run(github: FakeGitHub) -> Callable[[], object]:
    """One lost job in a run that GitHub still calls in_progress. Returns what finishes it, as the next three do."""
    github.add_lost("mflux-main")
    github.run["status"] = "in_progress"
    return lambda: github.run.update(status="completed")


def unfinished_job(github: FakeGitHub) -> Callable[[], object]:
    """One lost job that has no conclusion yet."""
    job = github.add_lost("mflux-main", status="in_progress")
    job["conclusion"] = None
    return lambda: job.update(status="completed", conclusion="cancelled")


def missing_annotations(github: FakeGitHub) -> Callable[[], object]:
    """One lost job whose annotations are not there yet."""
    job = github.add_lost("mflux-main")
    annotations = github.annotations.pop(job["id"])
    return lambda: github.annotations.update({job["id"]: annotations})


def missing_runner_message(github: FakeGitHub) -> Callable[[], object]:
    """One lost job that has the capacity notice, but not the runner message yet."""
    job = github.add_lost("mflux-main")
    annotations = github.annotations[job["id"]]
    github.annotations[job["id"]] = [CAPACITY]
    return lambda: github.annotations.update({job["id"]: annotations})


@pytest.mark.parametrize("unfinished", [unfinished_run, unfinished_job, missing_annotations, missing_runner_message])
@pytest.mark.parametrize("waits", [[20], [20, 20]], ids=["second-read", "third-read"])
def test_data_that_github_finishes_late_is_read_again(
    github: FakeGitHub,
    capsys: pytest.CaptureFixture[str],
    unfinished: Callable[[FakeGitHub], Callable[[], object]],
    waits: list[int],
) -> None:
    """Bug: the script starts seconds after the run ends, takes what GitHub has by then as final, and leaves a lost job
    lost."""
    finish = unfinished(github)
    github.later = [lambda: None] * (len(waits) - 1) + [finish]
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.waits == waits
    assert github.posts == [RERUN]
    assert said(capsys) == "re-run: 1 job(s) never got a runner: 'mflux-main'"


@pytest.mark.parametrize(
    ("unfinished", "reason"),
    [
        (unfinished_run, "its status is 'in_progress', not 'completed'"),
        (unfinished_job, "job 'mflux-main' has no conclusion"),
    ],
)
def test_a_run_that_is_unfinished_at_the_third_read_fails_the_script(
    github: FakeGitHub,
    capsys: pytest.CaptureFixture[str],
    unfinished: Callable[[FakeGitHub], Callable[[], object]],
    reason: str,
) -> None:
    """Bug: the script gives up on an unfinished run with a green "no re-run", or never gives up."""
    unfinished(github)
    assert rerun_lost_jobs.main([RUN_ID]) == 1
    assert github.waits == [20, 20]
    assert github.reads() == 3
    assert github.posts == []
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == f"rerun_lost_jobs: run {RUN_ID} is still unfinished after 3 reads: {reason}\n"


def test_a_real_failure_next_to_an_unfinished_job_is_not_the_last_word(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: the script stops at the first failed job and calls a run decided while one of its jobs has no conclusion."""
    github.add("test (3.11)", "failure")
    github.later = [unfinished_job(github)]
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.waits == [20]
    assert github.posts == []
    assert said(capsys) == "no re-run: job 'test (3.11)' ended 'failure' and is not a lost job"


def test_a_real_failure_is_not_waited_on(github: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """Bug: a cancelled job without annotations is waited for, although a real failure after it has already decided."""
    missing_annotations(github)
    github.add("test (3.11)", "failure")
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.waits == []
    assert github.posts == []
    assert said(capsys) == "no re-run: job 'test (3.11)' ended 'failure' and is not a lost job"


def test_the_run_itself_is_read_again_too(github: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """Bug: only the jobs are read again, so a run that somebody started again during the wait is started once more."""
    finish = missing_annotations(github)
    github.later = [lambda: (finish(), github.run.update(run_attempt=2))]
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == []
    assert said(capsys) == "no re-run: its run_attempt is 2, not 1"


@pytest.mark.parametrize(
    "fields",
    [{"steps": [{"name": "Set up job", "conclusion": "cancelled"}]}, {"runner_id": 1000001234}],
    ids=["steps", "runner"],
)
def test_a_cancelled_job_that_had_steps_or_a_runner_stops_the_re_run(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str], fields: dict[str, object]
) -> None:
    """Bug: the steps or the runner of a cancelled job are not looked at, so a job that somebody stopped while it ran
    is started again."""
    github.add_lost("mflux-main", **fields)
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == []
    assert said(capsys) == "no re-run: job 'mflux-main' ended 'cancelled' and is not a lost job"


def test_a_failed_job_with_the_runner_message_is_not_lost(github: FakeGitHub) -> None:
    """Bug: the conclusion of a job is not looked at, so a failed job counts as lost."""
    job = github.add_lost("mflux-main")
    job["conclusion"] = "failure"
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == []


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("run_attempt", 2, "its run_attempt is 2, not 1"),
        ("event", "pull_request", "its event is 'pull_request', not 'schedule'"),
        ("event", "push", "its event is 'push', not 'schedule'"),
    ],
)
@pytest.mark.parametrize("status", ["completed", "in_progress"])
def test_only_the_first_attempt_of_a_scheduled_run_is_started_again(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str], field: str, value: object, reason: str, status: str
) -> None:
    """Bug: a second attempt that loses its jobs too is started again, and so on without end; or a pull request run is
    started again; or the script waits for such a run to end before it leaves it alone."""
    github.add_lost("mflux-main")
    github.run |= {field: value, "status": status}
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == []
    assert github.waits == []
    assert said(capsys) == f"no re-run: {reason}"


def test_a_dry_run_says_what_it_would_do_and_sends_nothing(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: --dry-run is accepted and ignored, so trying the script on a run starts its jobs."""
    github.add_lost("mflux-main")
    assert rerun_lost_jobs.main(["--dry-run", RUN_ID]) == 0
    assert github.posts == []
    assert said(capsys) == "dry run, would re-run: 1 job(s) never got a runner: 'mflux-main'"


@pytest.mark.parametrize("path", [RUN_ID, "/jobs", "/annotations", "/rerun-failed-jobs"])
def test_a_failing_gh_call_fails_the_script_with_its_message(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str], path: str
) -> None:
    """Bug: the exit code of gh is ignored, so a GitHub outage reads as "no job was lost", or a refused re-run as a
    done one, and the job stays green."""
    github.add_lost("mflux-main")
    github.failing = path
    assert rerun_lost_jobs.main([RUN_ID]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.startswith("rerun_lost_jobs: gh api ") and path in output.err
    assert output.err.endswith(" failed: gh: Server Error (HTTP 502)\n")
    assert github.posts == []
    assert github.waits == []


def test_a_message_from_gh_stays_one_line_without_runner_commands(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: gh's message is printed as it is, and the runner carries out a line of it that starts with "::" or a "##["
    anywhere in it."""
    github.failing = RUN_ID
    github.failure = "gh: Server Error\r\n::error::one\n\n##[error]two ###[group]three\n"
    assert rerun_lost_jobs.main([RUN_ID]) == 1
    assert capsys.readouterr().err == (
        f"rerun_lost_jobs: gh api {RUN} failed: gh: Server Error ::error::one # #[error]two ## #[group]three\n"
    )


@pytest.mark.parametrize(
    ("conclusion", "decision"),
    [
        ("cancelled", "re-run: 1 job(s) never got a runner: 'a # #[add-mask]b'"),
        ("failure", "no re-run: job 'a # #[add-mask]b' ended 'failure' and is not a lost job"),
    ],
)
def test_a_job_name_can_not_carry_a_runner_command(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str], conclusion: str, decision: str
) -> None:
    """Bug: a job name is printed as it is, and the runner carries out the "##[...]" in it."""
    github.add_lost("a ##[add-mask]b")["conclusion"] = conclusion
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert said(capsys) == decision


def test_an_answer_that_is_not_json_fails_the_script(github: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """Bug: an answer that can't be read is taken for an empty one, so the script says that no job was lost."""
    github.add_lost("mflux-main")
    github.garbled = "/jobs"
    assert rerun_lost_jobs.main([RUN_ID]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "did not answer with JSON" in output.err


def test_a_missing_gh_command_fails_the_script(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: without gh on PATH the script ends with a traceback in place of a line that names what is missing."""

    def no_gh(*_args: object, **_options: object) -> None:
        raise FileNotFoundError(2, "No such file or directory", "gh")

    monkeypatch.setattr(rerun_lost_jobs.subprocess, "run", no_gh)
    assert rerun_lost_jobs.main([RUN_ID]) == 1
    assert capsys.readouterr().err == "rerun_lost_jobs: can't run gh: [Errno 2] No such file or directory: 'gh'\n"


def test_the_process_ends_with_the_exit_code_of_the_script(tmp_path: Path) -> None:
    """Bug: main's result never becomes the exit code of the process, so a refused re-run leaves the workflow green."""
    done = START_PROCESS(
        [sys.executable, rerun_lost_jobs.__file__, RUN_ID],
        env={"GITHUB_REPOSITORY": "octo/plugins", "PATH": str(tmp_path)},  # an empty folder: no gh
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1
    assert done.stdout == ""
    assert done.stderr == "rerun_lost_jobs: can't run gh: [Errno 2] No such file or directory: 'gh'\n"


@pytest.mark.parametrize("run_id", ["", "abc", "12a", "-5", "1/../2", "12\n", "1 2", "१२", "1?x=1"])
def test_a_run_id_that_is_not_digits_is_refused_before_any_call(github: FakeGitHub, run_id: str) -> None:
    """Bug: the argument goes into the API path as it is, so "1/../2" or "1?x=1" reaches another address."""
    with pytest.raises(SystemExit) as stopped:
        rerun_lost_jobs.main([run_id])
    assert stopped.value.code == 2
    assert github.calls == []


@pytest.mark.parametrize(("repository", "run_id"), [("octo/plugins", "##[group]1"), ("##[group]octo", RUN_ID)])
def test_a_refused_value_can_not_carry_a_runner_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], repository: str, run_id: str
) -> None:
    """Bug: the refusal repeats the bad value as it is, and the runner carries out the "##[...]" in it."""
    monkeypatch.setenv("GITHUB_REPOSITORY", repository)
    with pytest.raises(SystemExit):
        rerun_lost_jobs.main([run_id])
    output = capsys.readouterr().err
    assert "# #[group]" in output and "##[" not in output


@pytest.mark.parametrize("repository", [None, "", "plugins", "octo/plugins/x"])
def test_a_missing_or_malformed_repository_is_refused_before_any_call(
    github: FakeGitHub, monkeypatch: pytest.MonkeyPatch, repository: str | None
) -> None:
    """Bug: outside a workflow the script asks GitHub for "repos//actions/...", and its 404 hides what is wrong."""
    monkeypatch.delenv("GITHUB_REPOSITORY")
    if repository is not None:
        monkeypatch.setenv("GITHUB_REPOSITORY", repository)
    with pytest.raises(SystemExit) as stopped:
        rerun_lost_jobs.main([RUN_ID])
    assert stopped.value.code == 2
    assert github.calls == []


def test_a_real_failure_on_the_second_page_stops_the_re_run(
    github: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: only the first page of jobs is read, so a real failure after the first 100 jobs is started again."""
    github.add_lost("lost")
    for number in range(99):
        github.add(f"green {number}", "success")
    github.add("mflux-main", "failure")
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == []
    assert said(capsys) == "no re-run: job 'mflux-main' ended 'failure' and is not a lost job"


def test_a_lost_job_on_the_second_page_is_found(github: FakeGitHub) -> None:
    """Bug: the second page is asked for but its jobs are dropped, so a job lost after the first 100 stays lost."""
    for number in range(100):
        github.add(f"green {number}", "success")
    github.add_lost("lost")
    assert rerun_lost_jobs.main([RUN_ID]) == 0
    assert github.posts == [RERUN]


def test_a_job_list_that_ends_early_fails_the_script(github: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """Bug: a list shorter than GitHub's own count is taken as complete, so the script decides without the jobs it never
    saw."""
    github.add_lost("mflux-main")
    github.total_count = 2
    assert rerun_lost_jobs.main([RUN_ID]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "rerun_lost_jobs: GitHub listed 1 of the run's 2 jobs\n"
    assert github.posts == []
