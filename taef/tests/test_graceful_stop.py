"""SIGTERM ends each plugin command the way it ends the mflux command it stands in for.

Run as a script, this file is the child process the SIGTERM test stops: one installed command on a tiny model
and a fake preview decoder."""

import importlib
import importlib.metadata
import importlib.util
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mflux.cli
import mlx_taef.download
import pytest
from _fakes import FakeLivePreview, LoopingFakeZImage
from mflux.callbacks.instances.battery_saver import BatterySaver
from mflux.models.common.config.config import Config
from mflux.models.z_image.cli import z_image_generate, z_image_turbo_generate

from mflux.extras.taef import _core, z_image, z_image_turbo

GRACEFUL_SHUTDOWN = "mflux.cli.graceful_shutdown"
# Read at import, before any test changes where mflux.cli looks for its modules.
MFLUX_STOPS_GRACEFULLY = importlib.util.find_spec(GRACEFUL_SHUTDOWN) is not None
ADAPTERS = {adapter.command: adapter for adapter in (z_image.ADAPTER, z_image_turbo.ADAPTER)}
IN_THE_SECOND_STEP = "the second step is running"
SECOND_STEP_WENT_ON = "the second step went on after the signal"
# Only a broken run reaches either limit. The start needs a long one: starts of 156 and 183 seconds were seen on a busy
# Mac. After the signal only the end of one step is left.
START_SECONDS = 600.0
STOP_SECONDS = 120.0
# How long a child in the helper tests below that does not end early would run by itself. It is killed after half a
# second; the rest is room for a Mac that stalls in between.
CHILD_SECONDS = 60.0


def console_script(name: str) -> Callable[[], None]:
    """What the installed command calls, found through its entry point."""
    (entry_point,) = importlib.metadata.entry_points(group="console_scripts", name=name)
    return entry_point.load()


def is_wrapped(main: Callable[[], None]) -> bool:
    return getattr(main, "_graceful_shutdown_wrapped", False)


@pytest.mark.parametrize("command", sorted(ADAPTERS))
def test_the_command_stops_gracefully_exactly_when_the_mflux_command_does(command: str) -> None:
    """Bug: an adapter's main() loses its @graceful_stop line, so SIGTERM kills that command in the middle of a step
    on an mflux whose own command finishes the step."""
    plain = is_wrapped(console_script(ADAPTERS[command].plain_command))
    # Without this check, a mark mflux renames would read as "not wrapped" on both sides.
    assert plain == MFLUX_STOPS_GRACEFULLY
    assert is_wrapped(console_script(command)) == plain


# A stand-in with the one method this package calls, so the test of each command below runs on every mflux (0.24.0 has
# no such module). The comparison above and the SIGTERM test use mflux's own, where it has one.
A_GRACEFUL_SHUTDOWN = """
calls = []


class GracefulShutdown:
    @classmethod
    def cli_entrypoint(cls, main):
        def wrapper():
            calls.append("enter")
            main()
            calls.append("exit")

        return wrapper
"""


@pytest.fixture(autouse=True)
def the_module_mflux_has() -> Iterator[None]:
    """Bug: a test leaves its own graceful_shutdown in sys.modules or on mflux.cli, and a later test runs on that."""

    def loaded() -> tuple[object, object]:
        return sys.modules.get(GRACEFUL_SHUTDOWN), vars(mflux.cli).get("graceful_shutdown")

    before = loaded()
    yield
    assert loaded() == before


@pytest.fixture
def write_graceful_shutdown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Callable[[str], object]]:
    """mflux.cli without a graceful_shutdown module, until the test calls this with the source of one. Whatever was
    loaded before is put back afterwards."""
    folder = tmp_path / "mflux-cli"
    folder.mkdir()
    places = ((sys.modules, GRACEFUL_SHUTDOWN), (vars(mflux.cli), "graceful_shutdown"))
    before = [names.pop(name, None) for names, name in places]
    monkeypatch.setattr(mflux.cli, "__path__", [str(folder)])
    yield (folder / "graceful_shutdown.py").write_text
    for (names, name), module in zip(places, before, strict=True):
        names.pop(name, None)
        if module is not None:
            names[name] = module


def a_main() -> None:
    """A command's main() for graceful_stop to wrap."""


def test_an_mflux_without_graceful_shutdown_leaves_main_as_it_is(
    write_graceful_shutdown: Callable[[str], object],
) -> None:
    """Bug: graceful_stop imports mflux's module with no fallback, so both commands fail at import on mflux 0.24.0,
    which does not have it."""
    assert _core.graceful_stop(a_main) is a_main


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("import a_module_nobody_has", "a_module_nobody_has"),
        ("from mflux.utils.exceptions import NoSuchError", "NoSuchError"),
        ("", "GracefulShutdown"),
    ],
    ids=["missing-module", "missing-name", "missing-class"],
)
def test_a_graceful_shutdown_that_does_not_import_is_not_hidden(
    write_graceful_shutdown: Callable[[str], object], source: str, message: str
) -> None:
    """Bug: the fallback catches every ModuleNotFoundError (or every ImportError), so on an mflux that has the module
    but can't import it, or that renamed the class, both commands lose the graceful stop and nothing says so."""
    write_graceful_shutdown(f"{source}\n")
    with pytest.raises(ImportError, match=message):
        _core.graceful_stop(a_main)


@pytest.mark.parametrize("command", sorted(ADAPTERS))
def test_the_command_runs_inside_mfluxs_graceful_shutdown(
    write_graceful_shutdown: Callable[[str], object], command: str
) -> None:
    """Bug: an adapter's main() loses its @graceful_stop line. This also shows on an mflux without the module, where the
    comparison with mflux's command above finds neither of the two wrapped."""
    write_graceful_shutdown(A_GRACEFUL_SHUTDOWN)
    calls = importlib.import_module(GRACEFUL_SHUTDOWN).calls
    (entry_point,) = importlib.metadata.entry_points(group="console_scripts", name=command)
    # The decorator ran when the adapter was imported, so run the adapter's code again, as a second module that nothing
    # else sees.
    spec = importlib.util.find_spec(entry_point.module)
    assert spec is not None and spec.loader is not None
    adapter_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter_module)
    vars(adapter_module)["run"] = lambda adapter: calls.append(adapter.command)
    getattr(adapter_module, entry_point.attr)()
    assert calls == ["enter", command, "exit"]


@contextmanager
def running(argv: list[str], stderr: Path) -> Iterator[subprocess.Popen[bytes]]:
    """A Python child with its stderr in a file; it is killed on the way out if it still runs."""
    with (
        stderr.open("wb") as errors,
        subprocess.Popen([sys.executable, *argv], stdout=subprocess.PIPE, stderr=errors) as child,
    ):
        try:
            yield child
        finally:
            child.kill()  # does nothing to a child that has ended; leaving the `with` waits for it


def read_until(child: subprocess.Popen[bytes], line: str, seconds: float, stderr: Path) -> bytes:
    """The child's output up to and including `line`; fails, with the child's stderr, when the child ends or `seconds`
    pass before it."""
    assert child.stdout is not None
    deadline = time.monotonic() + seconds
    output = b""
    while f"{line}\n".encode() not in output:
        remaining = deadline - time.monotonic()
        ready = remaining > 0 and select.select([child.stdout], [], [], remaining)[0]
        chunk = os.read(child.stdout.fileno(), 4096) if ready else b""
        assert chunk, (
            f"the child {'ended' if ready else 'ran out of time'} before {line!r}; it printed {output[-500:]!r}; its "
            f"stderr:\n{stderr.read_text()}"
        )
        output += chunk
    return output


def stopped_run(argv: list[str], stderr: Path, *, stop_seconds: float = STOP_SECONDS) -> tuple[list[str], int]:
    """Sends SIGTERM to a Python child once it prints IN_THE_SECOND_STEP. Returns the lines it printed after that one,
    and its exit status."""
    with running(argv, stderr) as child:
        output = read_until(child, IN_THE_SECOND_STEP, START_SECONDS, stderr)
        child.send_signal(signal.SIGTERM)
        try:
            output += child.communicate(timeout=stop_seconds)[0]
        except subprocess.TimeoutExpired as exc:
            raise AssertionError(
                f"the child still ran {stop_seconds} s after the signal; it printed {exc.output!r}; its stderr:\n"
                f"{stderr.read_text()}"
            ) from None
    return output.decode().split(f"{IN_THE_SECOND_STEP}\n")[1].splitlines(), child.returncode


@pytest.mark.parametrize(
    "goes_on",
    [
        "print('something else ' * 500, flush=True)",  # keeps the pipe full: there is always more to read
        "time.sleep(1)",
    ],
    ids=["prints-something-else", "is-silent"],
)
def test_a_child_that_never_prints_the_line_runs_out_of_time(tmp_path: Path, goes_on: str) -> None:
    """Bug: read_until looks at the time only when the child is silent, so a child that keeps printing something else
    holds the test for as long as it prints; or it waits for output without a limit, so a silent child holds it."""
    source = f"""
import sys, time
print("the reason", file=sys.stderr, flush=True)
print("started", flush=True)
end = time.monotonic() + {CHILD_SECONDS}
while time.monotonic() < end:
    {goes_on}
"""
    stderr = tmp_path / "stderr.txt"
    with running(["-c", source], stderr) as child:
        read_until(child, "started", START_SECONDS, stderr)
        with pytest.raises(AssertionError, match=r"(?s)ran out of time before 'never printed'.*stderr:\s+the reason"):
            read_until(child, "never printed", 0.5, stderr)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("import sys; sys.exit('the reason')", "the child ended before"),
        (
            "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('the reason', file=sys.stderr, flush=True); "
            f"print({IN_THE_SECOND_STEP!r}, flush=True); time.sleep({CHILD_SECONDS})",
            "the child still ran 0.5 s after the signal",
        ),
    ],
    ids=["ends-too-early", "goes-on-after-the-signal"],
)
def test_a_failed_child_shows_its_stderr(tmp_path: Path, source: str, message: str) -> None:
    """Bug: the failure leaves out the child's stderr, so a traceback there is lost with the temporary folder; or the
    wait after the signal has the start's limit, so a child that ignores the signal holds the test that long."""
    with pytest.raises(AssertionError, match=rf"(?s){message}.*stderr:\s+the reason"):
        stopped_run(["-c", source], tmp_path / "stderr.txt", stop_seconds=0.5)


@pytest.mark.skipif(
    not MFLUX_STOPS_GRACEFULLY,
    reason="this mflux has no mflux.cli.graceful_shutdown (0.24.0 does not), so SIGTERM ends its commands at once",
)
@pytest.mark.parametrize("command", sorted(ADAPTERS))
def test_sigterm_finishes_the_step_and_prints_the_stop_and_the_memory_once(command: str, tmp_path: Path) -> None:
    """Bug: what the installed command calls runs outside mflux's GracefulShutdown (its @graceful_stop line is gone),
    so SIGTERM kills it in the middle of the step and it prints neither line; or run() lets the stop through as well
    as printing it, and the line comes twice; or run() deletes the preview of a run that stops. mflux's in_loop raises
    before it calls the in-loop callbacks, so the step the run stops at gives no preview. The exit status is signal 15
    in every case."""
    image, preview = tmp_path / "out.png", tmp_path / "preview.png"
    argv = ["--prompt", "x", "--seed", "1", "--steps", "5", "--width", "64", "--height", "64", "--output", str(image)]
    stderr = tmp_path / "stderr.txt"
    script = [__file__, str(tmp_path / "mlx-taef-cache")]
    lines, status = stopped_run([*script, command, *argv, "--taef-preview", str(preview)], stderr)
    assert [line.partition(":")[0] for line in lines] == [
        SECOND_STEP_WENT_ON,
        "Stopping image generation at step 2/5 (SIGTERM)",
        "Peak MLX memory",
    ], stderr.read_text()
    assert status == -signal.SIGTERM, stderr.read_text()
    assert not image.exists()
    assert preview.read_text() == "preview of step 1\n"


class WaitingFakeZImage(LoopingFakeZImage):
    """A LoopingFakeZImage whose second step prints a line once its noise is computed, and goes on when the signal has
    arrived (or, if none does, when the time runs out)."""

    def denoise(self, *, config: Config, **kwargs: Any) -> None:
        # Only the script below builds this class, on an mflux that has the module.
        from mflux.callbacks.shutdown_state import ShutdownState

        scheduler_step = config.scheduler.step

        def step(*, timestep: int, **step_kwargs: Any) -> Any:
            if timestep == 1:
                print(IN_THE_SECOND_STEP, flush=True)
                # Half the parent's limit: a run no signal reaches goes on, and the test sees what it printed.
                deadline = time.monotonic() + STOP_SECONDS / 2
                while not ShutdownState.is_requested() and time.monotonic() < deadline:
                    time.sleep(0.01)
                print(SECOND_STEP_WENT_ON)
            return scheduler_step(timestep=timestep, **step_kwargs)

        config.scheduler.step = step
        super().denoise(config=config, **kwargs)


class WritingFakeLivePreview(FakeLivePreview):
    """A FakeLivePreview that adds a line to the preview file for each step it is called in, so the parent can read
    which steps had a preview."""

    def call_in_loop(self, **kwargs: Any) -> None:
        super().call_in_loop(**kwargs)
        with self.save_to.open("a") as preview:
            preview.write(f"preview of step {kwargs['t'] + 1}\n")


def no_taef_download(*args: Any, **kwargs: Any) -> Path:
    raise AssertionError("the SIGTERM test's child reached mlx-taef's download")


if __name__ == "__main__":
    # The arguments are a folder of the test, for mlx-taef's cache, then the command and its own arguments.
    _, cache_root, *sys.argv = sys.argv
    # conftest.py does not run in this process, so nothing else keeps it from real weights or the preview decoder.
    z_image_generate.ZImage = z_image_turbo_generate.ZImage = WaitingFakeZImage
    _core.LivePreviewCallback = WritingFakeLivePreview
    # As in conftest.py: if the real callback is built after all, it finds no decoder in the user's cache and gets none.
    mlx_taef.download.CACHE_ROOT = Path(cache_root)
    mlx_taef.download.get_or_convert = no_taef_download
    # mflux's battery check runs pmset; a laptop on a low battery would stop the run.
    BatterySaver._get_battery_percentage = lambda self: None
    console_script(sys.argv[0])()
