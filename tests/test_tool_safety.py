"""Tests for the safe-execution wrapper around the tool registry.

Covers:

- Input-size validation (cells, string length, depth, scalar caps).
- Happy-path round-trip through the subprocess pool.
- Wall-clock timeout.
- Memory-cap breach.
- Unknown-tool handling.

The subprocess-based tests rely on ``fork`` so that the worker inherits
the parent's in-test ``@tool_spec`` registrations. Fork is preferred
only on Linux (see ``tool_safety._DEFAULT_MP_CONTEXT``); on macOS and
Windows these tests are skipped. The tests of a worker's start-up force
``spawn`` and call a tool of the package instead, so they run everywhere.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict, Field

from process_improve.config import ENV_VAR_NAMES, settings
from process_improve.tool_safety import (
    _DEFAULT_MP_CONTEXT,
    ToolInputInvalidError,
    ToolInputTooLargeError,
    ToolMemoryExceededError,
    ToolResultTooLargeError,
    ToolSafetyError,
    ToolTimeoutError,
    _apply_memory_limit,
    _count_numeric_leaves,
    _default_mp_context,
    _lookup_input_model,
    _terminate_workers,
    _validate_against_model,
    _worker_run,
    get_pool,
    safe_execute_tool_call,
    shutdown_pool,
    validate_input,
)
from process_improve.tool_spec import _TOOL_REGISTRY, _check_result_size, execute_tool_call, tool_spec

# Subprocess tests in this file register @tool_spec tools inline; those
# registrations only survive into the worker when the pool is forked.
# ``tool_safety`` forks only on Linux builds with the GIL, so skip elsewhere.
_skip_if_not_linux = pytest.mark.skipif(
    _DEFAULT_MP_CONTEXT is None or _DEFAULT_MP_CONTEXT.get_start_method() != "fork",
    reason="Subprocess safety tests require a fork-based pool (Linux, with the GIL)",
)


# ---------------------------------------------------------------------------
# Synthetic tools registered only for these tests. Fork inherits the registry,
# so the worker process sees them without any extra plumbing.
# ---------------------------------------------------------------------------


class _EchoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: float


@tool_spec(
    name="_safety_test_echo",
    description="Return the input unchanged. Test-only.",
    input_model=_EchoInput,
)
def _safety_test_echo(spec: _EchoInput) -> dict:
    return {"value": spec.value}


class _SleepInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seconds: float


@tool_spec(
    name="_safety_test_sleep",
    description="Sleep for the given number of seconds. Test-only.",
    input_model=_SleepInput,
)
def _safety_test_sleep(spec: _SleepInput) -> dict:
    time.sleep(spec.seconds)
    return {"slept": spec.seconds}


class _MemoryBombInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    megabytes: int


@tool_spec(
    name="_safety_test_memory_bomb",
    description="Allocate the given number of megabytes. Test-only.",
    input_model=_MemoryBombInput,
)
def _safety_test_memory_bomb(spec: _MemoryBombInput) -> dict:
    # Allocate a NumPy array to force a real RSS increase.
    size = int(spec.megabytes) * 1024 * 1024 // 8
    _ = np.zeros(size, dtype=np.float64)
    return {"allocated_mb": spec.megabytes}


class _BusyLoopInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


@tool_spec(
    name="_safety_test_busy_loop",
    description="Spin on the CPU forever. Test-only.",
    input_model=_BusyLoopInput,
)
def _safety_test_busy_loop(spec: _BusyLoopInput) -> dict:
    while True:
        pass


def _pid_alive(pid: int) -> bool:
    """Return True if a process with *pid* still exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.fixture(autouse=True)
def _ensure_registered() -> None:
    """Test tools must live in the registry so fork children can see them."""
    assert "_safety_test_echo" in _TOOL_REGISTRY
    assert "_safety_test_sleep" in _TOOL_REGISTRY
    assert "_safety_test_memory_bomb" in _TOOL_REGISTRY


@pytest.fixture(autouse=True)
def _cleanup_pool() -> None:
    yield
    shutdown_pool()


# ---------------------------------------------------------------------------
# validate_input: synchronous, in-process
# ---------------------------------------------------------------------------


class TestValidateInput:
    def test_accepts_small_payload(self) -> None:
        validate_input({"x": [1, 2, 3], "name": "hi"})

    def test_rejects_non_dict(self) -> None:
        with pytest.raises(ToolInputInvalidError):
            validate_input([1, 2, 3])  # type: ignore[arg-type]

    def test_rejects_oversized_array(self) -> None:
        with pytest.raises(ToolInputTooLargeError) as exc_info:
            validate_input({"data": list(range(100))}, max_cells=10)
        assert exc_info.value.code == "input_too_large"
        assert exc_info.value.details["limit"] == 10

    def test_rejects_long_string(self) -> None:
        with pytest.raises(ToolInputTooLargeError):
            validate_input({"name": "x" * 100}, max_string=10)

    def test_rejects_excess_depth(self) -> None:
        deeply: dict = {"a": {}}
        cur = deeply["a"]
        for _ in range(15):
            cur["nested"] = {}
            cur = cur["nested"]
        with pytest.raises(ToolInputTooLargeError):
            validate_input(deeply, max_depth=5)

    def test_rejects_excess_scalar_cap(self) -> None:
        with pytest.raises(ToolInputTooLargeError) as exc_info:
            validate_input({"n_components": 10_000})
        assert exc_info.value.details["key"] == "n_components"

    def test_booleans_not_counted_against_scalar_caps(self) -> None:
        # bool is a subclass of int; caps should not fire for it.
        validate_input({"n_components": True})

    def test_nested_strings_checked(self) -> None:
        with pytest.raises(ToolInputTooLargeError):
            validate_input({"batch": [{"label": "x" * 200}]}, max_string=10)


# ---------------------------------------------------------------------------
# _validate_against_model + _lookup_input_model: SEC-04, synchronous, in-process
#
# The legacy bespoke ``validate_against_schema`` JSON-schema walker was
# removed alongside the legacy ``input_schema=`` parameter (ENG-04 / ENG-10
# cleanup). Validation now lives on the pydantic ``BaseModel`` attached to
# each tool: types, bounds, enums, ``required`` fields, and "no unknown keys"
# (via ``ConfigDict(extra="forbid")``) all come from ``model_validate``. The
# tests below pin that surface through the helpers ``safe_execute_tool_call``
# actually uses.
# ---------------------------------------------------------------------------


class _DemoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: list[float] = Field(..., min_length=3, max_length=5)
    n_components: int = Field(..., ge=1)
    conf_level: float = Field(0.95, ge=0.8, le=0.999)
    method: str | None = Field(None, pattern="^[ab]$")
    name: str | None = None


class TestValidateAgainstModel:
    def test_valid_input_passes(self) -> None:
        _validate_against_model(
            "demo",
            {"data": [1, 2, 3], "n_components": 2, "conf_level": 0.95, "method": "a"},
            _DemoInput,
        )

    def test_missing_required_rejected(self) -> None:
        with pytest.raises(ToolInputInvalidError, match="n_components"):
            _validate_against_model("demo", {"data": [1, 2, 3]}, _DemoInput)

    def test_unknown_key_rejected(self) -> None:
        with pytest.raises(ToolInputInvalidError, match="bogus"):
            _validate_against_model("demo", {"data": [1, 2, 3], "n_components": 2, "bogus": 1}, _DemoInput)

    def test_wrong_type_rejected(self) -> None:
        with pytest.raises(ToolInputInvalidError, match="n_components"):
            _validate_against_model("demo", {"data": [1, 2, 3], "n_components": "two"}, _DemoInput)

    def test_below_minimum_rejected(self) -> None:
        with pytest.raises(ToolInputInvalidError, match="greater than or equal to 1"):
            _validate_against_model("demo", {"data": [1, 2, 3], "n_components": 0}, _DemoInput)

    def test_above_maximum_rejected(self) -> None:
        with pytest.raises(ToolInputInvalidError, match=r"less than or equal to 0\.999"):
            _validate_against_model(
                "demo",
                {"data": [1, 2, 3], "n_components": 2, "conf_level": 2.0},
                _DemoInput,
            )

    def test_too_few_items_rejected(self) -> None:
        with pytest.raises(ToolInputInvalidError, match="at least 3 items"):
            _validate_against_model("demo", {"data": [1, 2], "n_components": 2}, _DemoInput)

    def test_too_many_items_rejected(self) -> None:
        with pytest.raises(ToolInputInvalidError, match="at most 5 items"):
            _validate_against_model("demo", {"data": [1, 2, 3, 4, 5, 6], "n_components": 2}, _DemoInput)

    def test_bad_enum_rejected(self) -> None:
        with pytest.raises(ToolInputInvalidError, match="method"):
            _validate_against_model("demo", {"data": [1, 2, 3], "n_components": 2, "method": "z"}, _DemoInput)

    def test_explicit_null_for_optional_allowed(self) -> None:
        _validate_against_model(
            "demo",
            {"data": [1, 2, 3], "n_components": 2, "name": None},
            _DemoInput,
        )

    def test_lookup_input_model_unknown_returns_none(self) -> None:
        assert _lookup_input_model("definitely_not_a_registered_tool") is None

    def test_lookup_input_model_known_returns_model(self) -> None:
        model = _lookup_input_model("_safety_test_echo")
        assert model is not None
        assert issubclass(model, BaseModel)
        assert "value" in model.model_fields


# ---------------------------------------------------------------------------
# _terminate_workers: SEC-02 helper, no real subprocesses (runs everywhere)
# ---------------------------------------------------------------------------


class _FakeProc:
    """A multiprocessing.Process double recording terminate()/kill() calls.

    ``alive`` is a list of booleans consumed by successive ``is_alive()`` calls
    (first in the terminate loop, then after ``join`` in the kill loop).
    """

    def __init__(self, alive: list[bool]) -> None:
        self._alive = alive
        self.terminated = False
        self.killed = False

    def is_alive(self) -> bool:
        return self._alive.pop(0) if self._alive else False

    def terminate(self) -> None:
        self.terminated = True

    def join(self, timeout: float | None = None) -> None:
        pass

    def kill(self) -> None:
        self.killed = True


class _FakePool:
    def __init__(self, procs: list[_FakeProc]) -> None:
        self._processes = dict(enumerate(procs))


#: Applying an address-space limit is checked in a child process, never in the test
#: runner. RLIMIT_AS starts at infinity here, and lowering it is permitted while raising
#: it back is not ("not allowed to raise maximum limit"), so a `finally` that restores
#: the original silently fails and leaves the runner capped for the rest of the session.
#: Worse for a test: once the cap is in place, asserting that the function applied it is
#: satisfied whether or not the function did anything. A child process sheds the limit on
#: exit, so the assertion means what it says.
_CAP_MB = 1024 * 1024  # 1 TB: a real change from infinity, far above anything in use.
#: What the child may map or unmap between measuring its address space and reading the limit.
_MAPPING_DRIFT = 16 * 1024 * 1024


def _address_space_in_child(body: str) -> dict:
    """Run `body` in a fresh interpreter and return the JSON dict it prints."""
    # Assembled by concatenation, not by interpolating into an indented f-string: only
    # the first line of an interpolated block picks up the surrounding indent, which
    # leaves `textwrap.dedent` nothing in common to strip and the child with an
    # IndentationError.
    source = "import json, resource\n" + textwrap.dedent(body).strip() + "\nprint(json.dumps(result))\n"
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", source], capture_output=True, text=True, check=True, encoding="locale"
    )
    return json.loads(completed.stdout)


def _platform_allows_lowering_address_space() -> bool:
    """Report whether a plain `setrlimit` works here, independent of the code under test.

    Probing separately keeps the skip honest: if this returns True and the function under
    test still leaves the limit alone, that is a real failure rather than a platform quirk.
    """
    probe = _address_space_in_child(
        f"""
        cap = {_CAP_MB} * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
            result = {{"allowed": True}}
        except (ValueError, OSError):
            result = {{"allowed": False}}
        """
    )
    return bool(probe["allowed"])


class TestTerminateWorkers:
    def test_no_processes_attr_is_noop(self) -> None:
        # A pool object without a _processes table is handled gracefully.
        _terminate_workers(object())  # type: ignore[arg-type]

    def test_empty_process_table_is_noop(self) -> None:
        _terminate_workers(_FakePool([]))  # type: ignore[arg-type]

    def test_alive_worker_is_terminated_then_killed(self) -> None:
        # Still alive after terminate() + join -> escalate to kill().
        proc = _FakeProc(alive=[True, True])
        _terminate_workers(_FakePool([proc]))  # type: ignore[arg-type]
        assert proc.terminated
        assert proc.killed

    def test_terminate_suffices_when_worker_exits(self) -> None:
        # Alive at first, dead after terminate() -> no kill().
        proc = _FakeProc(alive=[True, False])
        _terminate_workers(_FakePool([proc]))  # type: ignore[arg-type]
        assert proc.terminated
        assert not proc.killed

    def test_already_dead_worker_untouched(self) -> None:
        proc = _FakeProc(alive=[False, False])
        _terminate_workers(_FakePool([proc]))  # type: ignore[arg-type]
        assert not proc.terminated
        assert not proc.killed

    def test_cpython_pool_still_exposes_processes_attribute(self) -> None:
        """SEC-31 (#280) regression guard.

        ``_terminate_workers`` reaches into ``ProcessPoolExecutor._processes``
        to enumerate workers it can ``terminate()`` / ``kill()`` after a
        timeout. That attribute is a CPython implementation detail; if a
        future Python release renames it, the blanket ``contextlib.suppress``
        in ``_terminate_workers`` would silently degrade the timeout
        guarantee back to the pre-SEC-02 behavior (a runaway worker would
        keep a CPU after ``ToolTimeoutError``).

        Asserting the attribute exists at the supported Python versions
        means a future upgrade fails CI loudly instead of regressing
        invisibly.
        """
        from concurrent.futures import ProcessPoolExecutor

        pool = ProcessPoolExecutor(max_workers=1)
        try:
            assert hasattr(pool, "_processes"), (
                "ProcessPoolExecutor lost the _processes attribute on this "
                "Python version. Update _terminate_workers in tool_safety.py "
                "before bumping the supported Python range."
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------------
# Subprocess-based tests
# ---------------------------------------------------------------------------


class TestSafeExecuteToolCall:
    """The default path forks a worker; tests that never reach a worker run on every OS."""

    @_skip_if_not_linux
    def test_happy_path_round_trip(self) -> None:
        result = safe_execute_tool_call("_safety_test_echo", {"value": 42}, timeout=10)
        assert result == {"value": 42}

    @_skip_if_not_linux
    def test_unknown_tool_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown tool"):
            safe_execute_tool_call("no_such_tool", {}, timeout=5)

    def test_input_validation_runs_before_subprocess(self) -> None:
        with pytest.raises(ToolInputTooLargeError):
            safe_execute_tool_call(
                "_safety_test_echo",
                {"value": 1, "extra": list(range(10_000))},
                timeout=10,
                max_cells=100,
            )

    def test_schema_violation_rejected_before_subprocess(self) -> None:
        # SEC-04: wrong type for a declared parameter is rejected synchronously,
        # before any worker runs.
        with pytest.raises(ToolInputInvalidError):
            safe_execute_tool_call("_safety_test_echo", {"value": "not-a-number"}, timeout=10)

    def test_schema_unknown_key_rejected_before_subprocess(self) -> None:
        # Pydantic ``extra="forbid"`` rejects undeclared keys; the error message
        # references the extra-forbidden discriminator and the offending key.
        with pytest.raises(ToolInputInvalidError, match="extra_forbidden"):
            safe_execute_tool_call("_safety_test_echo", {"value": 1, "rogue": 2}, timeout=10)

    @_skip_if_not_linux
    def test_a_result_over_the_limit_is_refused_in_the_worker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The worker refuses it, and the error comes back whole across the process boundary (#1682)."""
        monkeypatch.setenv(ENV_VAR_NAMES["max_result_chars"], "5")
        settings.reload()
        try:
            with pytest.raises(ToolResultTooLargeError) as exc_info:
                safe_execute_tool_call("_safety_test_echo", {"value": 42}, timeout=10)
        finally:
            monkeypatch.undo()
            settings.reload()
        assert exc_info.value.to_dict()["error"] == "result_too_large"
        assert exc_info.value.details == {"tool_name": "_safety_test_echo", "size": 14, "max_result_chars": 5}

    @_skip_if_not_linux
    def test_timeout_raises_structured_error(self) -> None:
        with pytest.raises(ToolTimeoutError) as exc_info:
            safe_execute_tool_call("_safety_test_sleep", {"seconds": 5}, timeout=0.2)
        assert exc_info.value.code == "timeout"
        assert exc_info.value.details["tool_name"] == "_safety_test_sleep"
        assert exc_info.value.details["stage"] == "tool"

    @_skip_if_not_linux
    def test_timeout_force_terminates_runaway_worker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # SEC-02: a CPU-bound runaway must actually be killed on timeout, not
        # left spinning. The default path now runs each call in a PRIVATE pool
        # (audit fix: the shared module pool was not thread-safe), so capture
        # the worker pids at teardown time via _terminate_workers and confirm
        # they are gone afterwards.
        seen_pids: list[int] = []

        def capture_and_terminate(pool) -> None:
            seen_pids.extend(getattr(pool, "_processes", None) or {})
            _terminate_workers(pool)

        monkeypatch.setattr("process_improve.tool_safety._terminate_workers", capture_and_terminate)

        with pytest.raises(ToolTimeoutError):
            safe_execute_tool_call("_safety_test_busy_loop", {}, timeout=0.3)

        assert seen_pids, "expected at least one worker process"
        deadline = time.time() + 5
        while time.time() < deadline and any(_pid_alive(p) for p in seen_pids):
            time.sleep(0.05)
        assert not any(_pid_alive(p) for p in seen_pids), "runaway worker still alive after timeout"

    @_skip_if_not_linux
    def test_default_path_uses_a_private_per_call_pool(self) -> None:
        # SEC-03 + audit fix: each default-path call runs in its own fresh
        # worker (clean process-global state), and never touches the shared
        # module-level pool, so concurrent calls cannot tear down each
        # other's workers.
        from process_improve import tool_safety as ts

        ts.shutdown_pool()
        result = safe_execute_tool_call("_safety_test_echo", {"value": 1}, timeout=10)
        assert result == {"value": 1}
        assert ts._pool_state is None

    def test_error_has_json_serialisable_dict(self) -> None:
        err: ToolSafetyError = ToolTimeoutError("boom", details={"tool_name": "x", "timeout": 1})
        payload = err.to_dict()
        assert payload["error"] == "timeout"
        assert payload["message"] == "boom"
        assert payload["details"]["timeout"] == 1

    @pytest.mark.slow
    def test_a_spawned_worker_start_up_is_not_counted_in_the_tool_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A call that does no work passes a 1 s tool timeout, although its worker takes longer to start (#1130).

        ``spawn`` is the start method on macOS and Windows: each call's worker starts an interpreter
        and imports the package and its tools, which took 2 to 5 s on fast machines. The tool, the
        repeated median of three points, takes milliseconds once the worker has started, so 1 s, a
        tenth of the default timeout, is a generous bound on it. The test uses a tool of the
        package because a spawned worker does not see the tools this file registers.
        """
        from process_improve import tool_safety as ts

        monkeypatch.setattr(ts, "_DEFAULT_MP_CONTEXT", multiprocessing.get_context("spawn"))
        result = safe_execute_tool_call("repeated_median", {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.1, 5.9]}, timeout=1.0)
        assert result["n"] == 3

    def test_a_worker_that_does_not_start_in_time_is_ended(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A spawned worker still importing when its start-up time runs out is terminated, as a runaway tool is."""
        from process_improve import tool_safety as ts

        workers: list[multiprocessing.Process] = []

        def capture_and_terminate(pool) -> None:
            workers.extend((getattr(pool, "_processes", None) or {}).values())
            _terminate_workers(pool)

        monkeypatch.setattr(ts, "_DEFAULT_MP_CONTEXT", multiprocessing.get_context("spawn"))
        monkeypatch.setattr(ts, "_WORKER_STARTUP_TIMEOUT_S", 0.05)
        monkeypatch.setattr(ts, "_terminate_workers", capture_and_terminate)
        with pytest.raises(ToolTimeoutError, match="did not run") as exc_info:
            safe_execute_tool_call("repeated_median", {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.1, 5.9]}, timeout=10)

        assert exc_info.value.details["stage"] == "startup"
        assert workers, "expected the worker process that was starting"
        for worker in workers:
            worker.join(timeout=5)
            # The pool's own thread joins the worker it finds dead, and may be the one to reap it. Until that
            # thread has noted the exit code, multiprocessing reads "already reaped" as "still running": for a
            # few milliseconds is_alive() is true of a worker that is gone (seen on Python 3.11, once in 100).
            deadline = time.monotonic() + 5
            while worker.is_alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not worker.is_alive(), "a worker that did not start in time is still alive"
            assert worker.exitcode, "and it was ended, not left to finish"

    def test_a_worker_that_dies_while_starting_is_not_blamed_on_the_memory_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The memory cap is applied once a worker has started, so a death before that names the start-up (#1130)."""
        from process_improve import tool_safety as ts

        monkeypatch.setattr(ts, "_pool_initializer", os._exit)  # the worker exits with the memory cap as its code
        with pytest.raises(ToolSafetyError, match="died while starting, before the memory limit applies") as exc_info:
            safe_execute_tool_call("repeated_median", {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.1, 5.9]}, memory_mb=1)
        assert exc_info.type is ToolSafetyError, "not ToolMemoryExceededError"
        assert exc_info.value.details == {"tool_name": "repeated_median", "stage": "startup"}

    @_skip_if_not_linux
    @pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_AS is POSIX-only")
    def test_memory_cap_kills_runaway_worker(self) -> None:
        # Ask for far more memory than the cap allows; the subprocess should die.
        with pytest.raises(ToolMemoryExceededError) as exc_info:
            safe_execute_tool_call(
                "_safety_test_memory_bomb",
                {"megabytes": 2048},
                timeout=10,
                memory_mb=128,
            )
        assert exc_info.value.code == "memory_exceeded"


class TestForkHoldsTheWarningsLock:
    """No other thread holds the warnings lock at the instant this module forks a worker.

    From Python 3.14 every warning takes one lock for the whole process. A worker forked while
    another thread held it inherited it held, and hung at its first warning.
    """

    @staticmethod
    def _taken_by_another_thread(lock: object) -> bool:
        """Say whether another thread fails to take *lock* within a tenth of a second."""
        taken: list[bool] = []

        def take_and_release() -> None:
            taken.append(lock.acquire(timeout=0.1))
            if taken[0]:
                lock.release()

        thread = threading.Thread(target=take_and_release)
        thread.start()
        thread.join()
        return not taken[0]

    def test_the_lock_is_held_from_before_the_fork_until_after_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from process_improve import tool_safety as ts

        lock = threading.RLock()  # a stand-in, so the hooks run on every Python version
        monkeypatch.setattr(warnings, "_lock", lock, raising=False)
        monkeypatch.setattr(ts._forking_a_worker, "active", True, raising=False)
        ts._hold_warnings_lock()
        try:
            assert self._taken_by_another_thread(lock)
        finally:
            ts._release_warnings_lock()
        assert not self._taken_by_another_thread(lock)

    def test_other_forks_leave_the_lock_alone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from process_improve import tool_safety as ts

        lock = threading.RLock()
        monkeypatch.setattr(warnings, "_lock", lock, raising=False)
        monkeypatch.setattr(ts._forking_a_worker, "active", False, raising=False)
        ts._hold_warnings_lock()
        assert not self._taken_by_another_thread(lock)
        ts._release_warnings_lock()  # releases nothing, and so does not raise

    @_skip_if_not_linux
    @pytest.mark.skipif(not hasattr(warnings, "_lock"), reason="Python 3.13 and earlier have no warnings lock")
    def test_a_worker_forked_while_another_thread_holds_the_lock_runs(self) -> None:
        """The worker hung until its timeout when it inherited the other thread's lock."""
        holding = threading.Event()

        def hold_the_lock() -> None:
            with warnings._lock:
                holding.set()
                time.sleep(1.0)

        holder = threading.Thread(target=hold_the_lock)
        holder.start()
        holding.wait()
        try:
            result = safe_execute_tool_call("_safety_test_echo", {"value": 1}, timeout=10)
        finally:
            holder.join()
        assert result == {"value": 1}


# ---------------------------------------------------------------------------
# Lower-level helpers, exercised in-process
# ---------------------------------------------------------------------------


class TestHelpers:
    """Direct tests for the internal building blocks."""

    def test_count_numeric_leaves_rejects_excess_depth(self) -> None:
        """_count_numeric_leaves raises once nesting exceeds max_depth."""
        nested: dict = {"a": {"b": {"c": {"d": 1}}}}
        with pytest.raises(ToolInputTooLargeError):
            _count_numeric_leaves(nested, depth=0, max_depth=2)

    def test_count_numeric_leaves_counts_scalars(self) -> None:
        assert _count_numeric_leaves({"x": [1, 2], "y": 3}, depth=0, max_depth=10) == 3
        assert _count_numeric_leaves("a string", depth=0, max_depth=10) == 0

    @pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_AS is POSIX-only")
    def test_apply_memory_limit_applies_the_cap_it_was_given(self) -> None:
        """The cap reaches RLIMIT_AS, checked in a child process.

        The body used to call `_apply_memory_limit` and assert nothing, so it passed
        whether or not the limit was applied. It cannot be checked in the runner: see the
        note on `_address_space_in_child`.
        """
        if not _platform_allows_lowering_address_space():
            pytest.skip("this environment does not permit lowering RLIMIT_AS")

        observed = _address_space_in_child(
            f"""
            from process_improve.tool_safety import _address_space_in_use, _apply_memory_limit
            mapped = _address_space_in_use()
            _apply_memory_limit({_CAP_MB})
            result = {{"soft": resource.getrlimit(resource.RLIMIT_AS)[0], "mapped": mapped}}
            """
        )

        assert observed["soft"] - _CAP_MB * 1024 * 1024 == pytest.approx(observed["mapped"], abs=_MAPPING_DRIFT)

    def test_worker_run_dispatches_to_registry(self) -> None:
        """_worker_run executes a registered tool in the current process."""
        assert _worker_run("_safety_test_echo", {"value": 99}) == {"value": 99}

    @pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_AS is POSIX-only")
    def test_pool_initializer_warms_registry_and_applies_the_cap(self) -> None:
        """Both halves of what `_pool_initializer` promises, checked in a child process.

        The body used to assert neither, so it passed even if the initializer discovered
        nothing and set no limit.
        """
        if not _platform_allows_lowering_address_space():
            pytest.skip("this environment does not permit lowering RLIMIT_AS")

        observed = _address_space_in_child(
            f"""
            from process_improve.tool_safety import _pool_initializer
            from process_improve.tool_spec import _TOOL_REGISTRY
            from process_improve.tool_safety import _address_space_in_use
            _pool_initializer({_CAP_MB})
            result = {{
                "soft": resource.getrlimit(resource.RLIMIT_AS)[0],
                "mapped": _address_space_in_use(),
                "n_tools": len(_TOOL_REGISTRY),
                "has_known_tool": "robust_regression" in _TOOL_REGISTRY,
            }}
            """
        )

        # The cap is counted from what the imports mapped, so they do not eat into it.
        assert observed["soft"] - _CAP_MB * 1024 * 1024 == pytest.approx(observed["mapped"], abs=_MAPPING_DRIFT)
        assert observed["n_tools"] > 0
        assert observed["has_known_tool"]

    def test_get_pool_returns_cached_instance(self) -> None:
        """Repeated get_pool calls with the same memory cap reuse one pool.

        Workers start on the first submit, so building the pool needs no fork and runs everywhere.
        """
        first = get_pool(memory_mb=256)
        second = get_pool(memory_mb=256)
        assert first is second

    def test_get_pool_follows_the_settings_cap_and_shuts_down(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without a cap, get_pool uses settings.max_memory_mb; a new cap replaces the pool, and shutdown clears it."""
        from process_improve import tool_safety as ts

        monkeypatch.setattr(settings, "max_memory_mb", 300)
        first = get_pool()
        assert ts._pool_state == (first, 300)
        replaced = get_pool(memory_mb=400)
        assert replaced is not first
        assert ts._pool_state == (replaced, 400)
        shutdown_pool()
        assert ts._pool_state is None
        shutdown_pool()  # a second shutdown is a no-op
        assert ts._pool_state is None

    @pytest.mark.parametrize(
        ("context", "start_method"),
        [
            pytest.param(None, None, id="platform-default"),
            pytest.param(multiprocessing.get_context("spawn"), "spawn", id="spawn"),
        ],
    )
    def test_create_pool_uses_the_module_context(
        self, monkeypatch: pytest.MonkeyPatch, context: object, start_method: str | None
    ) -> None:
        """The pool takes the module's preferred context, or the platform default when there is none."""
        from process_improve import tool_safety as ts

        monkeypatch.setattr(ts, "_DEFAULT_MP_CONTEXT", context)
        pool = ts._create_pool(128, max_workers=2)
        try:
            expected = start_method or multiprocessing.get_context().get_start_method()
            assert pool._mp_context.get_start_method() == expected
            assert pool._max_workers == 2
            assert pool._initargs == (128,)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def test_pool_initializer_warms_the_registry_then_applies_the_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """In-process twin of the child-process test above: the cap it applies is the one it was given."""
        from process_improve import tool_safety as ts

        applied: list[int] = []
        monkeypatch.setattr(ts, "_apply_memory_limit", applied.append)
        ts._pool_initializer(256)
        assert applied == [256]
        assert "robust_regression" in _TOOL_REGISTRY


class _FakeResource:
    """Stand-in for the POSIX ``resource`` module, recording the limits it is asked to set."""

    RLIMIT_AS = 9

    def __init__(self, error: type[Exception] | None = None) -> None:
        self.error = error
        self.calls: list[tuple[int, tuple[int, int]]] = []

    def setrlimit(self, which: int, limits: tuple[int, int]) -> None:
        self.calls.append((which, limits))
        if self.error is not None:
            raise self.error("not permitted here")


class TestApplyMemoryLimitInProcess:
    """`_apply_memory_limit` against a stand-in ``resource`` module, so it runs on every OS."""

    def test_the_cap_is_set_on_the_address_space(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The cap is what the process has mapped plus the budget, so imports do not count against it."""
        from process_improve import tool_safety as ts

        fake = _FakeResource()
        monkeypatch.setitem(sys.modules, "resource", fake)
        monkeypatch.setattr(ts, "_address_space_in_use", lambda: 1000)
        _apply_memory_limit(256)
        cap = 1000 + 256 * 1024 * 1024
        assert fake.calls == [(_FakeResource.RLIMIT_AS, (cap, cap))]

    def test_the_address_space_in_use_is_read_or_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Linux reports the mapped address space; without ``/proc`` (macOS) it is 0 and the cap is the budget."""
        from process_improve import tool_safety as ts

        assert (ts._address_space_in_use() > 0) == sys.platform.startswith("linux")

        def no_proc(*_: object, **__: object) -> None:
            raise FileNotFoundError

        monkeypatch.setattr(ts.Path, "read_text", no_proc)
        assert ts._address_space_in_use() == 0

    @pytest.mark.parametrize("error", [ValueError, OSError], ids=["value-error", "os-error"])
    def test_a_sandbox_that_refuses_the_limit_is_tolerated(
        self, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
    ) -> None:
        """Some sandboxes forbid setrlimit; the attempt is made and the refusal swallowed."""
        fake = _FakeResource(error)
        monkeypatch.setitem(sys.modules, "resource", fake)
        _apply_memory_limit(64)
        assert len(fake.calls) == 1

    def test_without_the_resource_module_it_is_a_no_op(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Windows has no ``resource`` module: the cap is skipped rather than raising ImportError."""
        monkeypatch.setitem(sys.modules, "resource", None)
        assert _apply_memory_limit(64) is None


class TestDefaultMpContext:
    """The worker start method is chosen per platform."""

    @pytest.mark.parametrize("platform", ["win32", "darwin"])
    def test_fork_is_not_used_off_linux(self, platform: str) -> None:
        assert _default_mp_context(platform) is None

    def test_linux_forks_where_fork_exists(self) -> None:
        context = _default_mp_context("linux", free_threaded=False)
        if "fork" in multiprocessing.get_all_start_methods():
            assert context is not None
            assert context.get_start_method() == "fork"
        else:
            assert context is None

    def test_a_free_threaded_build_forks_from_a_server(self) -> None:
        """Forking a free-threaded process from one thread deadlocked the child on another thread's lock."""
        context = _default_mp_context("linux", free_threaded=True)
        if "forkserver" in multiprocessing.get_all_start_methods():
            assert context is not None
            assert context.get_start_method() == "forkserver"
        else:
            assert context is None

    def test_the_build_decides_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "_is_gil_enabled", lambda: False, raising=False)
        context = _default_mp_context("linux")
        assert context is None or context.get_start_method() == "forkserver"

    def test_linux_without_fork_falls_back_to_the_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def no_fork(method: str | None = None) -> object:
            raise ValueError(f"cannot find context for {method!r}")

        monkeypatch.setattr(multiprocessing, "get_context", no_fork)
        assert _default_mp_context("linux") is None


# ---------------------------------------------------------------------------
# safe_execute_tool_call with an in-process executor: runs on every OS
# ---------------------------------------------------------------------------

#: A stub executor outcome that leaves the future unresolved, so ``result`` times out.
_NEVER = object()


class _StubExecutor:
    """An executor whose futures resolve as the test says, without running anything.

    ``outcome`` is the value the tool call's future returns, an exception it raises, or ``_NEVER``.
    ``ready`` is the same for any other task: the no-op that waits for a fresh worker to start.
    """

    def __init__(self, outcome: object, ready: object = None) -> None:
        self.outcome = outcome
        self.ready = ready
        self.submitted: list[tuple] = []
        self.shutdowns: list[dict[str, bool]] = []

    def submit(self, fn: object, *args: object) -> Future:
        self.submitted.append((fn, *args))
        outcome = self.outcome if fn is _worker_run else self.ready
        future: Future = Future()
        if isinstance(outcome, BaseException):
            future.set_exception(outcome)
        elif outcome is not _NEVER:
            future.set_result(outcome)
        return future

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        self.shutdowns.append({"wait": wait, "cancel_futures": cancel_futures})


class TestSafeExecuteWithAnInProcessExecutor:
    """Every outcome of the worker future, mapped to its structured error, without a subprocess."""

    def test_a_thread_executor_runs_the_tool(self) -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            result = safe_execute_tool_call("_safety_test_echo", {"value": 42}, timeout=10, executor=executor)
        assert result == {"value": 42}

    def test_an_unknown_tool_reaches_the_worker_and_raises_there(self) -> None:
        """No input model to check it against, so the worker's own "Unknown tool" error comes back."""
        with ThreadPoolExecutor(max_workers=1) as executor, pytest.raises(ValueError, match="Unknown tool"):
            safe_execute_tool_call("no_such_tool", {}, timeout=10, executor=executor)

    @pytest.mark.parametrize(
        ("outcome", "error", "message"),
        [
            pytest.param(
                _NEVER, ToolTimeoutError, r"^Tool '_safety_test_echo' exceeded 0\.01s timeout$", id="no-answer"
            ),
            pytest.param(
                BrokenProcessPool("worker gone"),
                ToolMemoryExceededError,
                r"^Tool '_safety_test_echo' worker died \(likely exceeded memory limit of 64 MB\)$",
                id="worker-died",
            ),
            pytest.param(
                MemoryError(),
                ToolMemoryExceededError,
                r"^Tool '_safety_test_echo' exceeded memory limit of 64 MB$",
                id="allocation-failed",
            ),
        ],
    )
    def test_a_failed_future_becomes_a_structured_error(
        self, outcome: object, error: type[ToolSafetyError], message: str
    ) -> None:
        """The caller's executor is used as given and never shut down: its owner keeps it."""
        executor = _StubExecutor(outcome)
        with pytest.raises(error, match=message) as exc_info:
            safe_execute_tool_call(
                "_safety_test_echo",
                {"value": 1},
                timeout=0.01,
                memory_mb=64,
                executor=executor,  # type: ignore[arg-type]
            )
        assert exc_info.value.details["tool_name"] == "_safety_test_echo"
        assert executor.submitted == [(_worker_run, "_safety_test_echo", {"value": 1}, settings.max_result_chars)]
        assert executor.shutdowns == []

    def test_the_default_path_builds_and_tears_down_a_private_pool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The memory cap comes from settings; the per-call pool is terminated and shut down after use."""
        from process_improve import tool_safety as ts

        pool = _StubExecutor({"value": 3})
        built_with: list[int] = []
        terminated: list[object] = []
        monkeypatch.setattr(settings, "max_memory_mb", 512)
        monkeypatch.setattr(ts, "_create_pool", lambda memory_mb: built_with.append(memory_mb) or pool)
        monkeypatch.setattr(ts, "_terminate_workers", terminated.append)

        assert safe_execute_tool_call("_safety_test_echo", {"value": 3}) == {"value": 3}
        assert built_with == [512]
        assert terminated == [pool]
        assert pool.shutdowns == [{"wait": False, "cancel_futures": True}]

    def test_the_default_timeout_comes_from_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without a timeout argument, the wait is settings.tool_timeout."""
        from process_improve import tool_safety as ts

        monkeypatch.setattr(settings, "tool_timeout", 0.01)
        monkeypatch.setattr(ts, "_create_pool", lambda _memory_mb: _StubExecutor(_NEVER))
        with pytest.raises(ToolTimeoutError, match=r"exceeded 0\.01s timeout") as exc_info:
            safe_execute_tool_call("_safety_test_echo", {"value": 1})
        assert exc_info.value.details == {"tool_name": "_safety_test_echo", "timeout": 0.01, "stage": "tool"}

    def test_a_slow_worker_start_is_not_counted_in_the_tool_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A worker that takes longer to start than the tool may run still runs the tool (#1130).

        The thread pool's initializer stands in for a spawned worker's start-up and imports: the
        tool's 0.2 s starts only once the worker is ready, so the 0.5 s start-up does not use it.
        """
        from process_improve import tool_safety as ts

        def slow_starting_pool(_memory_mb: int) -> ThreadPoolExecutor:
            return ThreadPoolExecutor(max_workers=1, initializer=time.sleep, initargs=(0.5,))

        monkeypatch.setattr(ts, "_create_pool", slow_starting_pool)
        assert safe_execute_tool_call("_safety_test_echo", {"value": 5}, timeout=0.2) == {"value": 5}

    def test_a_worker_that_does_not_start_in_time_is_refused_before_the_tool_runs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The start-up has its own time limit, and its error says the tool never started; the worker is ended."""
        from process_improve import tool_safety as ts

        pool = _StubExecutor({"value": 1}, ready=_NEVER)
        terminated: list[object] = []
        monkeypatch.setattr(ts, "_WORKER_STARTUP_TIMEOUT_S", 0.01)
        monkeypatch.setattr(ts, "_create_pool", lambda _memory_mb: pool)
        monkeypatch.setattr(ts, "_terminate_workers", terminated.append)

        message = (
            r"^Tool '_safety_test_echo' did not run: its worker process took more than 0\.01s to start\. "
            r"Start-up is timed apart from the tool's 10s timeout, which had not begun\.$"
        )
        with pytest.raises(ToolTimeoutError, match=message) as exc_info:
            safe_execute_tool_call("_safety_test_echo", {"value": 1}, timeout=10)
        assert exc_info.value.code == "timeout"
        assert exc_info.value.details == {"tool_name": "_safety_test_echo", "timeout": 0.01, "stage": "startup"}
        assert [task[0] for task in pool.submitted] == [ts._worker_ready]
        assert terminated == [pool]
        assert pool.shutdowns == [{"wait": False, "cancel_futures": True}]


class TestResultLimit:
    """``execute_tool_call`` refuses a result longer than ``settings.max_result_chars`` (#1682)."""

    @pytest.fixture(autouse=True)
    def _reset_settings(self) -> None:
        settings.reload()
        yield
        settings.reload()

    def test_a_result_at_the_limit_is_returned(self) -> None:
        settings.max_result_chars = len('{"value":42.0}')
        assert execute_tool_call("_safety_test_echo", {"value": 42}) == {"value": 42}

    def test_a_result_one_character_over_the_limit_is_refused(self) -> None:
        settings.max_result_chars = len('{"value":42.0}') - 1
        with pytest.raises(ToolResultTooLargeError, match=r"max_result_chars=13\. Ask for less") as exc_info:
            execute_tool_call("_safety_test_echo", {"value": 42})
        assert exc_info.value.details == {"tool_name": "_safety_test_echo", "size": 14, "max_result_chars": 13}

    def test_the_worker_takes_the_caller_s_limit(self) -> None:
        """A spawned worker reads only the environment, so the parent passes its limit (#1713)."""
        with pytest.raises(ToolResultTooLargeError):
            _worker_run("_safety_test_echo", {"value": 42}, 5)
        assert settings.max_result_chars == 5

    def test_a_result_that_is_not_json_is_left_to_the_caller(self) -> None:
        settings.max_result_chars = 1
        _check_result_size("any", {(1, 2): 3})  # a key that is not a string: not measured, not refused

    @pytest.mark.slow
    def test_the_default_holds_the_largest_full_factorial(self) -> None:
        factors = [{"name": f"factor_number_{i:02d}_abcd", "low": 100.5, "high": 205.25} for i in range(15)]
        result = execute_tool_call("generate_design", {"factors": factors, "design_type": "full_factorial"})
        assert result["n_runs"] == 2**15 + 3
