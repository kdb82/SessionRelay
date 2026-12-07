import threading
import time

import pytest

from relay.local import parallel
from relay.local.parallel import run_all


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch):
    """Tests run with one worker (tests/conftest.py); these ask for more."""
    return lambda count: monkeypatch.setattr(parallel, "WORKERS", count)


def test_no_calls_gives_no_results():
    assert run_all([]) == []


def test_results_come_back_in_the_order_of_the_calls(workers):
    workers(4)
    second_ran = threading.Event()

    def first():
        assert second_ran.wait(5), "the second call never ran while the first was waiting"
        return "first"

    def second():
        second_ran.set()
        return "second"

    assert run_all([first, second]) == ["first", "second"]


def test_calls_run_at_the_same_time(workers):
    workers(3)
    together = threading.Barrier(3, timeout=5)  # breaks unless three calls are in flight at once
    assert sorted(run_all([together.wait] * 3)) == [0, 1, 2]


def test_never_more_calls_in_flight_than_workers(workers):
    workers(2)
    lock = threading.Lock()
    in_flight = most = 0

    def call():
        nonlocal in_flight, most
        with lock:
            in_flight += 1
            most = max(most, in_flight)
        time.sleep(0.01)
        with lock:
            in_flight -= 1

    run_all([call] * 8)
    assert most <= 2


def test_one_worker_runs_the_calls_in_order_on_the_calling_thread(workers):
    workers(1)
    seen: list[tuple[int, threading.Thread]] = []
    run_all([lambda n=n: seen.append((n, threading.current_thread())) for n in range(3)])
    assert seen == [(n, threading.current_thread()) for n in range(3)]


def test_the_first_error_is_raised_and_calls_not_yet_started_are_dropped(workers):
    workers(2)
    ran: list[int] = []

    def fail():
        raise RuntimeError("boom")

    def slow(n: int):
        time.sleep(0.01)
        ran.append(n)

    with pytest.raises(RuntimeError, match="^boom$"):
        run_all([fail] + [lambda n=n: slow(n) for n in range(50)])
    assert len(ran) < 50


def test_the_error_raised_is_the_earliest_call_that_failed(workers):
    workers(2)
    later_failed = threading.Event()

    def earlier():
        assert later_failed.wait(5)
        raise RuntimeError("earlier")

    def later():
        later_failed.set()
        raise RuntimeError("later")

    with pytest.raises(RuntimeError, match="^earlier$"):
        run_all([earlier, later])
