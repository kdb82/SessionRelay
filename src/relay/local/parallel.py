"""Running independent API calls side by side (plan D36).

A capture's time is almost all waiting on Jev and the distiller. Calls that do not depend on
each other are sent together, at most WORKERS at a time, and their results come back in the
order the calls were given, so the caller's output is the same as when they ran one by one.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

WORKERS = 8  # calls in flight at once; a rate-limited Jev request waits and retries (jev.py)


def run_all[T](calls: list[Callable[[], T]]) -> list[T]:
    """Each call's result, in the order of `calls`. When calls fail, the error of the earliest
    one that failed is raised, and calls that have not started are dropped."""
    if WORKERS <= 1:
        return [call() for call in calls]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(call) for call in calls]
        try:
            return [future.result() for future in futures]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
