from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, Future
from typing import TypeVar
import os


def distribute_tasks(num_tasks: int, max_workers: int | None = None) -> list[tuple[int, int]]:
    """Divide tasks into balanced, nonempty [start, stop) ranges."""
    if max_workers is None:
        max_workers = os.cpu_count() or 1
    size, remainder = divmod(num_tasks, max_workers)
    result = []
    start = 0
    for i in range(min(num_tasks, max_workers)):
        stop = start + size + (i < remainder)
        result.append((start, stop))
        start = stop
    return result


_Input = TypeVar('_Input')
_Output = TypeVar('_Output')


def map_buffered(pool: Executor, read: Callable[[_Input], _Output],
                 items: Iterable[_Input], limit: int) -> Iterator[_Output]:
    """Yield ordered results while keeping at most limit reads in flight."""
    pending: deque[Future[_Output]] = deque()
    for item in items:
        pending.append(pool.submit(read, item))
        if len(pending) >= limit:
            yield pending.popleft().result()
    for future in pending:
        yield future.result()
