"""Stage HEDM result files beside their destinations until their writers finish."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import io
from pathlib import Path
from shutil import copymode
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from hexrd.hedm._progress import check_cancelled

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer


class ResultStream(io.BufferedWriter):
    def __init__(self, path: Path) -> None:
        super().__init__(io.FileIO(path, 'w'))

    def write(self, data: ReadableBuffer) -> int:
        check_cancelled()
        return super().write(data)


@contextmanager
def staged_results(*paths: str | Path) -> Iterator[tuple[Path, ...]]:
    targets = [Path(p).resolve() for p in paths]
    with ExitStack() as stack:
        for target in targets:
            if target.is_dir():
                raise IsADirectoryError(target)
            target.parent.mkdir(parents=True, exist_ok=True)
        files = tuple(Path(stack.enter_context(TemporaryDirectory(dir=target.parent))) / Path(path).name
                      for target, path in zip(targets, paths, strict=True))
        yield files
        check_cancelled()
        with ExitStack() as rollback:
            for file, target in zip(files, targets, strict=True):
                if target.exists():
                    copymode(target, file)
                    if len(files) > 1:
                        previous = file.with_name('previous-' + file.name)
                        try:
                            previous.hardlink_to(target)
                        except OSError:
                            target.replace(previous)
                        rollback.callback(previous.replace, target)
                elif len(files) > 1:
                    rollback.callback(target.unlink, missing_ok=True)
                file.replace(target)
            rollback.pop_all()
