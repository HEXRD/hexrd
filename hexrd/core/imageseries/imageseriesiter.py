"""Bounded frame iteration for adapters with a known acquisition length."""

from collections.abc import Iterator, Sequence
from copy import copy
from typing import Any, TypeVar

_Frame = TypeVar('_Frame')


class ImageSeriesIterator(Iterator[_Frame]):
    def __init__(self, iterable: Sequence[_Frame]) -> None:
        self._iterable = iterable
        self._remaining: Iterator[int] = iter(range(len(iterable)))

    def __getstate__(self) -> dict[str, Any]:
        # Earlier readers consume the saved list with pop(0).
        return {**self.__dict__, '_remaining': list(copy(self._remaining))}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._remaining = iter(state['_remaining'])

    def __next__(self) -> _Frame:
        try:
            return self._iterable[next(self._remaining)]
        except IndexError:
            raise StopIteration from None


class _BoundedFrameIteration(Sequence):
    def __iter__(self) -> ImageSeriesIterator:
        return ImageSeriesIterator(self)
