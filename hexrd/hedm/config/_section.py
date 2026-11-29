"""On-demand views of settings in a legacy HEDM RootConfig."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, TYPE_CHECKING, TypeVar, overload

from hexrd.core.config.config import Config
from hexrd.core.config.utils import null

if TYPE_CHECKING:
    from hexrd.core.config.root import RootConfig


class Section(Config):
    prefix: str
    _cfg: RootConfig

    def read(self, name: str, default: Any = null) -> Any:
        return self._cfg.get(f'{self.prefix}:{name}', default)


_T = TypeVar('_T', covariant=True)
_S = TypeVar('_S', bound=Section)


class Setting(Protocol[_T]):
    """Static type of a read-only configuration property."""
    @overload
    def __get__(self, obj: None, owner: type, /) -> property: ...
    @overload
    def __get__(self, obj: Section, owner: type | None = None, /) -> _T: ...


def setting(name: str, default: Any = null, *, pair: bool = False,
            valid: Callable[[Any], bool] | None = None, requirement: str = '') -> Setting[Any]:
    def read(section: Section) -> Any:
        value = section.read(name, default)
        if valid is not None and not valid(value):
            raise RuntimeError(f'"{section.prefix}:{name}" {requirement}, got "{value}"')
        return [value, value] if pair and isinstance(value, (int, float)) else value

    return property(read)


def subsection(cls: type[_S]) -> Setting[_S]:
    return property(lambda section: cls(section._cfg))
