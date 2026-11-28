"""Compatibility access to fit-grains settings in legacy RootConfig objects."""

import logging
import os
from pathlib import Path
from typing import Any, Callable

from hexrd.core.config.config import Config
from hexrd.core.config.utils import get_exclusion_parameters, null

logger = logging.getLogger('hexrd.config')


def _setting(
    name: str,
    default: Any = null,
    *,
    pair: bool = False,
    valid: Callable[[Any], bool] | None = None,
    requirement: str = '',
) -> property:
    def read(config: Config) -> Any:
        key = 'fit_grains:' + name
        value = config._cfg.get(key, default)
        if valid is not None and not valid(value):
            raise RuntimeError(f'"{key}" {requirement}, got "{value}"')
        return [value, value] if pair and isinstance(value, (int, float)) else value

    return property(read)


class ToleranceConfig(Config):
    eta = _setting('tolerance:eta', pair=True)
    omega = _setting('tolerance:omega', pair=True)
    tth = _setting('tolerance:tth', pair=True)


class FitGrainsConfig(Config):
    do_fit = _setting('do_fit', True)
    npdiv = _setting('npdiv', 2)
    threshold = _setting('threshold')
    refit = _setting(
        'refit',
        None,
        pair=True,
        valid=lambda v: v is None or isinstance(v, (int, float, list)),
        requirement='must be None, a scalar, or a list',
    )
    skip_on_estimate = _setting(
        'skip_on_estimate',
        False,
        valid=lambda v: v in (True, False),
        requirement='must be true or false',
    )
    fit_only = _setting(
        'fit_only',
        False,
        valid=lambda v: v in (True, False),
        requirement='must be true or false',
    )
    tth_max = _setting(
        'tth_max',
        True,
        valid=lambda v: isinstance(v, bool) or (isinstance(v, (int, float)) and v > 0),
        requirement='must be > 0, true, or false',
    )

    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg)
        self._reset_exclusions, self._exclusion_parameters = get_exclusion_parameters(
            cfg, 'fit_grains'
        )

    @property
    def logfile(self) -> Path:
        return self.parent.analysis_dir / 'fit-grains.log'

    @property
    def grains_file(self) -> Path:
        return self.parent.analysis_dir / 'grains.out'

    @property
    def reset_exclusions(self) -> bool:
        return self._reset_exclusions

    @property
    def exclusion_parameters(self) -> Any:
        return self._exclusion_parameters

    @property
    def estimate(self) -> str | None:
        path = self._cfg.get('fit_grains:estimate', None)
        if path is not None:
            if not os.path.isabs(path):
                path = os.path.join(self.parent.working_dir, path)
            if os.path.isfile(path):
                return path
            logger.warning('"fit_grains:estimate": "%s" does not exist', path)
        return None

    @property
    def tolerance(self) -> ToleranceConfig:
        return ToleranceConfig(self._cfg)
