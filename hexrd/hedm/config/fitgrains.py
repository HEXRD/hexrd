"""Compatibility access to fit-grains settings in legacy RootConfig objects."""

import logging
import os
from pathlib import Path
from typing import Any

from hexrd.core.config.config import Config
from hexrd.core.config.utils import get_exclusion_parameters
from hexrd.hedm.config._section import Section, Setting, setting, subsection

logger = logging.getLogger('hexrd.config')


def _flag(name: str) -> Setting[bool]:
    return setting(name, False, valid=lambda v: v in (True, False), requirement='must be true or false')


class ToleranceConfig(Section):
    prefix = 'fit_grains:tolerance'
    eta: Setting[list[float]] = setting('eta', pair=True)
    omega: Setting[list[float]] = setting('omega', pair=True)
    tth: Setting[list[float]] = setting('tth', pair=True)


class FitGrainsConfig(Section):
    prefix = 'fit_grains'
    tolerance = subsection(ToleranceConfig)
    do_fit: Setting[bool] = setting('do_fit', True)
    npdiv: Setting[int] = setting('npdiv', 2)
    threshold: Setting[float] = setting('threshold')
    refit: Setting[list[float] | None] = setting(
        'refit',
        None,
        pair=True,
        valid=lambda v: v is None or isinstance(v, (int, float, list)),
        requirement='must be None, a scalar, or a list',
    )
    skip_on_estimate = _flag('skip_on_estimate')
    fit_only = _flag('fit_only')
    tth_max: Setting[float | bool] = setting(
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
    def grains_file(self) -> Path:
        return self._cfg.analysis_dir / 'grains.out'

    @property
    def logfile(self) -> Path:
        return self.parent.analysis_dir / 'fit-grains.log'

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
