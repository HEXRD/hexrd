"""Shared checks for the HEDM legacy YAML study overlays."""
from collections.abc import Sequence
from operator import attrgetter
from pathlib import Path

import numpy as np
import pytest

from hexrd.hedm import config
from .common import test_data


def hedm_studies(path: Path, yaml: str, section: str) -> list:
    path.write_text(yaml % test_data)
    return [getattr(root, section) for root in config.open(path)]


def assert_study_values(studies: Sequence, field: str, expected: dict[int, object]) -> None:
    """Check the same config property across study overlays, including read errors."""
    read = attrgetter(field)
    for index, value in expected.items():
        if isinstance(value, type) and issubclass(value, Exception):
            with pytest.raises(value):
                read(studies[index])
        else:
            np.testing.assert_equal(read(studies[index]), value, err_msg=f'study {index}: {field}')
