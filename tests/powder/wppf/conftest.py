from collections.abc import Iterator

import numba
import pytest


@pytest.fixture(scope='module', autouse=True)
def peak_profile_threads() -> Iterator[None]:
    """Keep parallel peak calculations inexpensive for the small test spectra."""
    previous = numba.get_num_threads()
    numba.set_num_threads(min(2, previous))
    try:
        yield
    finally:
        numba.set_num_threads(previous)
