import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from threadpoolctl import threadpool_limits


@pytest.fixture(scope='session', autouse=True)
def blas_threads() -> Iterator[None]:
    # The small matrices in the tests also run inside outer worker pools.
    with threadpool_limits(limits=1, user_api='blas'):
        yield


@pytest.fixture(scope='session')
def example_repo_path() -> Path:
    repo_path = os.environ.get('HEXRD_EXAMPLE_REPO_PATH')
    if not repo_path:
        pytest.fail('Environment variable HEXRD_EXAMPLE_REPO_PATH not set!')
    return Path(repo_path).resolve()


@pytest.fixture(scope='session')
def test_dir() -> Path:
    return Path(__file__).resolve().parent


@pytest.fixture(scope='session')
def test_data_dir(test_dir: Path) -> Path:
    return test_dir / 'data'
