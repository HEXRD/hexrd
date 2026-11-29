"""Read and write legacy HEDM configuration documents and their study overlays."""

from __future__ import annotations

from builtins import open as open_file
from collections.abc import Sequence
from itertools import accumulate
from pathlib import Path
from typing import Any

import yaml

from hexrd.core.config import config as config, material as material, root, utils


def open(file_name: str | Path | None = None) -> list[root.RootConfig]:
    """Read one configuration per document, inheriting settings from earlier studies."""
    documents: list[Any]
    if file_name is None:
        documents = [{}]
    else:
        if not Path(file_name).is_file():
            raise ValueError(f'Config file not found: "{file_name}"')
        with open_file(file_name) as stream:
            documents = list(accumulate(yaml.safe_load_all(stream), utils.merge_dicts))
    return [root.RootConfig(document) for document in documents]


def save(config_list: Sequence[root.RootConfig], file_name: str | Path) -> None:
    documents = [cfg._cfg for cfg in config_list]
    with open_file(file_name, 'w') as stream:
        if len(documents) > 1:
            yaml.safe_dump_all(documents, stream)
        else:
            yaml.safe_dump(documents, stream)
