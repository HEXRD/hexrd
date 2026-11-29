"""Base class for imageseries"""

from typing import Any

import numpy as np

from .load.framecache import ImageSeriesAdapter
from .imageseriesabc import ImageSeriesABC, RegionType


class ImageSeries(ImageSeriesABC):
    """collection of images

    Basic sequence class with additional properties for image shape and
    metadata (possibly None).
    """

    def __init__(self, adapter: 'ImageSeriesAdapter | ImageSeries') -> None:
        """Build FrameSeries from adapter instance

        *adapter* - object instance based on abstract Sequence class with
        properties for image shape, data type and metadata.
        """
        self._adapter = adapter

    def __getitem__(self, key):
        return self._adapter[key]

    def __len__(self):
        return len(self._adapter)

    def __iter__(self):
        return self._adapter.__iter__()

    @property
    def dtype(self):
        return self._adapter.dtype

    @property
    def shape(self):
        return self._adapter.shape

    @property
    def metadata(self):
        return self._adapter.metadata

    def get_region(self, frame_idx: int, region: RegionType) -> np.ndarray:
        return self._adapter.get_region(frame_idx, region)

    def set_option(self, key: str, value: Any):
        self._adapter.set_option(key, value)

    def option_values(self) -> dict:
        if not hasattr(self._adapter, 'option_values'):
            # There are no options
            return {}

        return self._adapter.option_values()


def unwrap_image_series(series: Any) -> Any:
    """Expose the adapter only when frame reads delegate to it without processing."""
    if isinstance(series, ImageSeries) and type(series).__getitem__ is ImageSeries.__getitem__:
        return series._adapter
    return series
