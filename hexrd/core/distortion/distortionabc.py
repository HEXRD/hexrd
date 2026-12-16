import abc
from collections.abc import Mapping

import numpy as np


class DistortionABC(metaclass=abc.ABCMeta):
    maptype: str | None = None
    requires_origin = False
    params: np.ndarray

    @property
    def valid_pixels(self) -> np.ndarray | None:
        return None

    @abc.abstractmethod
    def apply(self, xy_in):
        """Apply distortion mapping"""
        raise NotImplementedError

    @abc.abstractmethod
    def apply_inverse(self, xy_in):
        """Apply inverse distortion mapping"""
        raise NotImplementedError

    def config_parameters(self) -> np.ndarray | Mapping[str, object]:
        """Return the parameters written to an instrument configuration."""
        return self.params

    def apply_to_pixel_corners(
        self, corners: np.ndarray, centers: np.ndarray, *, origin: np.ndarray
    ) -> np.ndarray:
        """Map pixel corners for angular sizing of an origin-aware distortion."""
        raise NotImplementedError(
            'origin-aware distortions must implement pixel corner mapping'
        )
