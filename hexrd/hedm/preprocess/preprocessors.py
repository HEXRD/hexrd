import logging
import os
import time
from functools import cached_property
from typing import Any, Optional, Union, Sequence

import h5py
from numpy.typing import NDArray
from numpy import float32

from hexrd.core import imageseries
from hexrd.core.imageseries.baseclass import ImageSeries
from hexrd.core.imageseries.omega import OmegaWedges
from hexrd.core.imageseries.process import ProcessedImageSeries
from hexrd.hedm.preprocess.profiles import (
    Eiger_Arguments,
    Dexelas_Arguments,
    HexrdPPScript_Arguments,
)

logger = logging.getLogger(__name__)


class PP_Base:
    PROCFMT: Optional[str] = None

    def __init__(
        self,
        fname: str,
        omw: OmegaWedges,
        panel_opts: list,
        frame_start: int = 0,
        style: str = "npz",
        **kwargs: Any,
    ) -> None:
        self.fname = fname
        self.omwedges = omw
        self.panel_opts = panel_opts
        self.frame_start = frame_start
        self.style = style
        self.use_frame_list = False
        self.raw: ImageSeries

    def _open_raw(self, format: str, **options: Any) -> None:
        self.raw = imageseries.open(self.fname, format, **options)
        self.use_frame_list = self.nframes != len(self.raw)
        logger.info(
            f"\nFile found at:      {self.fname}\n"
            f"  File contains:    {len(self.raw)} frames\n"
            f"  Frames requested: {self.nframes}\n"
            f"  Skipping first:   {self.frame_start} frames"
        )

    @property
    def oplist(self) -> list:
        return self.panel_opts

    @property
    def framelist(self) -> Sequence[int]:
        return range(self.frame_start, self.nframes + self.frame_start)

    @property
    def nframes(self) -> int:
        return self.omwedges.nframes

    @property
    def omegas(self) -> NDArray:
        return self.omwedges.omegas

    def processed(self) -> ProcessedImageSeries:
        return ProcessedImageSeries(self.raw, self.oplist, frame_list=self.framelist if self.use_frame_list else None)

    def _attach_metadata(self, metadata: dict) -> None:
        metadata["omega"] = self.omegas

    def save_processed(
        self, name: str, threshold: int, output_dir: Optional[str] = None
    ) -> None:
        if output_dir is None:
            output_dir = os.getcwd()
        else:
            os.mkdir(output_dir)

        # add omegas
        pims = self.processed()
        self._attach_metadata(pims.metadata)
        cache = f"{name}-cachefile." + f"{self.style}"
        imageseries.write(
            pims,
            "dummy",
            self.PROCFMT,
            style=self.style,
            threshold=threshold,
            cache_file=cache,
        )
        logger.info(f"Frame cache saved to {os.path.join(output_dir, cache)}.")


class PP_Eiger(PP_Base):
    """PP_Eiger"""

    PROCFMT = "frame-cache"

    def __init__(
        self,
        fname: str,
        omw: OmegaWedges,
        panel_opts: list | None = None,
        frame_start: int = 0,
        style: str = "npz",
        eiger_stream_v2_threshold: str = "threshold_1",
        eiger_stream_v2_multiplier: float = 1.0,
    ) -> None:
        super().__init__(
            fname=fname,
            omw=omw,
            panel_opts=[] if panel_opts is None else panel_opts,
            frame_start=frame_start,
            style=style,
        )
        self._open_raw(self.rawfmt)
        self.eiger_stream_v2_threshold = eiger_stream_v2_threshold
        self.eiger_stream_v2_multiplier = eiger_stream_v2_multiplier

        if self.is_eiger_stream_v2:
            logger.info(
                "Eiger stream v2 file format detected. Threshold setting is: "
                + self.eiger_stream_v2_threshold
            )
            if self.eiger_stream_v2_threshold == "man_diff":
                logger.info(
                    f"Eiger stream v2 multiplier is: {self.eiger_stream_v2_multiplier}"
                )

            self.raw.set_option('threshold_setting', self.eiger_stream_v2_threshold)
            self.raw.set_option('multiplier', self.eiger_stream_v2_multiplier)

    @cached_property
    def rawfmt(self) -> str:
        with h5py.File(self.fname) as stream:
            is_v2 = stream.attrs.get('version') == 'CHESS_EIGER_STREAM_V2'
        return 'eiger-stream-v2' if is_v2 else 'eiger-stream-v1'

    @property
    def is_eiger_stream_v2(self) -> bool:
        return self.rawfmt == 'eiger-stream-v2'


class PP_Dexela(PP_Base):
    """PP_Dexela"""

    PROCFMT = "frame-cache"

    RAWPATH = "/imageseries"
    DARKPCTILE = 50

    def __init__(
        self,
        fname: str,
        omw: OmegaWedges,
        panel_opts: list,
        panel_id: str,
        frame_start: int = 0,
        style: str = "npz",
        raw_format: str = "hdf5",
        dark: NDArray | float32 | None = None,
    ) -> None:
        super().__init__(
            fname=fname,
            omw=omw,
            panel_opts=panel_opts,
            frame_start=frame_start,
            style=style,
        )

        self.rawfmt = "hdf5"

        self._panel_id = panel_id
        fmt = raw_format.lower()
        self._open_raw(fmt, **({'path': self.RAWPATH} if fmt == 'hdf5' else {}))
        self._dark = dark

    def _attach_metadata(self, metadata: dict) -> None:
        super()._attach_metadata(metadata)
        metadata["panel_id"] = self.panel_id

    @property
    def panel_id(self) -> str:
        return self._panel_id

    @property
    def oplist(self) -> list:
        return [('dark', self.dark)] + self.panel_opts

    @property
    def dark(self, nframes: int = 100) -> Union[NDArray, float32]:
        """Build and return dark image"""
        if self._dark is None:
            usenframes = min(nframes, self.nframes)
            logger.info(f"Building dark images using {usenframes} frames...")

            start = time.time()
            self._dark = imageseries.stats.median(self.raw, nframes=usenframes)
            elapsed = time.time() - start
            logger.info(f"Done building background (dark) image. Took {elapsed} sec.")

        return self._dark


def preprocess(args: HexrdPPScript_Arguments) -> None:
    """Write frame caches for the selected detector profile and rotation wedge."""
    if not isinstance(args, (Eiger_Arguments, Dexelas_Arguments)):
        raise AttributeError(f"Unknown argument type: {type(args)}")
    wedge = imageseries.omega.OmegaWedges(args.num_frames)
    wedge.addwedge(args.ome_start, args.ome_end, args.num_frames)
    if isinstance(args, Eiger_Arguments):
        processor = PP_Eiger(
            fname=args.file_name, omw=wedge, frame_start=args.start_frame, style=args.style,
            eiger_stream_v2_threshold=args.eiger_stream_v2_threshold,
            eiger_stream_v2_multiplier=args.eiger_stream_v2_multiplier,
        )
        processor.save_processed(args.output, args.threshold)
    else:
        for file_name in args.file_names:
            for key, options in args.panel_opts.items():
                if key.lower() in file_name:
                    panel = PP_Dexela(fname=file_name, omw=wedge, panel_opts=options, panel_id=key,
                                      frame_start=args.start_frame, style=args.style)
                    stem = file_name.split('/')[-1].split('.')[0]
                    panel.save_processed(f'{args.samp_name}_{args.scan_number}_{stem}', args.threshold)
