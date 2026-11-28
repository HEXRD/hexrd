"""Receive one DECTRIS Stream2 acquisition and extract calibrated fitting pixels."""

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
import os
from time import monotonic
from typing import Literal, Protocol

import cbor2
import numpy as np
from pydantic import (
    AliasPath,
    BaseModel,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    PositiveFloat,
    field_validator,
)
from pydantic.dataclasses import dataclass
import zmq

from hexrd.hedm._progress import check_cancelled
from hexrd.hedm._stream_pixels import block_decoder, sparse_bslz4

# RFC 8746 unsigned integer typed arrays used by EIGER.
_DTYPES = {64: 'u1', 68: 'u1', 65: '>u2', 69: '<u2', 66: '>u4', 70: '<u4'}


class Projection(Protocol):
    threshold: float

    def __call__(self, ids: np.ndarray, values: np.ndarray) -> np.ndarray: ...


class Axis(BaseModel):
    start: FiniteFloat
    increment: FiniteFloat

    @field_validator('increment')
    @classmethod
    def rotating(cls, value: float) -> float:
        if value == 0:
            raise ValueError(
                'rolling grain analysis requires a nonzero omega increment'
            )
        return value


class Acquisition(BaseModel):
    type: Literal['start']
    series_id: NonNegativeInt
    series_unique_id: str
    channels: list[str] = Field(min_length=1)
    frame_time: PositiveFloat | None = None
    number_of_images: PositiveInt
    image_size_y: PositiveInt
    image_size_x: PositiveInt
    image_dtype: str | None = None  # Available since SIMPLON 2024.1.
    omega: Axis = Field(validation_alias=AliasPath('goniometer', 'omega'))
    scale: PositiveInt = Field(
        default=1, validation_alias=AliasPath('user_data', 'hexrd_count_scale')
    )
    pixel_mask_enabled: bool = True

    def channel(self, requested: str | None) -> str:
        if requested is None and len(self.channels) == 1:
            return self.channels[0]
        if requested not in self.channels:
            raise ValueError(
                f'Select one of the active Stream2 channels with --channel: {self.channels}'
            )
        return requested


@dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class Frame:
    number: int
    omega: tuple[float, float]
    received: float
    values: np.ndarray
    columns: np.ndarray
    pointers: np.ndarray
    intensities: np.ndarray


def decode(
    number: int,
    received: float,
    image: cbor2.CBORTag,
    header: Acquisition,
    threshold: float,
    project: Projection | None = None,
) -> Frame:
    from dectris.compression import decompress

    shape = (header.image_size_y, header.image_size_x)
    if (
        not isinstance(image, cbor2.CBORTag)
        or image.tag != 40
        or tuple(image.value[0]) != shape
    ):
        raise ValueError(f'Unexpected Stream2 detector dimensions on image {number}')
    typed = image.value[1]
    if not isinstance(typed, cbor2.CBORTag) or typed.tag not in _DTYPES:
        raise ValueError('Expected an unsigned 8-, 16- or 32-bit Stream2 image')
    dtype = np.dtype(_DTYPES[typed.tag])
    if header.image_dtype and header.image_dtype != dtype.name:
        raise ValueError('Image dtype differs from the acquisition header')
    size = shape[0] * shape[1]
    # Fits use a strict threshold, whereas an orientation-map bin includes equality.
    fit_cut = min(int(threshold * header.scale), int(np.iinfo(dtype).max))
    cut = (
        min(fit_cut, max(0, int(np.ceil(project.threshold * header.scale)) - 1))
        if project
        else fit_cut
    )
    selected = None
    data = typed.value
    if isinstance(data, cbor2.CBORTag):
        if data.tag != 56500:
            raise ValueError('Unknown Stream2 compression tag')
        codec, modifier, payload = data.value
        if (codec, modifier) not in (('bslz4', dtype.itemsize), ('lz4', 0)):
            raise ValueError(
                f'Unsupported DECTRIS codec or modifier: {codec}, {modifier}'
            )
        if (
            len(payload) < 12
            or int.from_bytes(payload[:8], 'big') != size * dtype.itemsize
        ):
            raise ValueError(
                'Compressed frame byte count differs from the detector dimensions'
            )
        block = int.from_bytes(payload[8:12], 'big') or 8192
        native = block_decoder()
        if (
            codec == 'bslz4'
            and dtype.str[0] != '>'
            and native
            and size < 2**31
            and block <= 1024**2
            and block % (8 * dtype.itemsize) == 0
        ):
            selected, values = sparse_bslz4(
                np.frombuffer(payload, np.uint8),
                size,
                dtype.itemsize,
                block,
                cut,
                header.pixel_mask_enabled,
                native,
            )
        else:
            data = decompress(bytes(payload), codec, elem_size=modifier)
    if selected is None:
        if (
            not isinstance(data, (bytes, memoryview))
            or len(data) != size * dtype.itemsize
        ):
            raise ValueError(f'Truncated Stream2 image {number}')
        pixels = np.frombuffer(data, dtype=dtype)
        selected = np.flatnonzero(pixels > cut)
        values = pixels[selected]
        if header.pixel_mask_enabled:
            keep = values != np.iinfo(dtype).max
            selected, values = selected[keep], values[keep]
    values = values.astype(float) / header.scale
    intensities = project(selected, values) if project is not None else np.empty(0)
    if cut < fit_cut:
        keep = values > threshold
        selected, values = selected[keep], values[keep]
    rows, cols = np.divmod(selected, shape[1])
    pointers = np.empty(shape[0] + 1, dtype=np.int32)
    pointers[0] = 0
    np.cumsum(np.bincount(rows, minlength=shape[0]), out=pointers[1:])
    axis = header.omega
    omega = (
        axis.start + number * axis.increment,
        axis.start + (number + 1) * axis.increment,
    )
    return Frame(
        number, omega, received, values, cols.astype(np.int32), pointers, intensities
    )


def _decode_message(wire: memoryview) -> dict:
    """Let cbor2 decode metadata while borrowing large, definite-length byte strings.

    Stream2 image bodies can be tens of MB. Walk CBOR item headers, skipping string
    contents, and substitute references in a small metadata buffer. Uncommon
    indefinite strings and private-tag collisions go through the standard decoder.
    """
    if len(wire) < 65536:
        return cbor2.loads(wire)
    references: list[memoryview] = []
    metadata = bytearray()
    start = pos = 0
    while pos < len(wire):
        base = pos
        major, arg = divmod(wire[pos], 32)
        pos += 1
        if 24 <= arg <= 27:
            width = 1 << (arg - 24)
            arg = int.from_bytes(wire[pos : pos + width], 'big')
            pos += width
        elif arg == 31 and major in (4, 5, 7):
            continue  # Indefinite container or its break marker.
        elif arg >= 28:
            return cbor2.loads(wire)
        if major in (2, 3):
            pos += arg
            if pos > len(wire):
                raise ValueError('Truncated CBOR string')
            if major == 2 and arg >= 65536:
                metadata.extend(wire[start:base])
                metadata.extend(cbor2.dumps(cbor2.CBORTag(60000, len(references))))
                references.append(wire[pos - arg : pos].toreadonly())
                start = pos
        elif major == 6 and arg == 60000:
            return cbor2.loads(wire)
    if not references:
        return cbor2.loads(wire)
    metadata.extend(wire[start:])

    def restore(tag: cbor2.CBORTag, immutable: bool) -> object:
        return references[tag.value] if tag.tag == 60000 else tag

    return cbor2.loads(metadata, tag_hook=restore)


def frames(
    endpoint: str,
    shape: tuple[int, int],
    threshold: float,
    on_header: Callable[[Acquisition], None],
    *,
    project: Projection | None = None,
    channel: str | None = None,
    timeout: float | None = None,
) -> Iterator[Frame]:
    """Yield each image in order, bounding compressed queue depth and concurrent decodes."""
    workers = min(12, os.cpu_count() or 1)
    native = block_decoder()
    if native:
        sparse_bslz4(np.frombuffer(bytes(12), np.uint8), 0, 4, 8192, 0, False, native)
    with zmq.Context() as ctx, ctx.socket(zmq.PULL) as sock, ThreadPoolExecutor(
        workers
    ) as pool:
        sock.rcvhwm = 4
        sock.linger = 0
        sock.connect(endpoint)
        pending: deque[Future[Frame]] = deque()
        header = None
        expected = 0
        last = monotonic()
        while True:
            check_cancelled()
            while pending and (pending[0].done() or len(pending) >= 2 * workers):
                yield pending.popleft().result()
            if not sock.poll(20):
                if timeout is not None and monotonic() - last > timeout:
                    raise TimeoutError(
                        f'No EIGER message for {timeout:g} s at {endpoint}'
                    )
                continue
            wire = sock.recv(copy=False)
            last = monotonic()
            if sock.getsockopt(zmq.RCVMORE):
                raise ValueError(
                    'Expected a single CBOR message. Configure the detector for Stream2.'
                )
            message = _decode_message(wire.buffer)
            kind = message['type']
            if header is None:
                header = Acquisition.model_validate(message)
                if shape != (header.image_size_y, header.image_size_x):
                    raise ValueError(
                        'Stream2 header dimensions differ from the calibrated detector'
                    )
                if timeout is None:
                    timeout = max(30.0, 2 * (header.frame_time or 0.0))
                selected_channel = header.channel(channel)
                on_header(header)
                continue
            if (message['series_id'], message['series_unique_id']) != (
                header.series_id,
                header.series_unique_id,
            ):
                raise ValueError('EIGER series changed during acquisition')
            if kind == 'end':
                if expected != header.number_of_images:
                    raise ValueError(
                        f'Series ended after {expected} of {header.number_of_images} frames'
                    )
                break
            if (
                kind != 'image'
                or message['image_id'] != expected
                or expected >= header.number_of_images
            ):
                raise ValueError(
                    f'Expected image {expected} of series {header.series_id}'
                )
            pending.append(
                pool.submit(
                    decode,
                    expected,
                    last,
                    message['data'][selected_channel],
                    header,
                    threshold,
                    project,
                )
            )
            expected += 1
        for future in pending:
            check_cancelled()
            yield future.result()
