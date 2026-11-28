"""Prepare a lossless FCH5 recording and replay it as a paced EIGER Stream2 series."""

import argparse
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import chain
from math import isfinite
import os
from pathlib import Path
import time
from uuid import uuid4

import cbor2
import h5py
import numpy as np

descr = 'Replay recorded frames as an EIGER detector stream'


def configure_parser(sub_parsers: argparse._SubParsersAction) -> None:
    p = sub_parsers.add_parser('eiger-replay', description=descr, help=descr)
    commands = p.add_subparsers(dest='action', required=True)
    prepare = commands.add_parser(
        'prepare', help='encode full FCH5 images once before timed playback'
    )
    prepare.add_argument('source', type=Path)
    prepare.add_argument('recording', type=Path)
    prepare.add_argument(
        '--scale',
        type=int,
        default=1,
        help='integer multiplier for fractional counts (Sven: 2)',
    )
    stream = commands.add_parser('stream', help='serve one recorded acquisition')
    stream.add_argument('recording', type=Path)
    stream.add_argument('--bind', default='tcp://127.0.0.1:31001')
    stream.add_argument('--rate', type=float, default=100.0)
    for command in (prepare, stream):
        command.add_argument('--frames', type=int, help='limit number of frames')
        command.set_defaults(func=execute)


def _count(n: int, limit: int | None) -> int:
    if limit is not None and not 1 <= limit <= n:
        raise ValueError(f'frames must be between 1 and {n}')
    return n if limit is None else limit


@contextmanager
def _recording(path: Path) -> Iterator[h5py.File]:
    out = h5py.File(path, 'x')
    try:
        with out:
            yield out
            out.attrs['complete'] = True
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def prepare(source: Path, recording: Path, scale: int, limit: int | None) -> None:
    import hdf5plugin
    from hexrd.core.imageseries.load._fch5 import _column_reader
    from hexrd.hedm._replay_pixels import encode_counts

    if scale < 1:
        raise ValueError('scale must be a positive integer')
    with h5py.File(source, 'r') as src, _recording(recording) as out:
        shape = tuple(map(int, src['shape'][()]))
        n = _count(int(src['nframes'][()]), limit)
        bounds = src['frame_ids'][: 2 * n].reshape(-1, 2)
        omega = src['metadata/omega'][:n]
        step = omega[0, 1] - omega[0, 0]
        if (
            not np.isfinite(step)
            or step == 0
            or not np.allclose(
                omega,
                omega[0, 0] + step * (np.arange(n)[:, None] + [0, 1]),
                atol=1.0e-6,
                rtol=0,
            )
        ):
            raise ValueError(
                'EIGER header replay requires contiguous constant-step omega'
            )
        read_data, read_xy = (_column_reader(src[k]) for k in ('data', 'indices'))

        def image(i: int) -> np.ndarray:
            lo, hi = map(int, bounds[i])
            return encode_counts(
                read_data(lo, hi, 0),
                read_xy(lo, hi, 0),
                read_xy(lo, hi, 1),
                shape,
                scale,
            )

        frames = out.create_dataset(
            'frames',
            (n, *shape),
            dtype='<u4',
            chunks=(1, *shape),
            **hdf5plugin.Bitshuffle(cname='lz4'),
        )
        out['omega'] = omega
        out.attrs['scale'] = scale
        with ThreadPoolExecutor(4) as pool:
            for i in range(0, n, 4):
                for j, frame in enumerate(pool.map(image, range(i, min(i + 4, n))), i):
                    frames[j] = frame


def _packets(
    frames: h5py.Dataset, n: int, prefix: Callable[[int, int], bytes]
) -> Iterator[memoryview | bytes]:
    """Read compressed chunks directly into single-message CBOR envelopes."""
    if not hasattr(os, 'preadv') or frames.file.driver != 'sec2':
        for i in range(n):
            mask, data = frames.id.read_direct_chunk((i, 0, 0))
            if mask:
                raise ValueError(f'Frame {i} has no bitshuffle encoding')
            yield prefix(i, len(data)) + data
        return
    fd = frames.file.id.get_vfd_handle()

    def read(header: bytes, size: int, offset: int) -> memoryview:
        packet = memoryview(np.empty(len(header) + size, dtype=np.uint8))
        packet[: len(header)] = header
        dest = packet[len(header) :]
        while dest:
            length = os.preadv(fd, [dest], offset)
            if not length:
                raise EOFError('Truncated replay recording')
            dest, offset = dest[length:], offset + length
        return packet

    with ThreadPoolExecutor(6) as pool:
        pending: deque[Future[memoryview]] = deque()
        for i in range(n):
            chunk = frames.id.get_chunk_info_by_coord((i, 0, 0))
            if chunk.filter_mask or not chunk.size:
                raise ValueError(f'Frame {i} has no bitshuffle encoding')
            pending.append(
                pool.submit(read, prefix(i, chunk.size), chunk.size, chunk.byte_offset)
            )
            if len(pending) >= 16:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def replay(recording: Path, endpoint: str, rate: float, limit: int | None) -> None:
    import zmq

    if not isfinite(rate) or rate <= 0:
        raise ValueError('rate must be finite and positive')
    with h5py.File(recording, 'r') as src, zmq.Context() as ctx, ctx.socket(
        zmq.PUSH
    ) as sock:
        if not src.attrs.get('complete'):
            raise ValueError('Incomplete replay recording')
        frames = src['frames']
        n = _count(len(frames), limit)
        height, width = frames.shape[1:]
        omega = src['omega'][0]
        sock.sndhwm = 4
        sock.bind(endpoint)
        stamp = datetime.now(timezone.utc)
        identity = dict(series_id=1, series_unique_id=str(uuid4()))
        sock.send(
            cbor2.dumps(
                dict(
                    type='start',
                    **identity,
                    arm_date=stamp,
                    goniometer={
                        'omega': {
                            'start': float(omega[0]),
                            'increment': float(omega[1] - omega[0]),
                        }
                    },
                    frame_time=1 / rate,
                    count_time=1 / rate,
                    channels=['threshold_1'],
                    number_of_images=n,
                    image_size_x=width,
                    image_size_y=height,
                    image_dtype='uint32',
                    pixel_mask_enabled=False,
                    user_data={'hexrd_count_scale': int(src.attrs['scale'])},
                )
            )
        )

        def prefix(i: int, size: int) -> bytes:
            # The final item is the compressed byte string. Leave its body in the
            # disk read buffer to avoid copying a full 16M frame during encoding.
            compressed = cbor2.CBORTag(56500, ['bslz4', 4, b''])
            array = cbor2.CBORTag(40, [[height, width], cbor2.CBORTag(70, compressed)])
            envelope = cbor2.dumps(
                dict(
                    type='image',
                    **identity,
                    image_id=i,
                    series_date=stamp,
                    start_time=[round(i * 1e9 / rate), 10**9],
                    stop_time=[round((i + 1) * 1e9 / rate), 10**9],
                    real_time=[round(1e9 / rate), 10**9],
                    data={'threshold_1': array},
                )
            )
            return envelope[:-1] + b'\x5a' + size.to_bytes(4, 'big')

        packets = _packets(frames, n, prefix)
        first = next(packets)
        late = []
        start = time.monotonic()
        for i, message in enumerate(chain([first], packets)):
            delay = start + i / rate - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            late.append(max(0.0, time.monotonic() - start - i / rate))
            sock.send(message, copy=False)
        sock.send(cbor2.dumps(dict(type='end', **identity)))
        elapsed = time.monotonic() - start
        print(
            f'Sent {n} frames in {elapsed:.3f} s ({(n-1)/elapsed:.2f} Hz); '
            f'p95 schedule lateness {1000*np.percentile(late, 95):.2f} ms',
            flush=True,
        )


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.action == 'prepare':
        prepare(args.source, args.recording, args.scale, args.frames)
    else:
        replay(args.recording, args.bind, args.rate, args.frames)
