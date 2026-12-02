"""Lazy numeric NPZ reads and invalidated, atomic intermediate caches."""
import hashlib
import io
from collections.abc import Callable, Iterator
from functools import lru_cache
from importlib.metadata import version, PackageNotFoundError
import json
import logging
import os
from pathlib import Path
import tempfile
import mmap
import struct
import zipfile
import zlib
from typing import IO, cast

import numpy as np

version = lru_cache(maxsize=None)(version)

compressobj: Callable
try:
    from isal import isal_zlib
except ImportError:
    compressobj = zlib.compressobj
else:
    compressobj = isal_zlib.compressobj


def _zip_directory(stream: IO[bytes], mapping: mmap.mmap) -> dict[str, zipfile.ZipInfo]:
    try:
        with zipfile.ZipFile(stream) as archive:
            return archive.NameToInfo
    except zipfile.BadZipFile:
        # zipfile assumes the ZIP end signature never occurs in the comment.
        # Locate the real end record by its declared comment length and retry.
        end = len(mapping)
        first = max(0, end - 22 - zipfile.ZIP_MAX_COMMENT)
        pos = mapping.rfind(b'PK\x05\x06', first)
        while pos >= first:
            length = int.from_bytes(mapping[pos + 20:pos + 22], 'little')
            if 0 < length == end - pos - 22:
                with mmap.mmap(stream.fileno(), pos + 22, access=mmap.ACCESS_READ) as prefix:
                    # ZipFile probes 20 bytes before the end record for ZIP64.
                    source = io.BytesIO(prefix) if pos < 20 else cast(IO[bytes], prefix)
                    with zipfile.ZipFile(source) as archive:
                        return archive.NameToInfo
            pos = mapping.rfind(b'PK\x05\x06', first, pos)
        raise


def _stored_array(raw: memoryview, member: zipfile.ZipInfo) -> np.ndarray | None:
    """Map the array in place after NumPy reads its header and the ZIP checksum matches."""
    # NumPy allows a 10,000-byte header following a prefix of at most 12 bytes.
    header = io.BytesIO(raw[:10_012])
    version = np.lib.format.read_magic(header)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(header)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(header)
    else:
        return None
    if dtype.hasobject:
        raise ValueError('Object arrays cannot be loaded when allow_pickle=False')
    if zlib.crc32(raw) != member.CRC:
        raise zipfile.BadZipFile(f'Bad CRC-32 for {member.filename}')
    return np.ndarray(shape, dtype=dtype, buffer=raw, offset=header.tell(), order='F' if fortran else 'C')


class _NpzReader:
    """Read numeric NPY members on demand. Stored arrays can share a read-only mapping."""

    def __init__(self, filename: str | os.PathLike, *, copy: bool = True) -> None:
        with open(filename, 'rb') as stream:
            self.file_stat = os.fstat(stream.fileno())
            if not self.file_stat.st_size:
                raise zipfile.BadZipFile('File is not a zip file')
            self._mapping: mmap.mmap | None = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
            self._members = _zip_directory(stream, self._mapping)
        self._copy = copy

    def __getitem__(self, name: str) -> np.ndarray:
        mapping = self._mapping
        if mapping is None:
            raise ValueError('read from a closed NPZ archive')
        member = self._members[name + '.npy']
        if member.flag_bits & 1:
            raise RuntimeError(f'{member.filename} is encrypted and requires a password')
        # Each decoder gets an independent byte range. Threads reading detector
        # frames can seek and decompress concurrently, including after a fork.
        offset = member.header_offset
        if offset < 0 or offset + 30 > len(mapping) or mapping[offset:offset + 4] != b'PK\x03\x04':
            raise zipfile.BadZipFile(f'Invalid local header for {member.filename}')
        name_len, extra_len = struct.unpack_from('<HH', mapping, offset + 26)
        start = offset + 30 + name_len + extra_len
        raw = memoryview(mapping)[start:start + member.compress_size]
        if len(raw) != member.compress_size:
            raise zipfile.BadZipFile(f'Truncated ZIP member {member.filename}')
        if not self._copy and member.compress_type == zipfile.ZIP_STORED:
            array = _stored_array(raw, member)
            if array is not None:
                return array
        with zipfile.ZipExtFile(io.BytesIO(raw), 'r', member) as stream:
            array = np.lib.format.read_array(stream, allow_pickle=False)
            # ZipExtFile verifies the CRC at EOF, including trailing member data.
            while stream.read(1024 * 1024):
                pass
        if not self._copy:
            array.flags.writeable = False
        return array

    def __contains__(self, name: str) -> bool:
        return name + '.npy' in self._members

    def __iter__(self) -> Iterator[str]:
        return (name[:-4] for name in self._members if name.endswith('.npy'))

    def __enter__(self) -> '_NpzReader':
        return self

    def __exit__(self, *exc) -> None:
        # Arrays returned from stored members keep their mapping alive.
        self._mapping = None



logger = logging.getLogger(__name__)


def savez_compressed(path, **arrays):
    """Write standard deflated NPZ members using the available zlib backend."""
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, array in arrays.items():
            with archive.open(name + '.npy', 'w', force_zip64=True) as member:
                member._compressor = compressobj(wbits=-15)
                np.lib.format.write_array(member, np.asanyarray(array), allow_pickle=False)


def fingerprint(settings, *, arrays=(), files=(), packages=()):
    """Hash inputs and their implementation; unavailable sources disable reuse."""
    try:
        context = (settings, {name: np.__version__ if name == 'numpy' else version(name)
                              for name in packages})
        digest = hashlib.sha256(json.dumps(
            context, sort_keys=True, default=lambda a: a.tolist()).encode())
        for array in arrays:
            array = np.ascontiguousarray(array)
            digest.update(str((array.shape, array.dtype.str)).encode())
            if array.size:
                digest.update(memoryview(array).cast('B'))
        for path in files:
            with Path(path).open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
        return digest.hexdigest()
    except (OSError, PackageNotFoundError):
        return None


def load_array_cache(path, fingerprint, *, mmap=False):
    if fingerprint is None:
        return None
    try:
        with _NpzReader(path, copy=not mmap) as saved:
            if str(saved['fingerprint']) == fingerprint:
                return {name: saved[name] for name in saved if name != 'fingerprint'}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        pass
    return None


def save_array_cache(path, fingerprint, *, compressed=False, **arrays):
    if fingerprint is None:
        return
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / 'arrays.npz'
            save = savez_compressed if compressed else np.savez
            save(temporary, fingerprint=fingerprint, **arrays)
            os.replace(temporary, path)
    except OSError:
        logger.debug('Could not save derived data in %s', path, exc_info=True)
