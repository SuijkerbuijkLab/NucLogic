# oirfile.py

# Vendored for NucLogic from https://github.com/cgohlke/oirfile (2026.10.22),
# unchanged except for two Python 3.11 compatibility fixes: `typing.override`
# fallback and `OutputType` as a string alias instead of a `type` statement.

# Copyright (c) 2025-2026, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""Read Olympus/Evident OIR, POIR, and MPOIR files.

Oirfile is a Python library to read images and metadata from OIR (Olympus
Image Format Raw) files, POIR archives (ZIP collections of OIR files), and
MPOIR archives (ZIP collections of POIR files) produced by Olympus/Evident
FluoView fluorescence microscopy software.

:Author: `Christoph Gohlke <https://www.cgohlke.com>`_
:License: BSD-3-Clause
:Version: 2026.10.22
:DOI: `10.5281/zenodo.18916509 <https://doi.org/10.5281/zenodo.18916509>`_

Quickstart
----------

Install the oirfile package and all dependencies from the
`Python Package Index <https://pypi.org/project/oirfile/>`_::

    python -m pip install -U oirfile[all]

See `Examples`_ and `Documentation <https://www.cgohlke.com/docs/oirfile/>`_
for using the programming interface.

Source code and support are available on
`GitHub <https://github.com/cgohlke/oirfile>`_.

Requirements
------------

This revision was tested with the following requirements and dependencies
(other versions may work):

- `CPython <https://www.python.org>`_ 3.12.10, 3.13.17, 3.14.9, 3.15.1 64-bit
- `Numpy <https://pypi.org/project/numpy>`_ 2.5.4
- `Xarray <https://pypi.org/project/xarray>`_ 2026.9.0 (recommended)
- `Matplotlib <https://pypi.org/project/matplotlib/>`_ 3.11.2 (optional)
- `Tifffile <https://pypi.org/project/tifffile/>`_ 2026.10.15 (optional)

Revisions
---------

2026.10.22

- Support MPOIR archives via MpoirFile class.
- Read OirFile.producer software name from file header.
- Recover blocks by walking chain when index is unusable (untested).
- Warn when returning partial data from OIR files.
- Preserve gaps of missing planes in partial OIR files.
- Fix reading planes truncated mid-sample.
- Fix UID axis parsing with order-independent matching.
- Fix reading multi-channel line scans.
- Use struct.unpack_from when possible.

2026.9.6

- Fix reading snapshot (COLOR2D) OIR files.

2026.7.28

- Fix spatial and time coordinates.
- Add OirFile.timestamps, scanner, and is_linescan properties.

2026.7.10

- Fix reading reference images.
- Fix main image display when file also contains reference image.
- Add option to memory-map OIR files.
- Support multifile OIR (#4).
- Support Python 3.15.

2026.4.25

- …

Notes
-----

This library is in its early stages of development.
Large, backwards-incompatible changes may occur between revisions.

`Olympus/Evident <https://www.olympus-evident.com/>`_ is a manufacturer of
microscopes and scientific instruments.
Olympus Image Format Raw (OIR) files are proprietary formats written by
Evident FluoView acquisition software to store microscopy images and metadata.

No public specification for the OIR file format exists. The format has been
reverse-engineered from sample files.

OIR files begin with the magic bytes OLYMPUSRAWFORMAT followed by
a header pointing to a block index at the end of the file.
The block index lists offsets to typed blocks:
UID blocks paired with PIXEL blocks (raw image planes or reference images),
FRAMEPROPERTIES blocks (per-frame XML with dimensions and axis positions),
METADATA blocks (XML documents for file info, LSM image settings, channels,
axes, pixel size, acquisition parameters, annotations, overlays, and LUTs),
and BMP blocks (bitmap thumbnails).
Image data is organized as up to six dimensions: T (timelapse),
L (lambda/spectral), Z (z-stack), C/S (channel or RGB sample), Y, and X.
Each plane is stored as one or more PIXEL blocks identified by a structured
UID encoding the plane's dimensional indices and channel GUID.
Large acquisitions may be split across a main OIR file and one or more
companion files named ``<basename>_00001``, ``_00002``, etc. (no extension).
Companion files use the same binary format. The main file holds all metadata
while companions contain additional pixel blocks.
POIR files are ZIP archives containing one or more OIR files.
MPOIR files are ZIP archives containing a ``matl.omp2info`` tile layout
file and one POIR file per field of a mosaic acquisition.

This library is not feature-complete. Writing OIR files, compressed pixel
data, and stitching mosaic tiles are not supported.

The library has been tested with only a limited number of files.

Other implementations for reading OIR files are
`Image5D <https://github.com/Silver-Fang/Image5D>`_ (C++) and
`bio-formats <https://github.com/ome/bioformats>`_ (Java).

Examples
--------

Import functions and classes used in these examples:

>>> from oirfile import OirFile

Read an image and metadata from an OIR file:

>>> with OirFile('tests/data/Test.oir') as oir:
...     xml_metadata = oir.xml_metadata
...     oir.asxarray()
...
<xarray.DataArray 'Test.oir' (Z: 10, C: 4, Y: 640, X: 640)> Size: 33MB
array([[[[...]]]],
      shape=(10, 4, 640, 640), dtype=uint16)
Coordinates:
  * Z        (Z) float64 80B 6.115e+03 6.15e+03... 6.43e+03
  * C        (C) <U3 48B 'CH1' 'CH2' 'CH3' 'CH4'
  * Y        (Y) float64 5kB 0.0 2.486... 1.589e+03
  * X        (X) float64 5kB 0.0 2.486... 1.589e+03
Attributes...
    bitspersample:        12
    colortype:            GrayScale
    datetime:             2020-12-23T14:44:50.939+13:00
    ...
    channel_wavelengths:  {'CH1': (None, None), 'CH2': (500.0, 600.0),...

View the image and metadata in an OIR file from the console::

    $ python -m oirfile tests/data/Test.oir

"""

from __future__ import annotations

__version__ = '2026.10.22'

__all__ = [
    'FILE_EXTENSIONS',
    'METADATA',
    'MpoirFile',
    'OirArea',
    'OirChannel',
    'OirFile',
    'OirFileError',
    'OirGroup',
    'OirReference',
    'OirScanner',
    'PoirFile',
    '__version__',
    'imread',
]

import collections
import collections.abc
import contextlib
import dataclasses
import enum
import io
import logging
import math
import mmap
import os
import re
import struct
import sys
import threading
import time
import types
import zipfile
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, final, overload

try:
    from typing import override
except ImportError:  # Python < 3.12
    def override(f):
        return f
from xml.etree import ElementTree

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from types import TracebackType
    from typing import IO, Any, Literal, Self

    from numpy.typing import DTypeLike, NDArray
    from xarray import DataArray

import numpy

OutputType = 'str | IO[bytes] | NDArray[Any] | None'


@overload
def imread(
    file: str | os.PathLike[Any] | IO[bytes],
    /,
    *,
    name: str | int | None = ...,
    memmap: bool = False,
    multifile: bool = ...,
    squeeze: bool = True,
    asxarray: Literal[False] = ...,
    out: OutputType = None,
) -> NDArray[Any]: ...


@overload
def imread(
    file: str | os.PathLike[Any] | IO[bytes],
    /,
    *,
    name: str | int | None = ...,
    memmap: bool = False,
    multifile: bool = ...,
    squeeze: bool = True,
    asxarray: Literal[True] = ...,
    out: OutputType = None,
) -> DataArray: ...


def imread(
    file: str | os.PathLike[Any] | IO[bytes],
    /,
    *,
    name: str | int | None = None,
    memmap: bool = False,
    multifile: bool = False,
    squeeze: bool = True,
    asxarray: bool = False,
    out: OutputType = None,
) -> NDArray[Any] | DataArray:
    """Return image from OIR or POIR file.

    Parameters:
        file:
            Name of OIR or POIR file or seekable binary stream.
        name:
            Select OIR file from POIR archive by name (str) or index (int).
            If ``None``, return the first OIR file in the archive.
            Ignored for OIR files.
        memmap:
            Map file into memory.
            Ignored if memory mapping is not available or if the stream does
            not support it.
        multifile:
            Read OIR files split across companion files.
            Ignored for POIR archives.
        squeeze:
            Remove acquired dimensions of length one from image.
        asxarray:
            Return image data as xarray.DataArray instead of numpy.ndarray.
        out:
            Output destination for image data.
            Passed to :py:meth:`OirFile.asarray`.

    Returns:
        :
            Image data as numpy array or xarray DataArray.

    """
    # detect POIR by extension (path) or ZIP magic bytes (stream)
    if isinstance(file, (str, os.PathLike)):
        is_poir = os.path.splitext(file)[-1].lower() == '.poir'
    elif hasattr(file, 'read') and hasattr(file, 'seek'):
        try:
            pos = (
                file.tell()
                if hasattr(file, 'tell')
                else file.seek(0, os.SEEK_CUR)
            )
            magic = file.read(4)
            file.seek(pos)
            is_poir = magic == b'PK\x03\x04'
        except Exception:
            is_poir = False
    else:
        is_poir = False

    if is_poir:
        with PoirFile(file, squeeze=squeeze) as pf:
            if len(pf) == 0:
                msg = 'POIR archive contains no OIR files'
                raise OirFileError(msg)
            if name is None:
                oir = next(iter(pf.values()))
            elif isinstance(name, int):
                oir = pf[list(pf)[name]]
            else:
                oir = pf[name]
            return oir.asxarray(out=out) if asxarray else oir.asarray(out=out)

    with OirFile(
        file, multifile=multifile, memmap=memmap, squeeze=squeeze
    ) as oir:
        return oir.asxarray(out=out) if asxarray else oir.asarray(out=out)


class OirFileError(ValueError):
    """Exception to indicate invalid OIR, POIR, or MPOIR file structure."""


class BinaryFile:
    """Binary file.

    Parameters:
        file:
            File name or seekable binary stream.
        mode:
            File open mode if ``file`` is a file name.
            If not specified, defaults to ``'r'``. Files are always opened
            in binary mode.
        memmap:
            Map file into memory.
            Ignored if memory mapping is not available or if the stream does
            not support it.

    Notes:
        Memory mapping can improve random-access read performance on large
        files or repeated reads of the same file regions by reducing syscall
        overhead and data copying.
        For sequential one-pass reads, regular buffered I/O may be faster.

    Raises:
        TypeError:
            File is a text stream, or an unsupported type.
        ValueError:
            Invalid file name, extension, or stream.
            File stream is not seekable.

    """

    _fh: IO[bytes]
    _mm: mmap.mmap | None
    _mv: memoryview | None  # view of _mm
    _path: str  # absolute path of file
    _name: str  # name of file or handle
    _close: bool  # file needs to be closed
    _closed: bool  # file is closed
    _memmap: bool  # open companion files using memmap
    _lock: contextlib.AbstractContextManager[Any]
    _ext: ClassVar[set[str]] = set()  # valid extensions, empty for any

    def __init__(
        self,
        file: str | os.PathLike[str] | IO[bytes],
        /,
        *,
        mode: Literal['r', 'r+'] | None = None,
        memmap: bool = False,
    ) -> None:

        self._mm = None
        self._mv = None
        self._path = ''
        self._name = 'Unnamed'
        self._close = False
        self._closed = False
        self._memmap = bool(memmap)
        self._lock = contextlib.nullcontext()

        if isinstance(file, (str, os.PathLike)):
            ext = os.path.splitext(file)[-1].lower()
            if self._ext and ext not in self._ext:
                msg = f'invalid file extension: {ext!r} not in {self._ext!r}'
                raise ValueError(msg)
            if mode is None:
                mode = 'r'
            else:
                if mode[-1:] == 'b':
                    # accept 'rb'/'r+b'
                    mode = mode[:-1]  # type: ignore[assignment]
                if mode not in {'r', 'r+'}:
                    msg = f'invalid {mode=!r}'
                    raise ValueError(msg)
            self._path = os.path.abspath(file)
            self._close = True
            self._fh = open(self._path, mode + 'b')  # noqa: SIM115

        elif hasattr(file, 'seek'):
            # binary stream: open file, BytesIO, fsspec LocalFileOpener
            if isinstance(file, io.TextIOBase):  # type: ignore[unreachable]
                msg = (  # type: ignore[unreachable]
                    f'{file=!r} is not open in binary mode'
                )
                raise TypeError(msg)

            self._fh = file
            try:
                self._fh.tell()
            except Exception as exc:
                msg = f'{file=!r} is not seekable'
                raise ValueError(msg) from exc
            if hasattr(file, 'path'):
                self._path = os.path.abspath(file.path)
            elif hasattr(file, 'name'):
                self._path = os.path.abspath(file.name)

        elif hasattr(file, 'open'):
            # fsspec OpenFile
            self._fh = file.open()
            self._close = True
            try:
                self._fh.tell()
            except Exception as exc:
                with contextlib.suppress(Exception):
                    self._fh.close()
                msg = f'{file=!r} is not seekable'
                raise ValueError(msg) from exc
            if hasattr(file, 'path'):
                self._path = os.path.abspath(file.path)

        else:
            msg = f'cannot handle {type(file)=}'
            raise TypeError(msg)

        if hasattr(file, 'name') and file.name:
            self._name = os.path.basename(file.name)
        elif self._path:
            self._name = os.path.basename(self._path)
        else:
            self._name = type(file).__name__

        if memmap:
            _fh: Any = self._fh
            if isinstance(_fh, mmap.mmap):
                self._mm = _fh
                self._mv = memoryview(self._mm)
            else:
                try:
                    access = (
                        mmap.ACCESS_WRITE
                        if self._fh.writable()
                        else mmap.ACCESS_READ
                    )
                    self._mm = mmap.mmap(self._fh.fileno(), 0, access=access)
                    self._mv = memoryview(self._mm)
                except OSError:
                    pass

    @property
    def filehandle(self) -> IO[bytes]:
        """File handle."""
        return self._fh

    @property
    def filepath(self) -> str:
        """Absolute path to file, or empty string if no path is available."""
        return self._path

    @property
    def filename(self) -> str:
        """Basename of file path, or empty string if no path is available."""
        return os.path.basename(self._path)

    @property
    def dirname(self) -> str:
        """Directory containing file, or empty string if no path available."""
        return os.path.dirname(self._path)

    @property
    def name(self) -> str:
        """Display name of file."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        self._name = value

    @property
    def attrs(self) -> dict[str, Any]:
        """Selected metadata as dict."""
        return {'name': self.name, 'filepath': self.filepath}

    @property
    def lock(self) -> contextlib.AbstractContextManager[Any]:
        """Lock for thread-safe file access."""
        return self._lock

    def set_lock(self, enabled: bool, /) -> None:  # noqa: FBT001
        """Enable or disable thread-safe file access.

        Parameters:
            enabled:
                If true, use a threading.RLock, else a no-op lock.
                Has no effect when memory-mapped I/O is active.

        """
        if self._mm is not None:
            return
        self._lock = threading.RLock() if enabled else contextlib.nullcontext()

    def _write_at(
        self, offset: int, data: bytes | bytearray | memoryview, /
    ) -> None:
        """Write bytes to file at given offset.

        Parameters:
            offset: Byte offset from start of file.
            data: Data to write.

        """
        if self._mm is not None and self.writable:
            # writable mmap: direct slice write, no cursor movement
            self._mm[offset : offset + len(data)] = data
        else:
            with self._lock:
                self._fh.seek(offset)
                self._fh.write(data)

    def _read_at(self, offset: int, size: int, /) -> bytes | memoryview:
        """Read bytes from file at given offset.

        For memory-mapped files, returned bytes are exposed as a
        ``memoryview`` of the mapping. Keeping that view alive may keep
        the memory map (and associated file resources/lock) alive.

        Parameters:
            offset: Byte offset from start of file.
            size: Number of bytes to read.

        """
        mv = self._mv
        if mv is not None:
            return mv[offset : offset + size]
        fh = self._fh
        with self._lock:
            fh.seek(offset)
            return fh.read(size)

    def _read_into(self, offset: int, buffer: NDArray[numpy.uint8], /) -> int:
        """Read bytes from file at given offset into existing buffer.

        Parameters:
            offset: Byte offset from start of file.
            buffer: Flat, writable uint8 numpy array to read into.

        Returns:
            Number of bytes read.

        """
        nbytes = len(buffer)
        mv = self._mv
        if mv is not None:
            n = min(nbytes, max(0, len(mv) - offset))
            buffer[:n] = numpy.frombuffer(mv[offset : offset + n], numpy.uint8)
            return n

        fh = self._fh
        with self._lock:
            fh.seek(offset)
            try:
                return fh.readinto(buffer)  # type: ignore[attr-defined, no-any-return]
            except (AttributeError, OSError):
                data = fh.read(nbytes)
                buffer[:] = numpy.frombuffer(data, numpy.uint8)
                return len(data)

    def _read_array(
        self,
        offset: int,
        count: int,
        dtype: DTypeLike,
        *,
        copy: bool = False,
        writable: bool = False,
        truncate: bool | None = False,
    ) -> NDArray[Any]:
        """Read numpy array from file at given offset.

        For memory-mapped files, returned data are exposed directly as a
        NumPy array view of the mapping (zero copy). Keeping that array alive
        may keep the memory map (and associated file resources/lock) alive.

        Parameters:
            offset:
                Byte offset from start of file.
            count:
                Number of elements to read. If ``-1``, read to end of file.
            dtype:
                Array element type.
            copy:
                If true, always return a detached copy in main memory.
                For memory-mapped files, bypass the direct-view fast path.
            writable:
                By default, return read-only array from memory-mapped file.
                Prevents accidental modification of underlying writable file.
                Has no effect for non-memory-mapped files (always writable).
            truncate:
                Allow partial reads of array.
                If None, log error on partial read.

        """
        dtype = numpy.dtype(dtype)
        itemsize = dtype.itemsize
        if offset < 0:
            msg = f'{offset=} < 0'
            raise ValueError(msg)
        if count < -1:
            msg = f'{count=} < -1'
            raise ValueError(msg)

        mv = self._mv
        if mv is not None:
            if count == -1:
                count = max(0, (len(mv) - offset) // itemsize)
            nbytes = count * itemsize
            size = min(nbytes, max(0, len(mv) - offset))
            n = size - size % itemsize
            array = numpy.frombuffer(
                mv[offset : offset + n],
                dtype,
            )
            if copy:
                array = array.copy()
            elif not writable and array.flags.writeable:
                array.flags.writeable = False
        elif count > -1:
            fh = self._fh
            nbytes = count * itemsize
            array = numpy.empty(count, dtype)
            with self._lock:
                fh.seek(offset)
                n = fh.readinto(array.data)  # type: ignore[attr-defined]
        else:
            fh = self._fh
            with self._lock:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                count = max(0, (size - offset) // itemsize)
                nbytes = count * itemsize
                array = numpy.empty(count, dtype)
                fh.seek(offset)
                n = fh.readinto(array.data)  # type: ignore[attr-defined]

        if n != nbytes:
            array = array[: n // itemsize]
            msg = f'expected {count} items, got {n // itemsize}'
            if truncate is None:
                logging.getLogger(__name__.split('.', 1)[0]).error(msg)
            elif not truncate:
                raise ValueError(msg)

        return array

    @cached_property
    def filesize(self) -> int:
        """Size of file in bytes."""
        if self._mm is not None:
            return len(self._mm)
        fh = self._fh
        try:
            return os.fstat(fh.fileno()).st_size
        except (AttributeError, io.UnsupportedOperation, OSError):
            pass
        with self._lock:
            pos = fh.tell()
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(pos)
        return size

    @property
    def writable(self) -> bool:
        """File is open for writing."""
        return self._fh.writable()

    @property
    def memmapped(self) -> bool:
        """File is memory-mapped."""
        return self._mm is not None

    @property
    def closed(self) -> bool:
        """File is closed."""
        return self._closed

    def close(self) -> None:
        """Close file."""
        self._closed = True  # always report file as closed
        self._mv = None  # do not release(), threads may hold local refs
        if self._mm is not None and self._mm is not self._fh:  # type: ignore[comparison-overlap]
            with contextlib.suppress(Exception):
                self._mm.close()
        if self._close:
            with contextlib.suppress(Exception):
                self._fh.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return f'<{self.__class__.__name__} {self._name!r}>'


class FileCache:
    """LRU cache of open file handles."""

    __slots__ = ('_files', '_memmap', '_size')

    _size: int
    _memmap: bool
    _files: collections.OrderedDict[str, BinaryFile]

    def __init__(self, size: int = 8, *, memmap: bool = False) -> None:
        self._size = max(1, size)
        self._memmap = memmap
        self._files = collections.OrderedDict()

    def read(self, path: str, /, offset: int, size: int) -> bytes | memoryview:
        """Return bytes from file at offset, opening file if not cached."""
        if path in self._files:
            self._files.move_to_end(path)
        else:
            if len(self._files) >= self._size:
                _, fh = self._files.popitem(last=False)
                with contextlib.suppress(Exception):
                    fh.close()
            self._files[path] = BinaryFile(path, memmap=self._memmap)
        return self._files[path]._read_at(offset, size)

    def close(self) -> None:
        """Close and clear all cached files."""
        for fh in self._files.values():
            with contextlib.suppress(Exception):
                fh.close()
        self._files.clear()


@final
class OirFile(BinaryFile):
    """OIR file.

    ``OirFile`` instances are not thread-safe. All attributes are read-only.

    ``OirFile`` instances must be closed with :py:meth:`OirFile.close`,
    which is automatically called when using the 'with' context manager.

    OIR files contain one image. Dimensions are ordered
    ``T, L, Z, C/S, Y, X`` (slowest to fastest varying).

    Dimension labels:

    - ``T``: time (timelapse). Coordinates in seconds.
    - ``L``: lambda (spectral / wavelength axis). Coordinates in nm.
    - ``Z``: depth (z-stack). Coordinates in micrometers.
    - ``C``: fluorescence channel (one per acquisition channel).
      Coordinate values are channel display names.
    - ``S``: sample (RGB color component, planar). Present instead of ``C``
      when ``colortype`` is ``'RGB'``.
      Coordinate values are channel display names.
    - ``Y``: image row. Coordinates in native units (pixel pitch * index).
    - ``X``: image column. Coordinates in native units (pixel pitch * index).

    ``Y`` and ``X`` are always present. Dimensions not part of the
    acquisition are always omitted. When ``squeeze=True``, acquired
    dimensions of length one are also omitted.

    Parameters:
        file:
            File name or seekable binary stream.
        mode:
            File open mode if ``file`` is a file name.
            If not specified, defaults to ``'r'``. Files are always opened
            in binary mode.
        multifile:
            Read OIR files split across companion files.
            Ignored for POIR archives.
        memmap:
            Map file into memory.
            Ignored if memory mapping is not available or if the stream does
            not support it.
        squeeze:
            Also remove acquired dimensions of length one from images.

    Raises:
        OirFileError: File is not in OIR or is corrupted.

    """

    _squeeze: bool
    _frame: OirFrameProperties
    _channels: list[OirChannel]
    _pixel_map: dict[
        tuple[int, int, int, str], list[tuple[int, int, int]]
    ]  # (t, l, z, chan) -> [(file_index, offset, length), ...]
    _ref_pixel_map: dict[
        str, list[tuple[int, int]]
    ]  # chan_guid -> [(offset, length), ...]
    _companion_files: list[str]  # paths of companion files
    _file_cache: FileCache | None  # open companion files
    _bmp_block: tuple[int, int] | None  # (offset, length) or None
    _producer: str  # producer software from header
    _ref_depth: int  # reference image bytes per sample, 0 = use main
    _ref_size: tuple[int, int]  # reference image (width, height), 0 = unknown
    _line_roi: tuple[float, float, float, float] | None
    _frame_positions: dict[str, list[float]]  # axis_type -> [position, ...]
    _axis_info: dict[
        str, dict[str, Any]
    ]  # axis_type -> {start, end, step, maxSize, enable}
    _pixel_length_x: float
    _pixel_length_y: float
    _xml_metadata: dict[METADATA, list[str]]

    @override
    def __init__(
        self,
        file: str | os.PathLike[Any] | IO[bytes],
        /,
        *,
        mode: Literal['r', 'r+'] | None = None,
        multifile: bool = True,
        memmap: bool = False,
        squeeze: bool = True,
    ) -> None:
        super().__init__(file, mode=mode, memmap=memmap)

        self._squeeze = bool(squeeze)
        self._companion_files = []
        self._file_cache = None
        try:
            self._parse()
            if multifile:
                self._load_companion_files()
        except OirFileError:
            self.close()
            raise
        except NotImplementedError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise OirFileError('invalid OIR file') from exc

    def _parse(self) -> None:
        """Parse OIR file header, block index, and metadata."""
        # header
        header = self._read_at(0, 96)
        if len(header) < 48:
            msg = f'not an OIR file, invalid {header=!r}'
            raise OirFileError(msg)
        magic = bytes(header[:16])
        if magic != b'OLYMPUSRAWFORMAT':
            msg = f'not an OIR file, invalid {magic=!r}'
            raise OirFileError(msg)
        # header[16:32]  # unknown fields (12, 0, 1, 2)
        declared_size, index_pos = struct.unpack_from('<QQ', header, 32)
        self._producer = (
            bytes(header[72:80])
            .decode('ascii', errors='replace')
            .rstrip('\x00')
            if len(header) >= 80
            else ''
        )

        actual_size = self.filesize
        if declared_size > actual_size:
            # TODO: test this with truncated OIR file
            logger().warning(
                '%r appears truncated: declared %d, actual %d bytes',
                self._name,
                declared_size,
                actual_size,
            )
        # elif actual_size > declared_size:
        #     # this is a common case
        #     logger().debug(
        #         '%r has %d trailing bytes after declared size',
        #         self._name,
        #         actual_size - declared_size,
        #     )

        # block index
        index_data = self._read_at(index_pos, declared_size - index_pos)
        block_offsets: list[int]
        if (
            len(index_data) < 4
            or struct.unpack_from('<I', index_data)[0] != 0xFFFFFFFF
        ):
            # TODO: obtain OIR file with bad index for testing
            # 0xFFFFFFFF marker and offset 96 are empirically observed
            logger().warning(
                '%r has bad block index, recovering by chain walk',
                self._name,
            )
            block_offsets = OirFile._recover_block_offsets(
                self._read_at, 96, declared_size
            )
            msg = (
                f'bad block index, recovered {block_offsets=!r}. '
                'Please submit a sample file at '
                'https://github.com/cgohlke/oirfile/issues'
            )
            raise NotImplementedError(msg)
        else:  # noqa: RET506
            n = (len(index_data) - 4) // 8
            block_offsets = []
            for (offset,) in struct.iter_unpack(
                '<Q', index_data[4 : 4 + n * 8]
            ):
                if offset == 0 or offset > declared_size:
                    break
                block_offsets.append(offset)

        # read block headers and categorize
        uid_pixel_pairs: list[tuple[str, int, int, int]] = []
        frame_props_list: list[str] = []
        xml_metadata: dict[METADATA, list[str]] = {}
        self._bmp_block = None

        i = 0
        while i < len(block_offsets):
            off = block_offsets[i]
            # read block header (8) + UID meta (12)
            # non-UID blocks only use the first 8 bytes
            header = self._read_at(off, 20)
            length, btype = struct.unpack_from('<II', header)

            if btype == BLOCK.UID:
                _, _, uid_len = struct.unpack_from('<III', header, 8)
                uid = bytes(self._read_at(off + 20, uid_len)).decode('ascii')
                # next block in index should be the paired pixel block
                if i + 1 < len(block_offsets):
                    next_off = block_offsets[i + 1]
                    data = self._read_at(next_off, 8)
                    plen, ptype = struct.unpack('<II', data)
                    if ptype == BLOCK.PIXEL:
                        uid_pixel_pairs.append((uid, 0, next_off + 8, plen))
                        i += 2
                        continue
                i += 1

            elif btype == BLOCK.FRAMEPROPERTIES:
                content = bytes(self._read_at(off + 8, length))
                xml_start = content.find(b'<?xml')
                if xml_start >= 0:
                    frame_props_list.append(
                        content[xml_start:].decode('utf-8')
                    )
                i += 1

            elif btype == BLOCK.METADATA:
                content = bytes(self._read_at(off + 8, length))
                # find all XML blocks within metadata content
                xml_marker = b'<?xml'
                start = 0
                while True:
                    pos = content.find(xml_marker, start)
                    if pos < 0:
                        break
                    # find end: next xml marker or end of content
                    next_pos = content.find(xml_marker, pos + 5)
                    if next_pos < 0:
                        xml_bytes = content[pos:]
                    else:
                        xml_bytes = content[pos:next_pos]
                    # trim trailing non-XML bytes
                    end = xml_bytes.rfind(b'>')
                    if end >= 0:
                        xml_bytes = xml_bytes[: end + 1]
                    xml_str = xml_bytes.decode('utf-8', errors='replace')
                    # identify by root element namespace prefix
                    ns = xml_str[:200]
                    if 'fileinfo:' in ns:
                        xml_metadata.setdefault(METADATA.FILEINFO, []).append(
                            xml_str
                        )
                    elif 'lsmimage:' in ns:
                        xml_metadata.setdefault(METADATA.LSMIMAGE, []).append(
                            xml_str
                        )
                    elif 'annotation:' in ns:
                        xml_metadata.setdefault(
                            METADATA.ANNOTATION, []
                        ).append(xml_str)
                    elif 'overlay:' in ns:
                        xml_metadata.setdefault(METADATA.OVERLAY, []).append(
                            xml_str
                        )
                    elif 'lut:' in ns:
                        xml_metadata.setdefault(METADATA.LUT, []).append(
                            xml_str
                        )
                    elif 'base:' in ns:
                        xml_metadata.setdefault(
                            METADATA.IMAGEDEFINITION, []
                        ).append(xml_str)
                    elif 'event:' in ns:
                        xml_metadata.setdefault(METADATA.EVENTLIST, []).append(
                            xml_str
                        )
                    elif 'cameraimage:' in ns:
                        xml_metadata.setdefault(
                            METADATA.CAMERAIMAGE, []
                        ).append(xml_str)
                    start = pos + 5
                i += 1

            elif btype == BLOCK.BMP:
                self._bmp_block = (off + 8, length)
                i += 1

            else:
                i += 1

        # parse frame properties
        self._parse_frame_properties(frame_props_list)

        # store raw frame properties XML for user access
        if frame_props_list:
            xml_metadata[METADATA.FRAMEPROPERTIES] = frame_props_list

        # parse lsmimage metadata
        self._xml_metadata = xml_metadata
        self._parse_lsmimage()
        self._parse_cameraimage()

        # build pixel map from UIDs
        self._parse_uids(uid_pixel_pairs)

        # extract per-frame coordinates
        self._parse_frame_coords(frame_props_list)

    def _load_companion_files(self) -> None:
        """Load companion file pixel data and frame positions."""
        if not self._path or not self._path.lower().endswith('.oir'):
            return
        prefix = os.path.splitext(self._path)[0]
        i = 1
        while True:
            companion = f'{prefix}_{i:05d}'
            try:
                pairs, frame_props = self._read_companion_blocks(companion, i)
            except FileNotFoundError:
                break
            for uid, file_index, pixel_offset, pixel_length in pairs:
                match = UID_SUFFIX_RE.search(uid)
                if match is None:
                    continue
                _a, _b, chan_guid, _blk = match.groups()
                axes = {
                    m.group(1): int(m.group(2))
                    for m in UID_AXIS_RE.finditer(uid[: match.start()])
                }
                l_idx = axes.get('l', 0)
                z_idx = axes.get('z', 0)
                t_idx = axes.get('t', 0)
                key = (t_idx, l_idx, z_idx, chan_guid)
                if key not in self._pixel_map:
                    self._pixel_map[key] = []
                self._pixel_map[key].append(
                    (file_index, pixel_offset, pixel_length)
                )
            for xml in frame_props:
                root = ElementTree.fromstring(xml)
                for elem in root.iter():
                    tag = (
                        elem.tag.split('}')[-1]
                        if '}' in elem.tag
                        else elem.tag
                    )
                    if tag != 'axisValue':
                        continue
                    axis_type = ''
                    position = 0.0
                    for child in elem:
                        ctag = (
                            child.tag.split('}')[-1]
                            if '}' in child.tag
                            else child.tag
                        )
                        if ctag == 'axisType' and child.text:
                            axis_type = child.text.strip()
                        elif ctag == 'position' and child.text:
                            position = float(child.text.strip())
                    if axis_type:
                        if axis_type not in self._frame_positions:
                            self._frame_positions[axis_type] = []
                        self._frame_positions[axis_type].append(position)
            self._companion_files.append(companion)
            i += 1
        if self._companion_files:
            self._file_cache = FileCache(
                size=max(8, len(self._companion_files) + 1),
                memmap=self.memmapped,
            )

    def _read_companion_blocks(
        self, path: str, file_index: int, /
    ) -> tuple[list[tuple[str, int, int, int]], list[str]]:
        """Read UID/pixel pairs and frame properties from companion file.

        Parameters:
            path:
                Absolute path to companion OIR file.
            file_index:
                File index (one-based) used to tag pixel block locations.

        Returns:
            Tuple of (uid_pixel_pairs, frame_props).

        """
        uid_pixel_pairs: list[tuple[str, int, int, int]] = []
        frame_props: list[str] = []
        try:
            with BinaryFile(path, memmap=self.memmapped) as bf:
                header = bf._read_at(0, 96)
                if len(header) < 48 or header[:16] != b'OLYMPUSRAWFORMAT':
                    logger().warning(
                        'companion %r is not a valid OIR file', path
                    )
                    return [], []
                declared_size, index_pos = struct.unpack_from(
                    '<QQ', header, 32
                )
                if bf.filesize < declared_size:
                    logger().warning('companion %r appears truncated', path)
                index_data = bf._read_at(index_pos, declared_size - index_pos)
                if (
                    len(index_data) < 4
                    or struct.unpack_from('<I', index_data)[0] != 0xFFFFFFFF
                ):
                    logger().warning(
                        'companion %r has bad block index, '
                        'recovering by chain walk',
                        path,
                    )
                    block_offsets: list[int] = OirFile._recover_block_offsets(
                        bf._read_at, 96, declared_size
                    )
                    msg = (
                        f'bad block index, recovered {block_offsets=!r}. '
                        'Please submit a sample file at '
                        'https://github.com/cgohlke/oirfile/issues'
                    )
                    raise NotImplementedError(msg)
                else:  # noqa: RET506
                    n = (len(index_data) - 4) // 8
                    block_offsets = []
                    for (offset,) in struct.iter_unpack(
                        '<Q', index_data[4 : 4 + n * 8]
                    ):
                        if offset == 0 or offset > declared_size:
                            break
                        block_offsets.append(offset)
                i = 0
                while i < len(block_offsets):
                    off = block_offsets[i]
                    # read block header (8) + UID meta (12)
                    # non-UID blocks only use the first 8 bytes
                    header = bf._read_at(off, 20)
                    if len(header) < 8:
                        break
                    length, btype = struct.unpack_from('<II', header)
                    if btype == BLOCK.UID:
                        if len(header) < 20:
                            i += 1
                            continue
                        _, _, uid_len = struct.unpack_from('<III', header, 8)
                        uid = bytes(bf._read_at(off + 20, uid_len)).decode(
                            'ascii'
                        )
                        if i + 1 < len(block_offsets):
                            next_off = block_offsets[i + 1]
                            pdata = bf._read_at(next_off, 8)
                            if len(pdata) == 8:
                                plen, ptype = struct.unpack('<II', pdata)
                                if ptype == BLOCK.PIXEL:
                                    uid_pixel_pairs.append(
                                        (uid, file_index, next_off + 8, plen)
                                    )
                                    i += 2
                                    continue
                        i += 1
                    elif btype == BLOCK.FRAMEPROPERTIES:
                        content = bytes(bf._read_at(off + 8, length))
                        xml_start = content.find(b'<?xml')
                        if xml_start >= 0:
                            frame_props.append(
                                content[xml_start:].decode('utf-8')
                            )
                        i += 1
                    else:
                        i += 1
        except FileNotFoundError:
            raise
        except (OSError, struct.error) as exc:
            logger().warning('cannot read companion %r: %s', path, exc)
        return uid_pixel_pairs, frame_props

    def _parse_frame_properties(self, frame_props: list[str], /) -> None:
        """Extract image dimensions from first FrameProperties XML."""
        if not frame_props:
            # metadata-only file (e.g., Map files)
            self._frame = OirFrameProperties(
                width=0,
                height=0,
                depth=0,
                bitspersample=0,
                colortype='',
                dtype=numpy.dtype('uint8'),
            )
            return

        root = ElementTree.fromstring(frame_props[0])

        def _find_text(tag: str) -> str:
            for elem in root.iter():
                local = (
                    elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
                )
                if local == tag and elem.text:
                    return elem.text.strip()
            return ''

        width = int(_find_text('width') or '0')
        height = int(_find_text('height') or '0')
        depth = int(_find_text('depth') or '0')
        bitspersample = int(_find_text('bitCounts') or '0')
        colortype = _find_text('colorType')

        dtype: numpy.dtype[Any]
        if depth <= 1:
            dtype = numpy.dtype('<u1')
        elif depth <= 2:
            dtype = numpy.dtype('<u2')
        elif depth <= 4:
            # depth=4 bytes per sample stored as 32-bit float in OIR
            dtype = numpy.dtype('<f4')
        else:
            dtype = numpy.dtype(f'<u{depth}')

        self._frame = OirFrameProperties(
            width=width,
            height=height,
            depth=depth,
            bitspersample=bitspersample,
            colortype=colortype,
            dtype=dtype,
        )

    def _parse_cameraimage(self) -> None:
        """Parse cameraimage and imagedefinition metadata."""
        self._ref_depth = 0
        self._ref_size = (0, 0)

        # depth from elementChannel in CAMERAIMAGE
        xmls = self._xml_metadata.get(METADATA.CAMERAIMAGE)
        if xmls:
            for xml in xmls:
                root = ElementTree.fromstring(xml)
                for elem in root.iter():
                    tag = (
                        elem.tag.split('}')[-1]
                        if '}' in elem.tag
                        else elem.tag
                    )
                    if tag == 'elementChannel':
                        for child in elem:
                            ctag = (
                                child.tag.split('}')[-1]
                                if '}' in child.tag
                                else child.tag
                            )
                            if ctag == 'depth' and child.text:
                                depth = int(child.text.strip())
                                if depth > 0:
                                    self._ref_depth = depth
                                    break
                    if self._ref_depth:
                        break
                if self._ref_depth:
                    break

        # reference image dimensions from IMAGEDEFINITION
        ids = self._xml_metadata.get(METADATA.IMAGEDEFINITION)
        if ids:
            root = ElementTree.fromstring(ids[0])
            w = h = 0
            for elem in root.iter():
                tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
                if tag == 'width' and elem.text and not w:
                    w = int(elem.text.strip())
                elif tag == 'height' and elem.text and not h:
                    h = int(elem.text.strip())
            if w > 0 and h > 0:
                self._ref_size = (w, h)

    def _parse_lsmimage(self) -> None:
        """Parse lsmimage metadata XML for channel and axis info."""
        self._channels = []
        self._axis_info = {}
        self._pixel_length_x = 0.0
        self._pixel_length_y = 0.0
        self._line_roi = None

        xmls = self._xml_metadata.get(METADATA.LSMIMAGE)
        xml = xmls[0] if xmls else None
        if xml is None:
            return

        root = ElementTree.fromstring(xml)

        # extract channel information from commonphase:channel elements
        for elem in root.iter():
            tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
            if tag == 'channel':
                chan_id = elem.get('id', '')
                order_str = elem.get('order', '0')
                order = int(order_str) if order_str else 0
                name = ''
                start_wl: float | None = None
                end_wl: float | None = None
                for child in elem.iter():
                    ctag = (
                        child.tag.split('}')[-1]
                        if '}' in child.tag
                        else child.tag
                    )
                    if ctag == 'name' and child.text:
                        name = child.text.strip()
                    elif ctag == 'startWavelength' and child.text:
                        start_wl = float(child.text.strip())
                    elif ctag == 'endWavelength' and child.text:
                        end_wl = float(child.text.strip())

                if chan_id:
                    self._channels.append(
                        OirChannel(
                            id=chan_id,
                            name=name,
                            order=order,
                            start_wavelength=start_wl,
                            end_wavelength=end_wl,
                        )
                    )

        # deduplicate channels (same ID may appear multiple times)
        seen: set[str] = set()
        unique_channels: list[OirChannel] = []
        for ch in self._channels:
            if ch.id not in seen:
                seen.add(ch.id)
                unique_channels.append(ch)
        self._channels = sorted(unique_channels, key=lambda c: c.order)

        # extract axis information
        for elem in root.iter():
            tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
            if tag != 'axis':
                continue
            # axis elements with attributes are axis definitions
            enable = elem.get('enable')
            if enable is None:
                continue

            axis_type = ''
            info: dict[str, Any] = {'enable': enable == 'true'}
            for child in elem:
                ctag = (
                    child.tag.split('}')[-1] if '}' in child.tag else child.tag
                )
                if ctag == 'axis' and child.text:
                    axis_type = child.text.strip()
                elif ctag == 'startPosition' and child.text:
                    info['start'] = float(child.text.strip())
                elif ctag == 'endPosition' and child.text:
                    info['end'] = float(child.text.strip())
                elif ctag == 'step' and child.text:
                    info['step'] = float(child.text.strip())
                elif ctag == 'maxSize' and child.text:
                    info['maxSize'] = int(child.text.strip())

            if axis_type and info.get('enable', False):
                self._axis_info[axis_type] = info

        # extract pixel lengths
        for elem in root.iter():
            tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
            if tag == 'length':
                for child in elem:
                    ctag = (
                        child.tag.split('}')[-1]
                        if '}' in child.tag
                        else child.tag
                    )
                    if ctag == 'x' and child.text:
                        self._pixel_length_x = float(child.text.strip())
                    elif ctag == 'y' and child.text:
                        self._pixel_length_y = float(child.text.strip())
                break

        # extract line ROI coordinates from region definitions
        self._line_roi = None
        for elem in root.iter():
            tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
            if tag == 'coordinates':
                x1 = elem.get('x1')
                y1 = elem.get('y1')
                x2 = elem.get('x2')
                y2 = elem.get('y2')
                if (
                    x1 is not None
                    and y1 is not None
                    and x2 is not None
                    and y2 is not None
                ):
                    self._line_roi = (
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2),
                    )
                    break

    def _parse_uids(
        self,
        uid_pixel_pairs: list[tuple[str, int, int, int]],
        /,
    ) -> None:
        """Parse UIDs and build pixel data mapping."""
        self._pixel_map = {}
        self._ref_pixel_map = {}

        for uid, file_index, pixel_offset, pixel_length in uid_pixel_pairs:
            if uid.startswith('REF_'):
                # REF_LSM0_<guid>_<block>; always in main file (file_index==0)
                parts = uid.split('_')
                if len(parts) >= 4:
                    # guid is parts[2:-1] joined (guid contains dashes)
                    guid = '_'.join(parts[2:-1])
                    if guid not in self._ref_pixel_map:
                        self._ref_pixel_map[guid] = []
                    self._ref_pixel_map[guid].append(
                        (pixel_offset, pixel_length)
                    )
                continue

            match = UID_SUFFIX_RE.search(uid)
            if match is None:
                continue
            _a, _b, chan_guid, _blk = match.groups()
            axes = {
                m.group(1): int(m.group(2))
                for m in UID_AXIS_RE.finditer(uid[: match.start()])
            }
            l_idx = axes.get('l', 0)
            z_idx = axes.get('z', 0)
            t_idx = axes.get('t', 0)
            key = (t_idx, l_idx, z_idx, chan_guid)
            if key not in self._pixel_map:
                self._pixel_map[key] = []
            self._pixel_map[key].append(
                (file_index, pixel_offset, pixel_length)
            )

        # sort blocks within each plane by original order
        # (they are already in order from the block index)

    def _parse_frame_coords(self, frame_props: list[str], /) -> None:
        """Extract per-frame axis positions from FrameProperties blocks."""
        self._frame_positions = {}

        for xml in frame_props:
            root = ElementTree.fromstring(xml)

            for elem in root.iter():
                tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
                if tag != 'axisValue':
                    continue

                axis_type = ''
                position = 0.0
                for child in elem:
                    ctag = (
                        child.tag.split('}')[-1]
                        if '}' in child.tag
                        else child.tag
                    )
                    if ctag == 'axisType' and child.text:
                        axis_type = child.text.strip()
                    elif ctag == 'position' and child.text:
                        position = float(child.text.strip())

                if axis_type:
                    if axis_type not in self._frame_positions:
                        self._frame_positions[axis_type] = []
                    self._frame_positions[axis_type].append(position)

    @staticmethod
    def _recover_block_offsets(
        read: Any,
        start: int,
        end: int,
        /,
    ) -> list[int]:
        """Return block offsets from walking chain when index is unusable."""
        offsets: list[int] = []
        pos = start
        while pos + 8 <= end:
            data = read(pos, 8)
            if len(data) < 8:
                break
            (payload_len,) = struct.unpack_from('<I', data)
            offsets.append(pos)
            pos += 8 + payload_len
        return offsets

    @cached_property
    def dtype(self) -> numpy.dtype[Any]:
        """NumPy data type of image."""
        return self._frame.dtype

    @property
    def bitspersample(self) -> int:
        """Number of significant bits per sample."""
        return self._frame.bitspersample

    @property
    def colortype(self) -> str:
        """Color type string, for example ``'GrayScale'`` or ``'RGB'``."""
        ct = self._frame.colortype
        return 'GrayScale' if ct == 'GlayScale' else ct

    @cached_property
    def sizes(self) -> dict[str, int]:
        """Ordered mapping of dimension name to length.

        Dimension order is ``T, L, Z, C, Y, X`` (or ``S`` instead of ``C``
        for RGB images). ``Y`` and ``X`` are always present. Dimensions not
        part of the acquisition are always omitted. When ``squeeze=True``,
        acquired dimensions of length one are also omitted.

        """
        if not self._pixel_map:
            return {}

        extents = self._axis_extents
        nt = extents[0][1]
        nl = extents[1][1]
        nz = extents[2][1]
        nc = len({chan for _, _, _, chan in self._pixel_map})

        # RGB channels are labeled 'S' (samples), others 'C'
        chan_label = 'S' if self._frame.colortype == 'RGB' else 'C'

        sizes: dict[str, int] = {}

        if ('TIMELAPSE' in self._axis_info or nt > 1) and (
            not self._squeeze or nt > 1
        ):
            sizes['T'] = nt
        if ('LAMBDA' in self._axis_info or nl > 1) and (
            not self._squeeze or nl > 1
        ):
            sizes['L'] = nl
        if ('ZSTACK' in self._axis_info or nz > 1) and (
            not self._squeeze or nz > 1
        ):
            sizes['Z'] = nz
        if not self._squeeze or nc > 1:
            sizes[chan_label] = nc
        sizes['Y'] = self._frame.height
        sizes['X'] = self._frame.width

        # For concatenated scans (e.g. long line scans stored as one key),
        # the actual Y extent may exceed the per-frame height stored in XML.
        # Compute actual Y from total pixel data bytes across all blocks.
        if self._frame.width > 0 and self._frame.depth > 0:
            max_actual_height = max(
                sum(length for _, _, length in blocks)
                // (self._frame.width * self._frame.depth)
                for blocks in self._pixel_map.values()
            )
            sizes['Y'] = max(sizes['Y'], max_actual_height)

        if (
            'Y' in sizes
            and 'T' not in sizes
            and 'TIMELAPSE' in self._axis_info
            and (
                int(self._axis_info['TIMELAPSE'].get('maxSize', -1))
                == sizes['Y']
            )
        ):
            # line-scan kymograph: Y is slow-scan time axis, not spatial
            return {
                'T': sizes['Y'],
                **{ax: sz for ax, sz in sizes.items() if ax != 'Y'},
            }

        return sizes

    @cached_property
    def _axis_extents(self) -> tuple[tuple[int, int], ...]:
        """Return (base, size) of T, L, and Z axis indices in pixel map."""
        extents: list[tuple[int, int]] = []
        t_ids, l_ids, z_ids, _ = zip(*self._pixel_map, strict=True)
        for ids in (t_ids, l_ids, z_ids):
            # companion files opened alone may start at later index
            base = min(ids)
            extents.append((base, max(ids) - base + 1))
        return tuple(extents)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of image."""
        return tuple(self.sizes.values())

    @property
    def dims(self) -> tuple[str, ...]:
        """Dimension names of image."""
        return tuple(self.sizes.keys())

    @property
    def ndim(self) -> int:
        """Number of image dimensions."""
        return len(self.sizes)

    @property
    def nbytes(self) -> int:
        """Number of bytes consumed by image."""
        size = 1
        for i in self.sizes.values():
            size *= i
        return size * self.dtype.itemsize

    @property
    def size(self) -> int:
        """Number of elements in image."""
        size = 1
        for i in self.sizes.values():
            size *= i
        return size

    @property
    def producer(self) -> str:
        """Producer of file."""
        return self._producer

    @cached_property
    def channels(self) -> tuple[OirChannel, ...]:
        """Channel information."""
        return tuple(self._channels)

    @cached_property
    def timestamps(self) -> NDArray[Any] | None:
        """Return timestamps of TZ frames in seconds."""
        timestamps = self._frame_positions.get('TIMELAPSE')
        if timestamps is None:
            return None
        ts = numpy.asarray(timestamps)
        ts /= 1000.0
        return ts

    @cached_property
    def is_linescan(self) -> bool:
        """Image is line-scan kymograph."""
        sizes = self.sizes
        return (
            'T' in sizes
            and 'Y' not in sizes
            and 'TIMELAPSE' in self._axis_info
            and (
                int(self._axis_info['TIMELAPSE'].get('maxSize', -1))
                == sizes['T']
            )
        )

    @cached_property
    def scanner(self) -> OirScanner | None:
        """Scanner properties."""
        xmls = self._xml_metadata.get(METADATA.LSMIMAGE)
        xml = xmls[0] if xmls else None
        if xml is None:
            return None

        ns = {
            'lsmimage': 'http://www.olympus.co.jp/hpf/model/lsmimage',
            'commonparam': 'http://www.olympus.co.jp/hpf/model/commonparam',
        }

        root = ElementTree.fromstring(xml)
        for elem in root.findall('.//lsmimage:scannerType', namespaces=ns):
            if elem.text is not None:
                scanner_type = elem.text.strip()
                break
        else:
            return None

        scanner = None
        for settings in root.findall(
            './/lsmimage:scannerSettings', namespaces=ns
        ):
            if settings.get('type') == scanner_type:
                scanner = settings
                break
        else:
            return None

        def _get(path: str, default: Any) -> Any:
            for elem in scanner.findall(
                './/commonparam:' + path, namespaces=ns
            ):
                if elem.text is not None:
                    return elem.text.strip()
            return default

        return OirScanner(
            type=scanner_type,
            width=int(_get('width', 0)),
            height=int(_get('height', 0)),
            speed=float(_get('speed', 0.0)),
            roundtrip=_get('roundtrip', 'false').lower() == 'true',
            pixel_speed=float(_get('pixelSpeed', 0.0)),
            line_speed=float(_get('lineSpeed', 0.0)),
            frame_speed=float(_get('frameSpeed', 0.0)),
            series_interval=float(_get('seriesInterval', 0.0)),
            focus=int(_get('focus', 0)),
        )

    @cached_property
    def coords(self) -> dict[str, NDArray[Any]]:
        """Mapping of dimension names to physical coordinate arrays."""
        coords: dict[str, NDArray[Any]] = {}
        sizes = self.sizes

        if self.is_linescan:
            scanner = self.scanner
            if scanner is not None and scanner.series_interval > 0.0:
                coords['T'] = numpy.linspace(
                    0.0,
                    (sizes['T'] - 1) * scanner.series_interval / 1000.0,
                    sizes['T'],
                )
        elif 'T' in sizes:
            nframes = sizes.get('L', 1) * sizes.get('Z', 1)
            positions = self._frame_positions.get('TIMELAPSE')
            if positions and len(positions) == nframes * sizes['T']:
                coords['T'] = numpy.array(positions)[::nframes] / 1000.0
            else:
                info = self._axis_info.get('TIMELAPSE', {})
                start = info.get('start', 0.0)
                step = info.get('step', 1.0)
                if (start != 0.0 or step != 1.0) and step > 0.0:
                    coords['T'] = numpy.linspace(
                        start, start + (sizes['T'] - 1) * step, sizes['T']
                    )

        if 'L' in sizes:
            positions = self._frame_positions.get('LAMBDA')
            if positions and len(set(positions)) >= sizes['L']:
                l_coords = sorted(set(positions))
                coords['L'] = numpy.array(l_coords[: sizes['L']])
            else:
                info = self._axis_info.get('LAMBDA', {})
                start = info.get('start', 0.0)
                step = info.get('step', 1.0)
                if start != 0.0 or step != 1.0:
                    coords['L'] = numpy.linspace(
                        start, start + (sizes['L'] - 1) * step, sizes['L']
                    )

        if 'Z' in sizes:
            positions = self._frame_positions.get('ZSTACK')
            if positions and len(set(positions)) >= sizes['Z']:
                # Same deduplication as T: each Z position is recorded once
                # per channel, so collapse repeats before sorting.
                z_coords = sorted(set(positions))
                coords['Z'] = numpy.array(z_coords[: sizes['Z']])
            else:
                info = self._axis_info.get('ZSTACK', {})
                start = info.get('start', 0.0)
                step = info.get('step', 1.0)
                if start != 0.0 or step != 1.0:
                    coords['Z'] = numpy.linspace(
                        start, start + (sizes['Z'] - 1) * step, sizes['Z']
                    )

        chan_label = 'C' if 'C' in sizes else 'S' if 'S' in sizes else ''
        if chan_label:
            channel_guids = self._get_ordered_channel_guids()
            names = []
            for guid in channel_guids:
                ch = next((c for c in self._channels if c.id == guid), None)
                names.append(ch.name if ch else guid)
            coords[chan_label] = numpy.array(names)

        if 'Y' in sizes and self._pixel_length_y > 0:
            coords['Y'] = numpy.linspace(
                0.0, (sizes['Y'] - 1) * self._pixel_length_y, sizes['Y']
            )

        if 'X' in sizes and self._pixel_length_x > 0:
            coords['X'] = numpy.linspace(
                0.0, (sizes['X'] - 1) * self._pixel_length_x, sizes['X']
            )

        return coords

    @cached_property
    def coord_units(self) -> dict[str, str]:
        """Coordinate unit strings per axis.

        Map dimension character codes to their full name unit string.
        Only axes with numeric coordinates are included.

        """
        units: dict[str, str] = {}
        sizes = self.sizes
        if 'T' in sizes:
            units['T'] = 'second'
        if 'L' in sizes:
            units['L'] = 'nanometer'
        if 'Z' in sizes:
            units['Z'] = 'micrometer'
        if 'Y' in sizes and self._pixel_length_y > 0:
            units['Y'] = 'micrometer'
        if 'X' in sizes and self._pixel_length_x > 0:
            units['X'] = 'micrometer'
        return units

    @cached_property
    def coord_offsets(self) -> dict[str, float]:
        """Coordinate offsets (first pixel position) per axis.

        Map dimension character codes to the coordinate value of the
        first pixel. Only axes with numeric coordinates are included.

        """
        offsets: dict[str, float] = {}
        sizes = self.sizes
        if self.is_linescan:
            offsets['T'] = 0.0
        elif 'T' in sizes:
            nframes = sizes.get('L', 1) * sizes.get('Z', 1)
            positions = self._frame_positions.get('TIMELAPSE')
            if positions and len(positions) == nframes * sizes['T']:
                offsets['T'] = float(positions[0]) / 1000.0
            else:
                info = self._axis_info.get('TIMELAPSE', {})
                start = info.get('start', 0.0)
                if start != 0.0:
                    offsets['T'] = start
        if 'L' in sizes:
            positions = self._frame_positions.get('LAMBDA')
            if positions:
                offsets['L'] = float(min(set(positions)))
            else:
                info = self._axis_info.get('LAMBDA', {})
                start = info.get('start', 0.0)
                if start != 0.0:
                    offsets['L'] = start
        if 'Z' in sizes:
            positions = self._frame_positions.get('ZSTACK')
            if positions:
                offsets['Z'] = float(min(set(positions)))
            else:
                info = self._axis_info.get('ZSTACK', {})
                start = info.get('start', 0.0)
                if start != 0.0:
                    offsets['Z'] = start
        if 'Y' in sizes and self._pixel_length_y > 0:
            offsets['Y'] = 0.0
        if 'X' in sizes and self._pixel_length_x > 0:
            offsets['X'] = 0.0
        return offsets

    @cached_property
    def coord_scales(self) -> dict[str, float]:
        """Coordinate step sizes per axis.

        Map dimension character codes to the spacing between consecutive
        coordinate values. Only axes with numeric, regularly spaced
        coordinates are included.

        """
        scales: dict[str, float] = {}
        sizes = self.sizes
        if self.is_linescan:
            scanner = self.scanner
            if scanner is not None and scanner.series_interval > 0.0:
                scales['T'] = scanner.series_interval / 1000.0
        elif 'T' in sizes and sizes['T'] > 1:
            nframes = sizes.get('L', 1) * sizes.get('Z', 1)
            positions = self._frame_positions.get('TIMELAPSE')
            if positions and len(positions) == nframes * sizes['T']:
                scales['T'] = float(positions[nframes]) / 1000.0
            else:
                info = self._axis_info.get('TIMELAPSE', {})
                step = info.get('step', 1.0)
                if step != 1.0 and step > 0.0:
                    scales['T'] = step
        if 'L' in sizes and sizes['L'] > 1:
            positions = self._frame_positions.get('LAMBDA')
            if positions:
                l_sorted = sorted(set(positions))
                if len(l_sorted) > 1:
                    scales['L'] = l_sorted[1] - l_sorted[0]
            else:
                info = self._axis_info.get('LAMBDA', {})
                step = info.get('step', 1.0)
                if step != 1.0:
                    scales['L'] = step
        if 'Z' in sizes and sizes['Z'] > 1:
            positions = self._frame_positions.get('ZSTACK')
            if positions:
                z_sorted = sorted(set(positions))
                if len(z_sorted) > 1:
                    scales['Z'] = z_sorted[1] - z_sorted[0]
            else:
                info = self._axis_info.get('ZSTACK', {})
                step = info.get('step', 1.0)
                if step != 1.0:
                    scales['Z'] = step
        if 'Y' in sizes and self._pixel_length_y > 0:
            scales['Y'] = self._pixel_length_y
        if 'X' in sizes and self._pixel_length_x > 0:
            scales['X'] = self._pixel_length_x
        return scales

    @cached_property
    def reference(self) -> OirReference | None:
        """Reference image, or None if not present.

        Reference images are full-field overview images stored alongside
        certain acquisition modes like line scans.

        """
        if not self._ref_pixel_map:
            return None

        # determine reference image depth and dtype
        # REF_CAMERA blocks use the camera's own depth,
        # not the main image depth
        ref_depth = (
            self._ref_depth if self._ref_depth > 0 else self._frame.depth
        )
        if ref_depth <= 1:
            ref_dtype: numpy.dtype[Any] = numpy.dtype('<u1')
        elif ref_depth <= 2:
            ref_dtype = numpy.dtype('<u2')
        elif ref_depth <= 4:
            ref_dtype = numpy.dtype('<f4')
        else:
            ref_dtype = numpy.dtype(f'<u{ref_depth}')

        # compute height and width from total pixel count of first channel
        first_blocks = next(iter(self._ref_pixel_map.values()))
        total_bytes = sum(length for _, length in first_blocks)
        total_pixels = total_bytes // ref_depth
        if total_pixels == 0:
            return None

        # use IMAGEDEFINITION dimensions when available and consistent
        sq = math.isqrt(total_pixels)
        ref_w, ref_h = self._ref_size
        if ref_w > 0 and ref_h > 0 and ref_w * ref_h == total_pixels:
            width = ref_w
            height = ref_h
        elif sq * sq == total_pixels:
            # square image
            width = sq
            height = sq
        elif self._frame.height > 0 and total_pixels % self._frame.height == 0:
            # matching height: scan lines match between LSM and camera
            height = self._frame.height
            width = total_pixels // self._frame.height
        elif self._frame.width > 0 and total_pixels % self._frame.width == 0:
            # fall back to frame width as row stride
            width = self._frame.width
            height = total_pixels // self._frame.width
        else:
            # no divisor match; treat as single row
            width = total_pixels
            height = 1

        return OirReference(
            self, height, width, self._ref_pixel_map, self._line_roi, ref_dtype
        )

    @cached_property
    def thumbnail(self) -> bytes | None:
        """Thumbnail image as BMP bytes, or None if not present.

        Returns raw Windows BMP file bytes that can be written to a ``.bmp``
        file or decoded with an image library.

        """
        if self._bmp_block is None:
            return None
        data = bytes(self._read_at(*self._bmp_block))
        # strip OIR-specific 'BMP ' 4-byte prefix
        if data[:4] == b'BMP ':
            data = data[4:]
        return data

    def _get_ordered_channel_guids(self) -> tuple[str, ...]:
        """Return channel GUIDs in order from pixel map."""
        chan_ids: set[str] = set()
        for _, _, _, chan in self._pixel_map:
            chan_ids.add(chan)

        # sort by channel order from metadata
        ordered = []
        for ch in self._channels:
            if ch.id in chan_ids:
                ordered.append(ch.id)
                chan_ids.discard(ch.id)
        # append any remaining channels not in metadata
        ordered.extend(sorted(chan_ids))
        return tuple(ordered)

    @override
    @cached_property
    def attrs(self) -> dict[str, Any]:
        """Image metadata as dict."""
        attrs: dict[str, Any] = {
            'filepath': self._path,
            'bitspersample': self.bitspersample,
            'colortype': self.colortype,
        }
        if self.datetime is not None:
            attrs['datetime'] = self.datetime
        for key in ('coord_offsets', 'coord_scales', 'coord_units'):
            if key not in attrs:
                value = getattr(self, key)
                if value:
                    attrs[key] = dict(value)
        if self._channels:
            attrs['channel_wavelengths'] = {
                ch.name: (ch.start_wavelength, ch.end_wavelength)
                for ch in self._channels
            }

        return attrs

    @cached_property
    def xml_metadata(self) -> types.MappingProxyType[METADATA, list[str]]:
        """Metadata XML strings keyed by :py:class:`METADATA` type.

        The mapping maps :py:class:`METADATA` integer keys to lists of raw XML
        strings for each metadata block type present in the file.
        Most types have one entry. ``METADATA.LUT`` and
        ``METADATA.CAMERAIMAGE`` may have multiple (one per channel).
        ``METADATA.FRAMEPROPERTIES`` has one entry per acquired plane.

        """
        return types.MappingProxyType(self._xml_metadata)

    @cached_property
    def datetime(self) -> str | None:
        """Image creation date and time string, or None if absent."""
        xmls = self._xml_metadata.get(METADATA.LSMIMAGE)
        if not xmls:
            return None
        root = ElementTree.fromstring(xmls[0])
        for e in root.iter():
            tag = e.tag.split('}')[-1] if '}' in e.tag else e.tag
            if tag == 'creationDateTime' and e.text:
                return e.text.strip()
        return None

    @property
    def companion_files(self) -> tuple[str, ...]:
        """Absolute paths of companion OIR files, if any."""
        return tuple(self._companion_files)

    @override
    def close(self) -> None:
        """Close file and all open companion files."""
        if self._file_cache is not None:
            self._file_cache.close()
            self._file_cache = None
        super().close()

    def asarray(self, *, out: OutputType = None) -> NDArray[Any]:
        """Return image data as NumPy array.

        Parameters:
            out:
                Output destination for image data.
                If ``None``, create a new NumPy array in main memory.
                If ``'memmap'``, create a memory-mapped array in a
                temporary file.
                If a ``numpy.ndarray``, a writable, initialized array
                of :py:attr:`shape` and :py:attr:`dtype`.
                If a ``file name`` or ``open file``, create a
                memory-mapped array in the specified file.

        Returns:
            NumPy array containing image data.

        """
        sizes = self.sizes
        if not sizes or not self._pixel_map:
            return numpy.zeros(self.shape, self._frame.dtype)

        shape = tuple(sizes.values())
        out = create_output(
            out, shape=shape, dtype=self._frame.dtype, fillvalue=0
        )

        channel_guids = self._get_ordered_channel_guids()

        is_linescan = self.is_linescan
        (t_base, _), (l_base, _), (z_base, _) = self._axis_extents
        c_map = {v: i for i, v in enumerate(channel_guids)}

        for (
            t_idx,
            l_idx,
            z_idx,
            chan_guid,
        ), blocks in self._pixel_map.items():
            # compute indices into output array
            idx: list[int | slice] = []
            for dim in sizes:
                if dim == 'T' and not is_linescan:
                    idx.append(t_idx - t_base)
                elif dim == 'L':
                    idx.append(l_idx - l_base)
                elif dim == 'Z':
                    idx.append(z_idx - z_base)
                elif dim in {'C', 'S'}:
                    idx.append(c_map.get(chan_guid, 0))
                else:
                    idx.append(slice(None))

            # read pixel blocks for this plane
            chunks = []
            for file_index, offset, length in blocks:
                if file_index == 0:
                    chunks.append(self._read_at(offset, length))
                else:
                    assert self._file_cache is not None
                    chunks.append(
                        self._file_cache.read(
                            self._companion_files[file_index - 1],
                            offset,
                            length,
                        )
                    )
            plane_bytes = b''.join(chunks)
            # truncated data may end mid-sample
            plane_data: NDArray[Any] = numpy.frombuffer(
                plane_bytes,
                dtype=self._frame.dtype,
                count=len(plane_bytes) // self._frame.dtype.itemsize,
            )
            y_size = sizes.get(
                'T' if self.is_linescan else 'Y', self._frame.height
            )
            expected = y_size * self._frame.width
            if len(plane_data) > 0:
                # detect and pad incomplete planes
                if len(plane_data) < expected:
                    logger().warning(
                        'incomplete plane at (t=%d, l=%d, z=%d, chan=%s): '
                        '%d < %d bytes; padding with zeros',
                        t_idx,
                        l_idx,
                        z_idx,
                        chan_guid,
                        len(plane_data) * self._frame.dtype.itemsize,
                        expected * self._frame.dtype.itemsize,
                    )
                    padded = numpy.zeros(expected, dtype=self._frame.dtype)
                    padded[: len(plane_data)] = plane_data
                    plane_data = padded

                plane_data = plane_data[:expected].reshape(
                    y_size, self._frame.width
                )
                out[tuple(idx)] = plane_data

        return out

    def asxarray(self, *, out: OutputType = None) -> DataArray:
        """Return image data as xarray DataArray.

        Parameters:
            out:
                Output destination for image data.
                Passed to :py:meth:`asarray`.

        Returns:
            :py:class:`xarray.DataArray`
                Image data with coordinates, dimensions, and attributes.

        """
        from xarray import DataArray

        return DataArray(
            self.asarray(out=out),
            coords=self.coords,
            dims=self.dims,
            name=self._name,
            attrs=self.attrs,
        )

    def __str__(self) -> str:
        return indent(
            repr(self),
            f'path: {self._path}',
            self.reference or '',
        )

    @override
    def __repr__(self) -> str:
        dims = ', '.join(f'{k}: {v}' for k, v in self.sizes.items())
        return f'<OirFile {self._name!r} ({dims}) {self._frame.dtype}>'


@final
class PoirFile(collections.abc.Mapping[str, OirFile]):
    """POIR file.

    POIR files are ZIP archives containing one or more OIR files.
    ``PoirFile`` implements the :py:class:`collections.abc.Mapping` interface,
    mapping OIR file paths within the archive to lazily opened
    :py:class:`OirFile` instances.

    ``PoirFile`` instances must be closed with :py:meth:`PoirFile.close`,
    which is automatically called when using the 'with' context manager.

    Parameters:
        file:
            Path to POIR file or readable binary stream.
        squeeze:
            Passed to each :py:class:`OirFile`.

    Raises:
        OirFileError: File is not a valid POIR (ZIP) archive.

    """

    _squeeze: bool
    _path: str
    _name: str
    _zipfile: zipfile.ZipFile
    _names: list[str]  # OIR entry names in archive order
    _cache: dict[str, OirFile]  # open OirFile instances keyed by name

    def __init__(
        self,
        file: str | os.PathLike[Any] | IO[bytes],
        /,
        *,
        squeeze: bool = True,
    ) -> None:
        self._path = ''
        self._squeeze = bool(squeeze)
        self._cache = {}
        try:
            self._zipfile = zipfile.ZipFile(file, 'r')
        except zipfile.BadZipFile as exc:
            raise OirFileError('not a POIR file, invalid ZIP archive') from exc
        self._names = [
            info.filename
            for info in self._zipfile.infolist()
            if info.filename.lower().endswith('.oir')
        ]
        if isinstance(file, (str, os.PathLike)):
            self._path = os.path.abspath(file)
        self._name = (
            os.path.basename(self._path)
            if self._path
            else getattr(file, 'name', None) or type(file).__name__
        )

    @override
    def __getitem__(self, name: str) -> OirFile:
        if name not in self._cache:
            if name not in self._names:
                raise KeyError(name)
            stream = io.BytesIO(self._zipfile.read(name))
            stream.name = name
            self._cache[name] = OirFile(stream, squeeze=self._squeeze)
        return self._cache[name]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    @override
    def __len__(self) -> int:
        return len(self._names)

    @override
    def __repr__(self) -> str:
        return f'<PoirFile {self._name!r} ({len(self._names)} OIR files)>'

    def __str__(self) -> str:
        lines = [repr(self)]
        for name in self._names:
            if name in self._cache:
                lines.append(f'  {self._cache[name]}')
            else:
                lines.append(f'  {name}')
        return '\n'.join(lines)

    @property
    def closed(self) -> bool:
        """File is closed."""
        return self._zipfile.fp is None

    @property
    def filepath(self) -> str:
        """Absolute path to file, or empty string if no path is available."""
        return self._path

    @property
    def filename(self) -> str:
        """Basename of file path, or empty string if no path is available."""
        return os.path.basename(self._path)

    @property
    def dirname(self) -> str:
        """Directory containing file, or empty string if no path available."""
        return os.path.dirname(self._path)

    @property
    def name(self) -> str:
        """Display name of file."""
        return self._name

    def close(self) -> None:
        """Close POIR file and all open OIR files."""
        for oir in self._cache.values():
            oir.close()
        self._cache.clear()
        with contextlib.suppress(Exception):
            self._zipfile.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


@final
class MpoirFile(collections.abc.Mapping[str, PoirFile]):
    """MPOIR file or directory with matl.omp2info tile layout.

    MPOIR files are ZIP archives containing an ``matl.omp2info`` tile layout
    file and one POIR file per field of a mosaic or multi-position acquisition.
    ``MpoirFile`` also handles standalone ``matl.omp2info`` files found
    alongside POIR files on the filesystem.

    ``MpoirFile`` maps POIR file names to lazily opened :py:class:`PoirFile`
    instances.

    ``MpoirFile`` instances must be closed with :py:meth:`MpoirFile.close`,
    which is automatically called when using the 'with' context manager.

    Parameters:
        file:
            Path to ``.mpoir`` or ``matl.omp2info`` file.
        squeeze:
            Passed to each :py:class:`PoirFile`.

    Raises:
        OirFileError: File is not a valid MPOIR archive or omp2info layout.

    """

    _zipfile: zipfile.ZipFile | None
    # entry-name prefix within the ZIP for sibling POIR files
    _omp2info_prefix: str
    _dir: str
    _path: str
    _name: str
    _names: tuple[str, ...]
    _cache: dict[str, PoirFile]
    _groups: tuple[OirGroup, ...]
    _stage_overlap: int | None
    _map_image: str | None
    _xml_metadata: str
    _squeeze: bool
    _closed: bool

    def __init__(
        self,
        file: str | os.PathLike[Any],
        /,
        *,
        squeeze: bool = True,
    ) -> None:
        self._squeeze = bool(squeeze)
        self._zipfile = None
        self._omp2info_prefix = ''
        self._dir = ''
        self._path = ''
        self._cache = {}
        self._closed = False

        path = os.fspath(file)

        if os.path.isfile(path):
            self._path = os.path.abspath(path)
            ext = os.path.splitext(path)[-1].lower()
            if ext == '.mpoir':
                try:
                    self._zipfile = zipfile.ZipFile(path, 'r')
                except zipfile.BadZipFile as exc:
                    msg = 'not an MPOIR file, invalid ZIP archive'
                    raise OirFileError(msg) from exc
                names = self._zipfile.namelist()
                omp2info_entry = next(
                    (
                        n
                        for n in names
                        if n == 'matl.omp2info' or n.endswith('/matl.omp2info')
                    ),
                    None,
                )
                if omp2info_entry is None:
                    self._zipfile.close()
                    msg = 'MPOIR archive contains no matl.omp2info'
                    raise OirFileError(msg)
                self._omp2info_prefix = omp2info_entry[: -len('matl.omp2info')]
                xml = self._zipfile.read(omp2info_entry).decode()
                self._name = os.path.basename(path)
            elif (
                os.path.basename(path) == 'matl.omp2info' or ext == '.omp2info'
            ):
                self._dir = os.path.dirname(os.path.abspath(path))
                with open(path, encoding='utf-8') as fh:
                    xml = fh.read()
                self._name = os.path.basename(self._dir)
            else:
                msg = f'expected .mpoir or matl.omp2info, got {path!r}'
                raise ValueError(msg)
        else:
            msg = f'{path!r} is not a file'
            raise ValueError(msg)

        self._xml_metadata = xml
        (
            self._groups,
            self._stage_overlap,
            self._map_image,
            self._names,
        ) = MpoirFile._parse_omp2info(xml)

    @override
    def __getitem__(self, name: str) -> PoirFile:
        if name not in self._cache:
            if name not in self._names:
                raise KeyError(name)
            if self._zipfile is not None:
                stream = io.BytesIO(
                    self._zipfile.read(self._omp2info_prefix + name)
                )
                stream.name = name
                self._cache[name] = PoirFile(stream, squeeze=self._squeeze)
            else:
                self._cache[name] = PoirFile(
                    os.path.join(self._dir, name), squeeze=self._squeeze
                )
        return self._cache[name]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    @override
    def __len__(self) -> int:
        return len(self._names)

    @override
    def __repr__(self) -> str:
        return (
            f'<MpoirFile {self._name!r}'
            f' ({len(self)} POIR files, {len(self._groups)} groups)>'
        )

    def __str__(self) -> str:
        lines = [repr(self)]
        for name in self._names:
            if name in self._cache:
                lines.append(f'  {self._cache[name]}')
            else:
                lines.append(f'  {name}')
        return '\n'.join(lines)

    @property
    def name(self) -> str:
        """Name of opened file or directory."""
        return self._name

    @property
    def filepath(self) -> str:
        """Absolute path to file, or empty string if no path is available."""
        return self._path

    @property
    def filename(self) -> str:
        """Basename of file path, or empty string if no path is available."""
        return os.path.basename(self._path)

    @property
    def dirname(self) -> str:
        """Directory containing file, or empty string if no path available."""
        return os.path.dirname(self._path)

    @property
    def closed(self) -> bool:
        """File is closed."""
        return self._closed

    @property
    def groups(self) -> tuple[OirGroup, ...]:
        """Acquisition groups from matl.omp2info."""
        return self._groups

    @property
    def stage_overlap(self) -> int | None:
        """Stage overlap in pixels from matl:stage/matl:overlap."""
        return self._stage_overlap

    @property
    def map_image(self) -> str | None:
        """Reference map OIR filename from matl:map/matl:image."""
        return self._map_image

    @property
    def xml_metadata(self) -> str:
        """Raw XML string content of matl.omp2info."""
        return self._xml_metadata

    def close(self) -> None:
        """Close MPOIR file and all open POIR files."""
        for poir in self._cache.values():
            poir.close()
        self._cache.clear()
        if self._zipfile is not None:
            with contextlib.suppress(Exception):
                self._zipfile.close()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @staticmethod
    def _parse_omp2info(
        xml: str,
    ) -> tuple[tuple[OirGroup, ...], int | None, str | None, tuple[str, ...]]:
        """Return metadata from omp2info XML.

        Return (groups, stage_overlap, map_image, poir_names).

        """
        # capture xmlns: prefix-URI declarations before ElementTree strips them
        ns: dict[str, str] = {}
        for _, (prefix, uri) in ElementTree.iterparse(
            io.StringIO(xml), events=['start-ns']
        ):
            ns[prefix] = uri

        def q(prefix: str, local: str) -> str:
            uri = ns.get(prefix, '')
            return f'{{{uri}}}{local}' if uri else local

        root = ElementTree.fromstring(xml)

        stage_overlap: int | None = None
        stage_el = root.find(q('matl', 'stage'))
        if stage_el is not None:
            ol = stage_el.find(q('matl', 'overlap'))
            if ol is not None and ol.text:
                with contextlib.suppress(ValueError):
                    stage_overlap = int(ol.text)

        map_image: str | None = None
        map_el = root.find(q('matl', 'map'))
        if map_el is not None:
            img_el = map_el.find(q('matl', 'image'))
            if img_el is not None:
                map_image = img_el.text

        poir_names: list[str] = []
        groups: list[OirGroup] = []
        seen: set[str] = set()

        for group_el in root.iterfind(q('matl', 'group')):
            objectid = group_el.get('objectId', '')

            stitch_el = group_el.find(q('matl', 'stitching'))
            stitching = stitch_el is not None and stitch_el.text == 'true'

            stitch_img_el = group_el.find(q('matl', 'stitchImage'))
            stitch_image: str | None = (
                stitch_img_el.text if stitch_img_el is not None else None
            )
            if stitch_image and stitch_image not in seen:
                poir_names.append(stitch_image)
                seen.add(stitch_image)

            num_x = num_y = 1
            area_info_el = group_el.find(q('matl', 'areaInfo'))
            if area_info_el is not None:
                nx = area_info_el.find(q('matl', 'numOfXAreas'))
                ny = area_info_el.find(q('matl', 'numOfYAreas'))
                with contextlib.suppress(ValueError, TypeError):
                    if nx is not None and nx.text:
                        num_x = int(nx.text)
                    if ny is not None and ny.text:
                        num_y = int(ny.text)

            x_nm = y_nm = width_nm = height_nm = None
            region_el = group_el.find(q('marker', 'regionInfo'))
            if region_el is not None:
                coords_el = region_el.find(q('marker', 'coordinates'))
                if coords_el is not None:
                    with contextlib.suppress(ValueError, TypeError):
                        x_nm = float(coords_el.get('x', ''))
                        y_nm = float(coords_el.get('y', ''))
                        width_nm = float(coords_el.get('width', ''))
                        height_nm = float(coords_el.get('height', ''))

            areas: list[OirArea] = []
            for area_el in group_el.iterfind(q('matl', 'area')):
                disabled = area_el.get('disabled', 'false').lower() == 'true'
                poir_el = area_el.find(q('matl', 'image'))
                poir_file: str | None = (
                    poir_el.text if poir_el is not None else None
                )
                xi = yi = 0
                xi_el = area_el.find(q('matl', 'xIndex'))
                yi_el = area_el.find(q('matl', 'yIndex'))
                with contextlib.suppress(ValueError, TypeError):
                    if xi_el is not None and xi_el.text:
                        xi = int(xi_el.text)
                    if yi_el is not None and yi_el.text:
                        yi = int(yi_el.text)
                areas.append(
                    OirArea(
                        poir_file=poir_file,
                        x_index=xi,
                        y_index=yi,
                        disabled=disabled,
                    )
                )
                if poir_file and poir_file not in seen:
                    poir_names.append(poir_file)
                    seen.add(poir_file)

            groups.append(
                OirGroup(
                    objectid=objectid,
                    stitching=stitching,
                    stitch_image=stitch_image,
                    num_x_areas=num_x,
                    num_y_areas=num_y,
                    x_nm=x_nm,
                    y_nm=y_nm,
                    width_nm=width_nm,
                    height_nm=height_nm,
                    areas=tuple(areas),
                )
            )

        return tuple(groups), stage_overlap, map_image, tuple(poir_names)


class OirReference:
    """Reference image from OIR file.

    Reference images are full-field overview images stored alongside
    certain acquisition modes like line scans.
    They are 2D ``(Y, X)`` or 3D ``(C, Y, X)`` arrays.

    ``OirReference`` objects are returned by :py:attr:`OirFile.reference`
    and should not be created directly. They hold a reference to the parent
    :py:class:`OirFile` and become invalid after it is closed.

    """

    _oir: OirFile
    _height: int
    _width: int
    _dtype: numpy.dtype[Any]
    _pixel_map: dict[str, list[tuple[int, int]]]
    _line_roi: tuple[float, float, float, float] | None

    def __init__(  # noqa: PLR0917
        self,
        oir: OirFile,
        height: int,
        width: int,
        pixel_map: dict[str, list[tuple[int, int]]],
        line_roi: tuple[float, float, float, float] | None,
        dtype: DTypeLike | None = None,
        /,
    ) -> None:
        self._oir = oir
        self._height = height
        self._width = width
        self._pixel_map = pixel_map
        self._line_roi = line_roi
        self._dtype = numpy.dtype(
            dtype if dtype is not None else oir._frame.dtype
        )

    @property
    def dtype(self) -> numpy.dtype[Any]:
        """NumPy data type of reference image."""
        return self._dtype

    @cached_property
    def sizes(self) -> dict[str, int]:
        """Ordered mapping of dimension name to length."""
        sizes: dict[str, int] = {}
        if len(self._pixel_map) > 1:
            sizes['C'] = len(self._pixel_map)
        sizes['Y'] = self._height
        sizes['X'] = self._width
        return sizes

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of reference image."""
        return tuple(self.sizes.values())

    @property
    def dims(self) -> tuple[str, ...]:
        """Dimension names of reference image."""
        return tuple(self.sizes.keys())

    @property
    def ndim(self) -> int:
        """Number of reference image dimensions."""
        return len(self.sizes)

    @property
    def size(self) -> int:
        """Number of elements in reference image."""
        s = 1
        for v in self.sizes.values():
            s *= v
        return s

    @property
    def nbytes(self) -> int:
        """Number of bytes consumed by reference image."""
        return self.size * self.dtype.itemsize

    @property
    def line_roi(self) -> tuple[float, float, float, float] | None:
        """Line ROI coordinates ``(x1, y1, x2, y2)``, or None."""
        return self._line_roi

    @cached_property
    def attrs(self) -> dict[str, Any]:
        """Selected metadata as dict."""
        attrs: dict[str, Any] = {}
        for key in ('coord_offsets', 'coord_scales', 'coord_units'):
            if key not in attrs:
                value = getattr(self, key)
                if value:
                    attrs[key] = dict(value)
        if self._line_roi is not None:
            attrs['line_roi'] = self._line_roi
        return attrs

    @cached_property
    def coords(self) -> dict[str, NDArray[Any]]:
        """Mapping of dimension names to physical coordinate arrays."""
        coords: dict[str, NDArray[Any]] = {}
        if 'C' in self.sizes:
            guids = self._get_ordered_guids()
            names = []
            for guid in guids:
                ch = next(
                    (c for c in self._oir._channels if c.id == guid), None
                )
                names.append(ch.name if ch else guid)
            coords['C'] = numpy.array(names)
        if self._oir._pixel_length_y > 0 and self._height > 0:
            coords['Y'] = numpy.linspace(
                0.0,
                (self._height - 1) * self._oir._pixel_length_y,
                self._height,
            )
        if self._oir._pixel_length_x > 0 and self._width > 0:
            coords['X'] = numpy.linspace(
                0.0, (self._width - 1) * self._oir._pixel_length_x, self._width
            )
        return coords

    @cached_property
    def coord_units(self) -> dict[str, str]:
        """Coordinate unit strings per axis.

        Map dimension character codes to their full name unit string.
        Only axes with numeric coordinates are included.

        """
        units: dict[str, str] = {}
        if self._oir._pixel_length_y > 0:
            units['Y'] = 'micrometer'
        if self._oir._pixel_length_x > 0:
            units['X'] = 'micrometer'
        return units

    @cached_property
    def coord_offsets(self) -> dict[str, float]:
        """Coordinate offsets (first pixel position) per axis.

        Map dimension character codes to the coordinate value of the
        first pixel. Only axes with numeric coordinates are included.

        """
        offsets: dict[str, float] = {}
        if self._oir._pixel_length_y > 0:
            offsets['Y'] = 0.0
        if self._oir._pixel_length_x > 0:
            offsets['X'] = 0.0
        return offsets

    @cached_property
    def coord_scales(self) -> dict[str, float]:
        """Coordinate step sizes per axis.

        Map dimension character codes to the spacing between consecutive
        coordinate values. Only axes with numeric, regularly spaced
        coordinates are included.

        """
        scales: dict[str, float] = {}
        if self._oir._pixel_length_y > 0 and self._height > 1:
            scales['Y'] = self._oir._pixel_length_y
        if self._oir._pixel_length_x > 0 and self._width > 1:
            scales['X'] = self._oir._pixel_length_x
        return scales

    def _get_ordered_guids(self) -> tuple[str, ...]:
        """Return channel GUIDs in order."""
        guids = set(self._pixel_map)
        ordered: list[str] = []
        for ch in self._oir._channels:
            if ch.id in guids:
                ordered.append(ch.id)
                guids.discard(ch.id)
        ordered.extend(sorted(guids))
        return tuple(ordered)

    def asarray(self, *, out: OutputType = None) -> NDArray[Any]:
        """Return reference image data as NumPy array.

        Parameters:
            out:
                Output destination for image data.
                Passed to :py:func:`create_output`.

        Returns:
            NumPy array containing reference image data.

        """
        out = create_output(
            out, shape=self.shape, dtype=self.dtype, fillvalue=0
        )
        guids = self._get_ordered_guids()
        has_c = 'C' in self.sizes
        for ci, guid in enumerate(guids):
            blocks = self._pixel_map[guid]
            chunks = []
            for offset, length in blocks:
                chunks.append(self._oir._read_at(offset, length))
            plane_bytes = b''.join(chunks)
            # truncated data may end mid-sample
            plane: NDArray[Any] = numpy.frombuffer(
                plane_bytes,
                dtype=self.dtype,
                count=len(plane_bytes) // self.dtype.itemsize,
            )
            expected = self._height * self._width
            if len(plane) > 0:
                # detect and pad incomplete planes
                if len(plane) < expected:
                    logger().warning(
                        'incomplete reference plane at chan=%s: '
                        '%d < %d bytes; padding with zeros',
                        guid,
                        len(plane) * self.dtype.itemsize,
                        expected * self.dtype.itemsize,
                    )
                    padded = numpy.zeros(expected, dtype=self.dtype)
                    padded[: len(plane)] = plane
                    plane = padded

                plane = plane[:expected].reshape(self._height, self._width)
                if has_c:
                    out[ci] = plane
                else:
                    out[:] = plane
        return out

    def asxarray(self, *, out: OutputType = None) -> DataArray:
        """Return reference image data as xarray DataArray.

        Parameters:
            out:
                Output destination for image data.
                Passed to :py:meth:`asarray`.

        Returns:
            :py:class:`xarray.DataArray`
                Reference image data with coordinates and dimensions.

        """
        from xarray import DataArray

        return DataArray(
            self.asarray(out=out),
            coords=self.coords,
            dims=self.dims,
            name='reference',
            attrs=self.attrs,
        )

    def __str__(self) -> str:
        info = [repr(self)]
        if self._line_roi is not None:
            x1, y1, x2, y2 = self._line_roi
            info.append(f'line_roi: ({x1}, {y1}, {x2}, {y2})')
        return indent(*info)

    def __repr__(self) -> str:
        dims = ', '.join(f'{k}: {v}' for k, v in self.sizes.items())
        return f'<OirReference ({dims}) {self.dtype}>'


@dataclasses.dataclass(frozen=True, slots=True)
class OirFrameProperties:
    """Frame properties extracted from FrameProperties XML block."""

    width: int
    """Image width in pixels."""

    height: int
    """Image height in pixels."""

    depth: int
    """Bytes per sample."""

    bitspersample: int
    """Number of bits per sample."""

    colortype: str
    """Color type, for example 'RGB'."""

    dtype: numpy.dtype[Any]
    """NumPy data type of image samples."""


@dataclasses.dataclass(frozen=True, slots=True)
class OirScanner:
    """Scanner properties extracted from scannerSettings XML block."""

    type: str
    """Scanner type, for example 'Galvano' or 'Resonant'."""

    width: int
    """Scan width in pixels."""

    height: int
    """Scan height in pixels."""

    speed: float
    """Scan speed."""

    roundtrip: bool
    """Scanner roundtrip."""

    pixel_speed: float
    """Pixels per millisecond."""

    line_speed: float
    """Lines per millisecond."""

    frame_speed: float
    """Frames per millisecond."""

    series_interval: float
    """Series interval in millisecond."""

    focus: int
    """Scanner focus."""


@dataclasses.dataclass(frozen=True, slots=True)
class OirChannel:
    """Channel information extracted from OIR metadata."""

    id: str
    """Channel GUID."""

    name: str
    """Display name."""

    order: int
    """Channel order index."""

    start_wavelength: float | None = None
    """Emission start wavelength in nm or None."""

    end_wavelength: float | None = None
    """Emission end wavelength in nm or None."""


@dataclasses.dataclass(frozen=True, slots=True)
class OirArea:
    """Tile or field area from matl.omp2info."""

    poir_file: str | None
    """POIR filename for this area or None for stitch-only areas."""

    x_index: int
    """Grid column index."""

    y_index: int
    """Grid row index."""

    disabled: bool
    """Area is disabled in acquisition."""


@dataclasses.dataclass(frozen=True, slots=True)
class OirGroup:
    """Acquisition group from matl.omp2info."""

    objectid: str
    """Unique object ID of group."""

    stitching: bool
    """Group was acquired as stitched mosaic."""

    stitch_image: str | None
    """Pre-stitched merged POIR filename or None if not stitched."""

    num_x_areas: int
    """Number of areas along X axis."""

    num_y_areas: int
    """Number of areas along Y axis."""

    x_nm: float | None
    """Region left edge in nanometers."""

    y_nm: float | None
    """Region top edge in nanometers."""

    width_nm: float | None
    """Region width in nanometers."""

    height_nm: float | None
    """Region height in nanometers."""

    areas: tuple[OirArea, ...]
    """Individual tile or field areas."""


class BLOCK(enum.IntEnum):
    """Block types in OIR file."""

    METADATA = 0
    """Block containing metadata XML (file info, image settings, etc.)."""

    FRAMEPROPERTIES = 1
    """Block containing frame dimensions and properties XML."""

    BMP = 2
    """Block containing bitmap thumbnail image."""

    UID = 3
    """Block containing unique identifier for paired pixel data block."""

    PIXEL = 4
    """Block containing raw pixel data."""

    NULL = 5
    """Null or empty block."""


class METADATA(enum.IntEnum):
    """Metadata block types in OIR file."""

    FILEINFO = 1
    """File information (creation date, system name, version)."""

    LSMIMAGE = 2
    """Laser scanning microscope image settings (channels, axes, sizes)."""

    ANNOTATION = 3
    """Annotation data."""

    OVERLAY = 4
    """Overlay data."""

    LUT = 5
    """Lookup table data (one entry per channel)."""

    IMAGEDEFINITION = 6
    """Image definition data."""

    EVENTLIST = 7
    """Event list data."""

    CAMERAIMAGE = 8
    """Camera image properties and channel data (one entry per channel)."""

    FRAMEPROPERTIES = 9
    """Frame properties (one entry per acquired plane)."""


# suffix: optional _a_b pair, then _uuid_chunk
UID_SUFFIX_RE = re.compile(r'(?:_(\d+)_(\d+))?_([0-9a-f-]+)_(\d+)$')

# axes: any t/l/z prefix letters with their 1-based index
UID_AXIS_RE = re.compile(r'([tlz])(\d+)')

FILE_EXTENSIONS = {
    '.oir': 'OIR files',
    '.poir': 'POIR files',
    '.mpoir': 'MPOIR files',
    '.omp2info': 'OMP2INFO files',
}
"""Supported file extensions of OIR, POIR, MPOIR, and OMP2INFO files."""


def create_output(
    out: OutputType,
    /,
    shape: Sequence[int],
    dtype: DTypeLike | None,
    *,
    mode: Literal['r+', 'w+', 'r', 'c'] = 'w+',
    suffix: str | None = None,
    fillvalue: float | None = None,
) -> NDArray[Any] | numpy.memmap[Any, Any]:
    """Return NumPy array where data of shape and dtype can be copied.

    Parameters:
        out:
            Kind of array of ``shape`` and ``dtype`` to return:

                ``None``:
                    Return new array.
                ``numpy.ndarray``:
                    Return view of existing array.
                ``'memmap'`` or ``'memmap:tempdir'``:
                    Return memory-map to array stored in temporary binary file.
                ``str`` or open file:
                    Return memory-map to array stored in specified binary file.
        shape:
            Shape of array to return.
        dtype:
            Data type of array to return.
            If ``out`` is an existing array, ``dtype`` must be castable to its
            data type.
        mode:
            File mode to create memory-mapped array.
            The default is 'w+' to create new, or overwrite existing file for
            reading and writing.
        suffix:
            Suffix of ``NamedTemporaryFile`` if ``out`` is ``'memmap'``.
            The default is '.memmap'.
        fillvalue:
            Value to initialize output array.
            By default, return uninitialized array.

    Returns:
        NumPy array or memory-mapped array of ``shape`` and ``dtype``.

    Raises:
        ValueError:
            Existing array cannot be reshaped to ``shape``
            or cast to ``dtype``.

    """
    shape = tuple(shape)
    dtype = numpy.dtype(dtype)
    if out is None:
        if fillvalue is None:
            return numpy.empty(shape, dtype)
        if fillvalue:
            return numpy.full(shape, fillvalue, dtype)
        return numpy.zeros(shape, dtype)
    if isinstance(out, numpy.ndarray):
        if product(shape) != product(out.shape):
            msg = f'cannot reshape {shape} to {out.shape}'
            raise ValueError(msg)
        if not numpy.can_cast(dtype, out.dtype):
            msg = f'cannot cast {dtype} to {out.dtype}'
            raise ValueError(msg)
        if out.shape != shape:
            out = out.reshape(shape, copy=False)
        if fillvalue is not None:
            out.fill(fillvalue)
        return out
    if isinstance(out, str) and out[:6] == 'memmap':
        import tempfile

        tempdir = out[7:] if len(out) > 7 else None
        if suffix is None:
            suffix = '.memmap'
        with tempfile.NamedTemporaryFile(dir=tempdir, suffix=suffix) as fh:
            out = numpy.memmap(fh, shape=shape, dtype=dtype, mode=mode)
            if fillvalue is not None:
                out.fill(fillvalue)
            return out
    out = numpy.memmap(out, shape=shape, dtype=dtype, mode=mode)
    if fillvalue is not None:
        out.fill(fillvalue)
    return out


def logger() -> logging.Logger:
    """Return module logger."""
    return logging.getLogger('oirfile')


def product(iterable: Iterable[int], /) -> int:
    """Return product of integers.

    Like math.prod, but does not overflow with numpy arrays.

    """
    prod = 1
    for i in iterable:
        prod *= int(i)
    return prod


def indent(*args: Any) -> str:
    """Return joined string representations of objects with indented lines."""
    text = '\n'.join(str(arg) for arg in args)
    # [2:] removes leading indent from first line
    return '\n'.join(
        ('  ' + line if line else line) for line in text.splitlines() if line
    )[2:]


def askopenfilename(**kwargs: Any) -> str:
    """Return file name(s) from Tkinter's file open dialog."""
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    root.update()
    filenames = filedialog.askopenfilename(**kwargs)
    root.destroy()
    return filenames


def main(argv: list[str] | None = None) -> int:
    """Command line usage main function.

    Preview image and metadata in specified files or all files in directory.

    ``python -m oirfile file_or_directory``

    """
    from glob import glob

    imshow: Any
    try:
        from matplotlib import pyplot
        from tifffile import imshow
    except ImportError:
        imshow = None

    xarray: Any
    try:
        import xarray
    except ImportError:
        xarray = None

    if argv is None:
        argv = sys.argv

    if len(argv) == 1:
        path = askopenfilename(
            title='Select an OIR file',
            filetypes=[
                (f'{desc}', f'*{ext}') for ext, desc in FILE_EXTENSIONS.items()
            ]
            + [('All files', '*')],
        )
        files = [path] if path else []
    elif '*' in argv[1]:
        files = glob(argv[1])
    elif os.path.isdir(argv[1]):
        files = [
            f
            for ext in FILE_EXTENSIONS
            for f in glob(f'{argv[1]}/**/*{ext}', recursive=True)
        ]
    else:
        files = argv[1:]

    def _show_oir(oir: OirFile, /, *, plot: bool = True) -> bool:
        """Print and optionally plot one OirFile. Return True if plotted."""
        print(oir)
        print()
        try:
            if xarray is not None:
                start = time.perf_counter()
                xa = oir.asxarray()
                duration = time.perf_counter() - start
                data = xa.data
                print(xa)
                print(f'Duration: {duration:.6f} s')
            else:
                start = time.perf_counter()
                data = oir.asarray()
                duration = time.perf_counter() - start
                print(data)
                print(f'Duration: {duration:.6f} s')
            print()
        except Exception as exc:
            print(oir.name, exc)
            return False

        ref = oir.reference
        if ref is not None:
            with contextlib.suppress(Exception):
                if xarray is not None:
                    start = time.perf_counter()
                    ref_xa = ref.asxarray()
                    duration = time.perf_counter() - start
                    print(ref_xa)
                    print(f'Duration: {duration:.6f} s')
                else:
                    start = time.perf_counter()
                    ref_array = ref.asarray()
                    duration = time.perf_counter() - start
                    print(ref_array)
                    print(f'Duration: {duration:.6f} s')
                print()

        if not plot or imshow is None or data.ndim < 2:
            return False
        try:
            pm = 'RGB' if oir.dims[-1:] == ('S',) else 'MINISBLACK'
            imshow(
                data,
                title=repr(oir),
                show=False,
                photometric=pm,
                interpolation='None',
            )
        except Exception as exc:
            print(oir.name, exc)
            return False

        if ref is not None:
            try:
                ref_data = ref.asarray()
                if ref_data.ndim >= 2:
                    # show reference as separate figure
                    _fig, ax = pyplot.subplots()
                    ax.set_title(repr(ref))
                    ax.imshow(
                        ref_data if ref_data.ndim == 2 else ref_data[0],
                        # cmap='gray',
                        interpolation='none',
                    )
                    if ref.line_roi is not None:
                        x1, y1, x2, y2 = ref.line_roi
                        ax.plot(
                            [x1, x2],
                            [y1, y2],
                            color='red',
                            linewidth=1.5,
                            label='line ROI',
                        )
                        ax.legend()
            except Exception as exc:
                print('reference', exc)

        try:
            bmp = oir.thumbnail
            if bmp is not None:
                # show thumbnail as separate figure
                _fig, ax = pyplot.subplots()
                ax.set_title('Thumbnail')
                ax.imshow(
                    pyplot.imread(io.BytesIO(bmp), format='bmp'),
                    interpolation='none',
                )
        except Exception as exc:
            print('reference', exc)

        return True

    for fname in files:
        try:
            ext = os.path.splitext(fname)[-1].lower()
            if ext == '.poir':
                poir_plotted = False
                with PoirFile(fname) as poir:
                    print(poir)
                    print()
                    plot_count = 0
                    for oir in poir.values():
                        plotted = _show_oir(oir, plot=plot_count < 10)
                        if plotted:
                            plot_count += 1
                            poir_plotted = True
                if poir_plotted:
                    pyplot.show()
            elif ext in {'.mpoir', '.omp2info'}:
                mpoir_plotted = False
                with MpoirFile(fname) as mpoir:
                    print(mpoir)
                    print()
                    plot_count = 0
                    for poir in mpoir.values():
                        print(poir)
                        print()
                        for oir in poir.values():
                            plotted = _show_oir(oir, plot=plot_count < 10)
                            if plotted:
                                plot_count += 1
                                mpoir_plotted = True
                if mpoir_plotted:
                    pyplot.show()
            else:
                with OirFile(fname) as oir:
                    plotted = _show_oir(oir)
                    if plotted:
                        pyplot.show()
        except Exception:
            import traceback

            print('Failed to read', fname)
            traceback.print_exc()
            print()
            continue

    return 0


if __name__ == '__main__':
    sys.exit(main())
