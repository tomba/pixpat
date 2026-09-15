"""ctypes plumbing for a pixpat native library.

The C structs of pixpat.h, the five entry points, and loading several
libraries into one process so they can be compared or timed side by
side.

pixpat has two ABIs, distinguished by the SONAME. libpixpat.so.1
carries the colour spec (rec, range) in the two opts structs, one spec
per call. libpixpat.so.2 carries the spec on pixpat_buffer, renumbers
both enums with a DEFAULT at zero, and adds the primaries and transfer
function fields, which accept only DEFAULT. A Lib builds the structs
of its own ABI. Callers describe a call at the semantic level: the
spec is a (rec, range) pair of indices into REC_NAMES / RANGE_NAMES,
or None for the default, and applies to the YUV-kind buffers of the
call. ABI 1 stores it in the opts and ABI 2 on those buffers, so one
check has the same meaning for both.
"""

from __future__ import annotations

import ctypes
import pathlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from .elf import soname

MAX_PLANES = 4

# (rec, range) as indices into REC_NAMES / RANGE_NAMES, None for the
# buffer's default. ABI 1 encodes the indices as they are; ABI 2 has
# DEFAULT at zero and the named values from one.
Spec = tuple[int, int] | None

# A per-buffer spec argument left at INHERIT means the call's spec if
# the buffer is YUV-kind, otherwise the default.
INHERIT = object()

REC_NAMES = ('BT601', 'BT709', 'BT2020')
RANGE_NAMES = ('LIMITED', 'FULL')


class _BufferV1(ctypes.Structure):
    _fields_ = [
        ('format', ctypes.c_char_p),
        ('width', ctypes.c_uint32),
        ('height', ctypes.c_uint32),
        ('num_planes', ctypes.c_uint32),
        ('planes', ctypes.c_void_p * MAX_PLANES),
        ('strides', ctypes.c_uint32 * MAX_PLANES),
    ]


class _BufferV2(ctypes.Structure):
    _fields_ = [
        *_BufferV1._fields_,
        ('primaries', ctypes.c_int),
        ('xfer', ctypes.c_int),
        ('rec', ctypes.c_int),
        ('range', ctypes.c_int),
    ]


class _ConvertOptsV1(ctypes.Structure):
    _fields_ = [
        ('rec', ctypes.c_int),
        ('range', ctypes.c_int),
        ('num_threads', ctypes.c_int),
    ]


class _ConvertOptsV2(ctypes.Structure):
    _fields_ = [
        ('num_threads', ctypes.c_int),
    ]


class _PatternOptsV1(ctypes.Structure):
    _fields_ = [
        ('rec', ctypes.c_int),
        ('range', ctypes.c_int),
        ('num_threads', ctypes.c_int),
        ('params', ctypes.c_char_p),
    ]


class _PatternOptsV2(ctypes.Structure):
    _fields_ = [
        ('num_threads', ctypes.c_int),
        ('params', ctypes.c_char_p),
    ]


@dataclass(frozen=True)
class Abi:
    version: int
    Buffer: type[ctypes.Structure]
    ConvertOpts: type[ctypes.Structure]
    PatternOpts: type[ctypes.Structure]


ABIS = {
    1: Abi(1, _BufferV1, _ConvertOptsV1, _PatternOptsV1),
    2: Abi(2, _BufferV2, _ConvertOptsV2, _PatternOptsV2),
}


@dataclass
class Frame:
    """Plane storage plus what a pixpat_buffer says about it. The
    struct itself is built per library by Lib.buffer(), as its layout
    depends on the ABI. 'kind' is 'rgb' or 'yuv' and decides whether
    the call's spec belongs on this buffer."""

    fmt: str
    kind: str
    width: int
    height: int
    strides: list[int]
    planes: list[bytearray]
    _arrays: list[ctypes.Array] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # from_buffer pins each bytearray: it cannot be resized while
        # the array exists, so the addresses stay valid.
        self._arrays = [(ctypes.c_ubyte * len(p)).from_buffer(p) for p in self.planes]

    @property
    def addrs(self) -> list[int]:
        return [ctypes.addressof(a) for a in self._arrays]

    def bytes(self) -> list[bytes]:
        return [bytes(p) for p in self.planes]


def _abi_of(path: pathlib.Path) -> Abi:
    name = soname(path)
    m = re.fullmatch(r'libpixpat\.so\.(\d+)', name or '')
    if not m or int(m[1]) not in ABIS:
        raise RuntimeError(f'{path}: SONAME {name!r} is not a known pixpat ABI')
    return ABIS[int(m[1])]


class Lib:
    """One loaded pixpat library and its typed entry points."""

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.abi = _abi_of(self.path)
        c = ctypes.CDLL(str(self.path))
        c.pixpat_convert.argtypes = [
            ctypes.POINTER(self.abi.Buffer),
            ctypes.POINTER(self.abi.Buffer),
            ctypes.POINTER(self.abi.ConvertOpts),
        ]
        c.pixpat_convert.restype = ctypes.c_int
        c.pixpat_draw_pattern.argtypes = [
            ctypes.POINTER(self.abi.Buffer),
            ctypes.c_char_p,
            ctypes.POINTER(self.abi.PatternOpts),
        ]
        c.pixpat_draw_pattern.restype = ctypes.c_int
        c.pixpat_format_supported.argtypes = [ctypes.c_char_p]
        c.pixpat_format_supported.restype = ctypes.c_int
        c.pixpat_format_count.argtypes = []
        c.pixpat_format_count.restype = ctypes.c_size_t
        c.pixpat_format_name.argtypes = [ctypes.c_size_t]
        c.pixpat_format_name.restype = ctypes.c_char_p
        self._c = c
        self.convert = c.pixpat_convert
        self.draw_pattern = c.pixpat_draw_pattern
        self.format_supported = c.pixpat_format_supported
        self.format_count = c.pixpat_format_count
        self.format_name = c.pixpat_format_name
        # Where the code lives. Two paths that dlopen resolved to one
        # object (a hard link, a symlink) share this.
        self.code_addr = ctypes.cast(c.pixpat_convert, ctypes.c_void_p).value or 0

    def formats(self) -> list[str]:
        n = self.format_count()
        return [self.format_name(i).decode('ascii') for i in range(n)]

    def supports(self, name: str) -> bool:
        return self.format_supported(name.encode('ascii')) == 1

    # --- struct builders

    def buffer(self, frame: Frame, spec: Spec = None) -> ctypes.Structure:
        """The pixpat_buffer for 'frame'. Under ABI 2 'spec' is stored
        in the struct. Under ABI 1 it is ignored here and belongs to
        the opts."""
        buf = self.abi.Buffer()
        buf.format = frame.fmt.encode('ascii')
        buf.width = frame.width
        buf.height = frame.height
        buf.num_planes = len(frame.planes)
        for i, (addr, stride) in enumerate(zip(frame.addrs, frame.strides)):
            buf.planes[i] = addr
            buf.strides[i] = stride
        if self.abi.version >= 2 and spec is not None:
            buf.rec, buf.range = spec[0] + 1, spec[1] + 1
        return buf

    def convert_opts(self, threads: int, spec: Spec = None) -> ctypes.Structure:
        if self.abi.version == 1:
            rec, rng = spec or (0, 0)
            return self.abi.ConvertOpts(rec=rec, range=rng, num_threads=threads)
        return self.abi.ConvertOpts(num_threads=threads)

    def pattern_opts(
        self, threads: int, params: bytes | None, spec: Spec = None
    ) -> ctypes.Structure:
        if self.abi.version == 1:
            rec, rng = spec or (0, 0)
            return self.abi.PatternOpts(rec=rec, range=rng, num_threads=threads, params=params)
        return self.abi.PatternOpts(num_threads=threads, params=params)

    # --- calls

    def convert_call(
        self,
        dst: Frame,
        src: Frame,
        *,
        threads: int = 1,
        spec: Spec = None,
        src_spec: Spec | object = INHERIT,
        dst_spec: Spec | object = INHERIT,
        null_opts: bool = False,
    ) -> Callable[[], int]:
        """A bound pixpat_convert() call. 'spec' is the spec of the
        call's YUV-kind buffers. 'src_spec' and 'dst_spec' set one
        buffer's spec directly, which only ABI 2 can express."""
        if self.abi.version == 1 and (src_spec is not INHERIT or dst_spec is not INHERIT):
            raise ValueError('per-buffer specs need ABI 2')
        s_spec = _buffer_spec(src, spec, src_spec)
        d_spec = _buffer_spec(dst, spec, dst_spec)
        d = self.buffer(dst, d_spec)
        s = self.buffer(src, s_spec)
        opts = None if null_opts else self.convert_opts(threads, spec)
        dp, sp = ctypes.byref(d), ctypes.byref(s)
        op = ctypes.byref(opts) if opts is not None else None
        fn = self.convert
        return lambda: fn(dp, sp, op)

    def pattern_call(
        self,
        dst: Frame,
        pattern: bytes | None,
        *,
        threads: int = 1,
        spec: Spec = None,
        params: bytes | None = None,
    ) -> Callable[[], int]:
        """A bound pixpat_draw_pattern() call. 'spec' is as in convert_call()."""
        d = self.buffer(dst, _buffer_spec(dst, spec, INHERIT))
        opts = self.pattern_opts(threads, params, spec)
        dp, op = ctypes.byref(d), ctypes.byref(opts)
        fn = self.draw_pattern
        return lambda: fn(dp, pattern, op)


def _buffer_spec(frame: Frame, spec: Spec, override: Spec | object) -> Spec:
    if override is not INHERIT:
        return override  # type: ignore[return-value]
    return spec if frame.kind == 'yuv' else None


def load(paths) -> list[Lib]:
    """Load several libraries, refusing two that are the same object."""
    libs = [Lib(p) for p in paths]
    by_addr: dict[int, Lib] = {}
    for lib in libs:
        other = by_addr.get(lib.code_addr)
        if other is not None:
            raise RuntimeError(
                f'{lib.path} and {other.path} loaded as one object; '
                'two names for the same file cannot be compared'
            )
        by_addr[lib.code_addr] = lib
    return libs
