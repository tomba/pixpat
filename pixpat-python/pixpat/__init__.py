"""Python bindings for libpixpat.

Loads the bundled shared library via ctypes — no CPython extension. Works on
any CPython >= 3.9 for the wheel's target architecture.

The library draws test patterns and converts pixel data directly into
caller-owned pixel buffers, in a wide range of pixel formats
(planar/semi-planar/packed YUV, RGB, raw, …). The caller is responsible for
allocating each plane with the correct size and stride for the chosen format.

Pixel data is described by :class:`Buffer`, a passive struct mirroring the
C ``pixpat_buffer``: format name, width, height, one writable buffer per
plane, one row stride per plane, and the color spec (:class:`Rec` and
:class:`Range`) of the data the planes hold. Use :func:`draw_pattern` to
fill a buffer with a test pattern, and :func:`convert` to convert pixel
data between formats.

The color spec belongs to the buffer, not to the call. A YUV buffer
states how its samples are encoded, and pixpat decodes a source and
encodes a destination accordingly. The defaults mean the format's
natural spec: BT.601 and limited range for a YUV format, full range for
an RGB or raw format. The grayscale (Y-only) formats count as YUV here;
``"R8"`` and the Bayer formats count as RGB.

Format names follow the convention used by `kms++` and `pixutils`
(e.g. ``"XRGB8888"``, ``"NV12"``, ``"YUYV"``) — not the DRM/V4L2
four-character codes (``"XR24"``, etc.).

Example:
    >>> import pixpat
    >>> width, height = 1920, 1080
    >>> stride = width * 4  # XRGB8888: 4 bytes per pixel
    >>> data = bytearray(stride * height)
    >>> buf = pixpat.Buffer(planes=[data], fmt="XRGB8888",
    ...                     width=width, height=height, strides=[stride])
    >>> pixpat.draw_pattern(buf, "smpte")

Use :func:`supported_formats` to enumerate the format names accepted by
``Buffer.fmt`` and :func:`is_supported` to test a single format. Use
:func:`supported_patterns` to enumerate the pattern names accepted by
:func:`draw_pattern` and :func:`is_pattern_supported` to test a single
pattern.

Using numpy buffers
-------------------

pixpat does not import numpy and does not depend on it, but any
C-contiguous ``numpy.ndarray`` works as a plane via Python's buffer
protocol. The caller is responsible for matching the array's dtype and
shape to the pixel format and for passing the correct row stride:

    >>> import numpy as np
    >>> arr = np.zeros((height, width, 4), dtype=np.uint8)
    >>> stride = arr.strides[0]               # bytes per row
    >>> buf = pixpat.Buffer(planes=[arr], fmt="XRGB8888",
    ...                     width=width, height=height, strides=[stride])
    >>> pixpat.draw_pattern(buf, "smpte")

For multi-plane formats like ``"NV12"`` pass one ndarray per plane (e.g.
``(h, w)`` uint8 for Y and ``(h//2, w)`` uint8 for the interleaved UV
plane).

If you already hold all planes in a single contiguous buffer — the layout
OpenCV uses for NV12, an ``(h * 3 // 2, w)`` uint8 array with Y on top
and the interleaved UV plane below — slice it into per-plane views and
pass those::

    >>> nv12 = np.zeros((h * 3 // 2, w), dtype=np.uint8)
    >>> y, uv = nv12[:h], nv12[h:].reshape(h // 2, w)
    >>> pixpat.Buffer([y, uv], "NV12", w, h,
    ...               [y.strides[0], uv.strides[0]])

The source side of :func:`convert` accepts read-only buffers (``bytes``,
``arr.view()`` with ``writeable=False``, mmap'd files, …). The
destination side must always be writable.
"""

import ctypes
import importlib.metadata
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum

from ._native import (
    _Buffer,
    _ConvertOpts,
    _fill_buffer,
    _lib,
    _lib_override,
    _PatternOpts,
    _PinnedBuffers,
)


class Rec(IntEnum):
    """YCbCr color encoding standard of a buffer's samples.

    Names the matrix between RGB and YUV. The value is read from
    YUV-format buffers only. An RGB or raw buffer has no matrix, and the
    value is ignored for it.

    Attributes:
        DEFAULT: The format's natural matrix, BT.601 for a YUV format.
        BT601: ITU-R BT.601 (standard definition).
        BT709: ITU-R BT.709 (HD).
        BT2020: ITU-R BT.2020 (UHD / HDR, non-constant luminance).
    """

    DEFAULT = 0
    BT601 = 1
    BT709 = 2
    BT2020 = 3


class Range(IntEnum):
    """Quantization range of a buffer's components.

    Attributes:
        DEFAULT: The format's natural range: limited for a YUV format,
            full for an RGB or raw one.
        LIMITED: "TV" / studio range — Y in [16, 235], C in [16, 240]
            (scaled to bit depth). What most video pipelines expect.
            pixpat models RGB and raw buffers in full range only, so
            this value is rejected for them.
        FULL: "PC" / full range — every component uses the full code range
            (e.g. [0, 255] for 8-bit).
    """

    DEFAULT = 0
    LIMITED = 1
    FULL = 2


class PixpatError(RuntimeError):
    """Raised when the underlying ``pixpat_*`` call fails.

    Most commonly indicates an unknown format name or buffer dimensions /
    plane layout that the format does not allow (e.g. odd width for a
    horizontally-subsampled YUV format).
    """


@dataclass
class Buffer:
    """Plane data + format + dimensions, mirroring the C ``pixpat_buffer``.

    A passive struct: no allocation, no format knowledge, no
    numpy/cv2 awareness. The caller decides plane shapes and strides
    based on its own format knowledge (e.g. via ``pixutils``).

    Attributes:
        planes: One buffer-protocol object per plane (e.g. ``bytearray``,
            ``array.array``, ``numpy.ndarray``, ``mmap.mmap``,
            ``memoryview``). Up to 4 planes are supported. Each plane
            must hold at least ``strides[i] * plane_height`` bytes,
            where ``plane_height`` is ``height`` for the main plane and
            ``height // vertical_subsampling`` for chroma planes (e.g.
            ``height // 2`` for the UV plane of ``NV12``). For
            destination buffers each plane must be writable; for the
            source side of :func:`convert` read-only objects (such as
            ``bytes``) are accepted.
        fmt: Pixel-format name; see :func:`supported_formats`.
        width: Image width in pixels. Some formats constrain this — for
            chroma-subsampled YUV formats it must be a multiple of the
            horizontal subsampling factor (e.g. 2 for ``NV12``), and
            packed formats add a further multiple from their
            pixel-group size (e.g. 6 for ``P030``, 4 for ``SBGGR10P``,
            8 for the ``PISP_COMP`` formats).
        height: Image height in pixels. For vertically-subsampled
            formats (e.g. ``NV12``, ``YUV420``) it must be a multiple
            of the vertical subsampling factor.
        strides: Per-plane row stride in bytes. Must have the same
            length as ``planes``. Strides larger than the minimum row
            size are allowed.
        rec: YCbCr matrix of the data. Used for a YUV format and
            ignored for an RGB or raw format. Defaults to
            :attr:`Rec.DEFAULT`, which means BT.601.
        color_range: Quantization range of the data. Defaults to
            :attr:`Range.DEFAULT`, which means limited range for a YUV
            format and full range for an RGB or raw format.
            :attr:`Range.LIMITED` on an RGB or raw buffer raises
            :class:`PixpatError`. The field is named ``color_range``
            because ``range`` is a builtin.
    """

    planes: Sequence
    fmt: str
    width: int
    height: int
    strides: Sequence[int] = field(default_factory=list)
    rec: Rec = Rec.DEFAULT
    color_range: Range = Range.DEFAULT


def supported_formats() -> list[str]:
    """Return the list of pixel-format names accepted by :class:`Buffer`.

    Format names follow the convention used by `kms++` and `pixutils`
    (e.g. ``"XRGB8888"``, ``"NV12"``, ``"YUYV"``) — not the DRM/V4L2
    four-character codes.
    """
    n = _lib.pixpat_format_count()
    return [_lib.pixpat_format_name(i).decode('ascii') for i in range(n)]


def is_supported(fmt: str) -> bool:
    """Return whether ``fmt`` is a known pixel-format name.

    Equivalent to ``fmt in supported_formats()`` but cheaper — it does not
    materialize the full list.
    """
    return bool(_lib.pixpat_format_supported(fmt.encode('ascii')))


def supported_patterns() -> list[str]:
    """Return the pattern names accepted by :func:`draw_pattern`.

    The list comes from the loaded library. A build profile that leaves
    a pattern out leaves it out of this list too.
    """
    n = _lib.pixpat_pattern_count()
    return [_lib.pixpat_pattern_name(i).decode('ascii') for i in range(n)]


def is_pattern_supported(pattern: str) -> bool:
    """Return whether ``pattern`` is a name accepted by :func:`draw_pattern`.

    Equivalent to ``pattern in supported_patterns()`` but cheaper — it
    does not materialize the full list.
    """
    return bool(_lib.pixpat_pattern_supported(pattern.encode('ascii')))


def build_info() -> dict[str, str]:
    """Return how the loaded ``libpixpat.so`` was built.

    The keys are ``version``, ``compiler``, ``buildtype``,
    ``optimization``, ``debug``, ``ndebug``, ``lto``, ``cpp_args``,
    ``profile`` and ``cpu_family``; more may be added. Values are the
    strings the library reports, so a boolean is ``'0'`` or ``'1'``.

    The same text is stored in the library file, one
    ``pixpat.<key>=<value>`` line per item, so a file on disk answers
    without being loaded::

        strings libpixpat.so | grep '^pixpat\\.'
    """
    text = _lib.pixpat_build_info().decode('utf-8')
    info = {}
    for line in text.splitlines():
        key, _, value = line.partition('=')
        info[key.removeprefix('pixpat.')] = value
    return info


def _serialize_pattern_params(
    params: str | Mapping[str, object] | None,
) -> bytes | None:
    """Encode `params` for the C ABI.

    Accepts a ready-made string (passed through verbatim) or a mapping of
    string keys to stringifiable values, which is serialized to the
    ``"key=val,key=val"`` form pixpat parses on the C side. Returns None
    if there is nothing to pass.
    """
    if params is None:
        return None
    if isinstance(params, str):
        return params.encode('ascii')
    if isinstance(params, Mapping):
        items = []
        for k, v in params.items():
            if not isinstance(k, str):
                raise TypeError(f'pattern params keys must be str, got {type(k).__name__}')
            sv = str(v)
            if ',' in k or '=' in k:
                raise ValueError(f'pattern params key contains , or =: {k!r}')
            if ',' in sv or '=' in sv:
                raise ValueError(f'pattern params value contains , or =: {sv!r}')
            items.append(f'{k}={sv}')
        return ','.join(items).encode('ascii')
    raise TypeError(f'pattern params must be None, str, or a Mapping, got {type(params).__name__}')


def draw_pattern(
    dst: Buffer,
    pattern: str | None = None,
    *,
    num_threads: int = 0,
    params: str | Mapping[str, object] | None = None,
) -> None:
    """Draw a test pattern into ``dst``.

    The pattern is encoded to the destination's color spec. A YUV
    destination receives the colors encoded with its ``rec`` and
    ``color_range``; an RGB or raw destination receives full-range RGB.
    A pattern whose samples are defined in a fixed color spec
    (``"smpte"``) carries that spec. Its samples are re-encoded from
    that spec to a YUV destination's ``rec`` and ``color_range``, and
    decoded from that spec for an RGB or raw destination.

    Args:
        dst: Destination buffer; all planes must be writable.
        pattern: Name of the pattern to draw. ``None`` selects the default
            (equivalent to ``"kmstest"``). A build profile may leave
            patterns out of the library; :func:`supported_patterns`
            lists the names the loaded library accepts. The catalog:

            * ``"kmstest"`` — color gradients with ramps, in the style of
              the original ``kmstest`` tool. The default.
            * ``"smpte"`` — SMPTE RP 219-1 color bars (with PLUGE).
            * ``"plain"`` — solid color fill from ``params["color"]``.
              See `params` below.
            * ``"checker"`` — black/white checkerboard. Optional
              ``params["cell"]`` (decimal positive integer, default 8)
              sets the cell size in pixels. ``"cell": "1"`` is a
              1-pixel chroma-subsampling stress test.
            * ``"hramp"`` — four horizontal stripes (R, G, B, gray),
              each a 0..max ramp along x. Combined per-channel and
              luma quantization check.
            * ``"vramp"`` — same as ``"hramp"`` rotated 90°: four
              vertical columns ramping along y.
            * ``"hbar"`` — horizontal bar (full image width, narrow
              along y) over a black background. Required
              ``params["pos"]`` (signed integer, top edge in pixels);
              optional ``params["width"]`` (positive integer, default
              32). The bar is split into seven equal-width regions
              colored white/red/white/green/white/blue/white.
            * ``"vbar"`` — same as ``"hbar"`` rotated 90°: vertical
              bar with ``pos`` measured along x.
            * ``"dramp"`` — diagonal RGB ramp (R on x, G on y,
              B on x+y).
            * ``"zoneplate"`` — centered radial cosine pattern,
              frequency ramping from DC at the center to Nyquist at
              the longer edge. Useful for spotting scaling/aliasing.

            ``"smpte"`` is defined by the spec in BT.709 / limited
            range, and the pattern carries that spec. A YUV destination
            receives the values re-encoded to its own ``rec`` and
            ``color_range``. A destination with :attr:`Rec.BT709` and
            :attr:`Range.LIMITED` receives the exact code values of
            the spec. An RGB destination receives the values decoded
            from BT.709 / limited range.
        num_threads: Worker-thread count. ``0`` selects a sensible
            default (one per online CPU, capped to a sane maximum);
            ``1`` runs single-threaded with no thread-spawn overhead;
            ``N > 1`` uses exactly ``N`` workers. Defaults to ``0``.
            Output is bit-identical regardless of the chosen count.
        params: Optional pattern-specific parameters. Either a mapping
            (``{"color": "ff0000"}``) — serialized to ``"color=ff0000"``
            for the C ABI — or a raw ``"key=val,key=val"`` string.
            Unknown keys are silently ignored; patterns that don't read
            params (``kmstest``, ``smpte``) ignore this entirely.
            Per-pattern keys:

            * ``"plain"`` reads ``"color"`` as a hex RGB(A) string with
              an optional ``"0x"`` prefix. The hex-digit count selects
              the layout: 6 → 8-bit ``RRGGBB``, 8 → 8-bit ``AARRGGBB``
              (alpha first), 12 → 16-bit ``RRRRGGGGBBBB``, 16 → 16-bit
              ``AAAARRRRGGGGBBBB``. Missing or malformed ``"color"``
              raises :class:`PixpatError`.
            * ``"checker"`` reads optional ``"cell"`` as a positive
              decimal integer; default 8. A non-positive or non-numeric
              value raises :class:`PixpatError`.
            * ``"hbar"`` / ``"vbar"`` read required ``"pos"`` (signed
              decimal integer, top/left edge of the bar in pixels;
              negative values clip at the edge) and optional ``"width"``
              (positive decimal integer, bar thickness; default 32).
              Missing/non-numeric ``pos`` or non-positive ``width``
              raises :class:`PixpatError`.

    Raises:
        ValueError: ``dst.planes`` exceeds the maximum plane count,
            ``dst.strides`` length does not match ``dst.planes``,
            ``pattern`` is not a name the loaded library accepts, or a
            ``params`` mapping value contains a forbidden ``,`` or ``=``.
        TypeError: A plane is read-only (e.g. ``bytes``, a read-only
            ``memoryview``), or ``params`` has an unsupported type.
        PixpatError: The underlying C call failed — typically an unknown
            ``fmt``, dimensions / strides incompatible with the format,
            pattern parameters that the pattern rejected, or a color
            spec that is not valid for ``dst``: ``Range.LIMITED`` on an
            RGB or raw buffer, or a ``rec`` or ``color_range`` outside
            the enums.

    Example:
        >>> w, h = 640, 480
        >>> stride = w * 4
        >>> data = bytearray(stride * h)
        >>> dst = Buffer([data], "XRGB8888", w, h, [stride])
        >>> draw_pattern(dst, "smpte")
        >>> draw_pattern(dst, "plain", params={"color": "ff0000"})
    """
    if pattern is None:
        pattern = 'kmstest'
    if not is_pattern_supported(pattern):
        raise ValueError(
            f'unknown pattern {pattern!r}; expected one of {supported_patterns()} or None'
        )
    if num_threads < 0:
        raise ValueError(f'num_threads must be >= 0, got {num_threads}')

    params_bytes = _serialize_pattern_params(params)

    c_buf = _Buffer()
    opts = _PatternOpts()
    opts.num_threads = num_threads
    opts.params = params_bytes

    with _PinnedBuffers() as pins:
        _fill_buffer(
            c_buf,
            pins,
            dst.planes,
            dst.fmt,
            dst.width,
            dst.height,
            dst.strides,
            int(dst.rec),
            int(dst.color_range),
            writable=True,
        )
        rc = _lib.pixpat_draw_pattern(
            ctypes.byref(c_buf), pattern.encode('ascii'), ctypes.byref(opts)
        )

    if rc != 0:
        raise PixpatError(f'pixpat_draw_pattern failed (rc={rc}); check format name and dimensions')


def convert(
    dst: Buffer,
    src: Buffer,
    *,
    num_threads: int = 0,
) -> None:
    """Convert pixel data from ``src`` into ``dst``.

    Both buffers must describe an image of the same width and height;
    only the pixel format may differ. Any format accepted by
    :func:`supported_formats` works as both source and destination in
    the default build (custom build profiles can mark individual formats
    read-only or write-only). Conversion is routed internally through a
    16-bit normalized RGB or YUV intermediate, so format-to-format
    conversions in either direction (e.g. ``NV12`` -> ``YUV420``,
    ``XRGB8888`` -> ``NV12``, ``SRGGB10`` -> ``BGR888``) are a single
    call. Bayer sources are decoded with a 3x3 bilinear demosaic.

    ``src.planes`` may hold read-only buffers (e.g. ``bytes``, mmap'd
    files, numpy arrays with ``writeable=False``); ``dst.planes`` must
    be writable.

    A conversion that crosses the RGB/YUV boundary uses the ``rec`` and
    ``color_range`` of the YUV buffer, whether it is the source or the
    destination. RGB to RGB needs no color math. YUV to YUV with the
    same spec on both sides repacks the samples unchanged.

    YUV to YUV with a different ``rec`` or ``color_range`` re-encodes
    the samples. The decode with the source spec and the encode with
    the destination spec are composed into one matrix and offset,
    applied once per pixel. Nothing clamps the intermediate values to
    the RGB gamut. A sample outside the nominal range, such as a
    sub-black or super-white PLUGE step, keeps its value if the
    destination range has room for it.

    Args:
        dst: Destination buffer.
        src: Source buffer.
        num_threads: Worker-thread count. ``0`` selects a sensible
            default (one per online CPU, capped to a sane maximum);
            ``1`` runs single-threaded with no thread-spawn overhead;
            ``N > 1`` uses exactly ``N`` workers. Defaults to ``0``.
            Output is bit-identical regardless of the chosen count.

    Raises:
        ValueError: ``dst`` and ``src`` have mismatched dimensions, a
            plane sequence exceeds the maximum plane count, or a
            strides length does not match its planes length.
        TypeError: A ``dst`` plane is read-only.
        PixpatError: The underlying C call failed — typically an
            unknown format name, a format disabled in the current build
            (or disabled in the requested direction), dimensions /
            strides incompatible with one of the formats, or a color
            spec that is not valid for one of the buffers:
            ``Range.LIMITED`` on an RGB or raw buffer, or a value
            outside the enums.

    Example:
        Cross-color-kind, multi-plane on both sides — paint an NV12
        source via :func:`draw_pattern`, then convert it to planar
        YUV420:

        >>> w, h = 64, 32
        >>> y_src = bytearray(w * h)
        >>> uv_src = bytearray(w * h // 2)
        >>> draw_pattern(Buffer([y_src, uv_src], "NV12", w, h, [w, w]),
        ...              "smpte")
        >>> y_dst = bytearray(w * h)
        >>> u_dst = bytearray(w * h // 4)
        >>> v_dst = bytearray(w * h // 4)
        >>> convert(
        ...     Buffer([y_dst, u_dst, v_dst], "YUV420", w, h,
        ...            [w, w // 2, w // 2]),
        ...     Buffer([y_src, uv_src], "NV12", w, h, [w, w]),
        ... )
    """
    if dst.width != src.width or dst.height != src.height:
        raise ValueError(
            f'dst dimensions {dst.width}x{dst.height} do not match '
            f'src dimensions {src.width}x{src.height}'
        )
    if num_threads < 0:
        raise ValueError(f'num_threads must be >= 0, got {num_threads}')

    c_dst = _Buffer()
    c_src = _Buffer()
    opts = _ConvertOpts()
    opts.num_threads = num_threads

    with _PinnedBuffers() as pins:
        _fill_buffer(
            c_dst,
            pins,
            dst.planes,
            dst.fmt,
            dst.width,
            dst.height,
            dst.strides,
            int(dst.rec),
            int(dst.color_range),
            writable=True,
            role='dst',
        )
        _fill_buffer(
            c_src,
            pins,
            src.planes,
            src.fmt,
            src.width,
            src.height,
            src.strides,
            int(src.rec),
            int(src.color_range),
            writable=False,
            role='src',
        )
        rc = _lib.pixpat_convert(ctypes.byref(c_dst), ctypes.byref(c_src), ctypes.byref(opts))

    if rc != 0:
        raise PixpatError(
            f'pixpat_convert failed (rc={rc}); check format names, dimensions, '
            f'and that src.fmt is a supported source format'
        )


__all__ = [
    'Buffer',
    'PixpatError',
    'Range',
    'Rec',
    'build_info',
    'convert',
    'draw_pattern',
    'is_pattern_supported',
    'is_supported',
    'supported_formats',
    'supported_patterns',
]


def _warn_on_version_mismatch() -> None:
    """Either side goes stale silently: the editable install symlinks the
    developer's own build/, and the package metadata is frozen at install
    time. A PIXPAT_LIB override is an explicit choice and is left alone."""
    if _lib_override:
        return
    try:
        pkg_version = importlib.metadata.version('pixpat')
    except importlib.metadata.PackageNotFoundError:
        return
    lib_version = build_info().get('version')
    if lib_version != pkg_version:
        warnings.warn(
            f'pixpat package metadata says {pkg_version} but the loaded libpixpat.so '
            f'reports {lib_version}; rebuild the library or reinstall the package',
            RuntimeWarning,
            stacklevel=2,
        )


_warn_on_version_mismatch()
