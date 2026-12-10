"""pixpat-conv: convert a raw frame, a PNG or a test pattern to a raw frame or a PNG.

Plane geometry comes from ``pixutils.formats``; PNG files go through
Pillow. Both are imported only when a conversion needs them, so
``--help``, ``--list-formats`` and ``--list-patterns`` work with pixpat
alone.
"""

import argparse
import gzip
import math
import os
import re
import sys
from collections.abc import Callable, Collection
from dataclasses import dataclass

import pixpat

PROG = 'pixpat-conv'

RECS = {'bt601': pixpat.Rec.BT601, 'bt709': pixpat.Rec.BT709, 'bt2020': pixpat.Rec.BT2020}
RANGES = {'limited': pixpat.Range.LIMITED, 'full': pixpat.Range.FULL}

# What a PNG holds, as pixpat formats: bytes R,G,B and R,G,B,A in memory.
PNG_RGB = 'BGR888'
PNG_RGBA = 'ABGR8888'

_SIZE_RE = re.compile(r'^(\d+)x(\d+)$')

EPILOG = """\
File names are parsed for a WxH token, a pixel format name, bt601/bt709/bt2020
and full/limited, split on '-' and '_': frame-640x480-NV12.raw. A format name
that holds a '_' is found as long as it is written whole:
frame_640x480_XVYU12_16161616.raw. The size and format options override the
source name; the destination name must agree with them. A pattern source takes
its size and format from the destination name when not given.

The rec and range tokens of a file name describe that file. --src-rec,
--src-range, --dst-rec and --dst-range override the tokens of their side. A
side with no rec takes the rec of the other side, and the same holds for the
range. Naming one side therefore documents the data without re-encoding it.
To re-encode, name both sides or use the options. An RGB or raw format has no
rec and is always full range. The rec and range tokens of a PNG name are
ignored: a PNG is RGB and has no spec.

A raw file holds the planes back to back, each row padded to its stride. A
'.gz' file is decompressed on read and compressed on write. The same format and
the same spec on both sides copies the data without conversion. A source
without alpha converted to a format with alpha gets alpha 0.
"""


class ToolError(Exception):
    """A user-facing error; main() prints it and exits."""


@dataclass
class NameHints:
    """What a file name says about the frame it holds."""

    width: int | None = None
    height: int | None = None
    fmt: str | None = None
    rec: str | None = None
    range: str | None = None

    @property
    def size(self) -> tuple[int, int] | None:
        if self.width is None or self.height is None:
            return None
        return self.width, self.height


@dataclass
class Spec:
    """The color spec of one side of a conversion. DEFAULT means the
    format's natural spec. An RGB or raw side has no spec and keeps
    both defaults."""

    rec: pixpat.Rec = pixpat.Rec.DEFAULT
    color_range: pixpat.Range = pixpat.Range.DEFAULT


@dataclass
class Job:
    """A conversion with every parameter resolved."""

    width: int
    height: int
    src_fmt: str
    dst_fmt: str
    src_spec: Spec
    dst_spec: Spec


def parse_name_hints(path: str, formats: Collection[str]) -> NameHints:
    """Parse WxH, a format name and rec/range tokens from a file name.

    The basename, without a '.gz' suffix and one more extension, is
    split on '-' and '_'. The first token of each kind wins. Tokens are
    matched case-insensitively. 'formats' holds the upper-case format
    names to look for.
    """
    name = os.path.splitext(os.path.basename(path).removesuffix('.gz'))[0]

    hints = NameHints()

    # A format name can hold '_' itself (XVYU12_16161616), so the split
    # would cut it apart. It is looked for in the whole name first, as
    # written and between separators, and taken out of the name. The
    # alternatives go longest first, so that a name which starts with
    # another one is not cut short.
    if formats:
        names = '|'.join(re.escape(f) for f in sorted(formats, key=len, reverse=True))
        if m := re.search(rf'(?<![^-_])(?:{names})(?![^-_])', name, re.IGNORECASE):
            hints.fmt = m[0].upper()
            name = name[: m.start()] + name[m.end() :]

    for token in re.split(r'[-_]', name):
        low = token.lower()
        if hints.width is None and (m := _SIZE_RE.match(low)) and int(m[1]) and int(m[2]):
            hints.width, hints.height = int(m[1]), int(m[2])
        elif hints.rec is None and low in RECS:
            hints.rec = low
        elif hints.range is None and low in RANGES:
            hints.range = low
    return hints


def parse_size(text: str) -> tuple[int, int]:
    m = _SIZE_RE.match(text.lower())
    if not m or not int(m[1]) or not int(m[2]):
        raise argparse.ArgumentTypeError(f'expected WxH, got {text!r}')
    return int(m[1]), int(m[2])


def parse_strides(text: str) -> list[int]:
    try:
        strides = [int(s) for s in text.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError(f'expected N[,N...], got {text!r}') from None
    if any(s <= 0 for s in strides):
        raise argparse.ArgumentTypeError(f'strides must be positive, got {text!r}')
    return strides


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PROG,
        description='Convert a raw frame file, a PNG file or a test pattern '
        'to a raw frame file or a PNG.',
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        'src',
        nargs='?',
        metavar='SRC',
        help='raw frame file (.gz allowed), PNG file, - for stdin, or a pattern name',
    )
    p.add_argument(
        'dst',
        nargs='?',
        metavar='DST',
        help='raw frame file (.gz allowed), PNG file, or - for stdout',
    )
    p.add_argument('-s', '--size', type=parse_size, metavar='WxH', help='source size')
    p.add_argument('-f', '--from', dest='src_fmt', metavar='FMT', help='source pixel format')
    p.add_argument(
        '-t',
        '--to',
        dest='dst_fmt',
        metavar='FMT',
        help=f'destination pixel format; a PNG accepts only {PNG_RGB} (the default) and {PNG_RGBA}',
    )
    p.add_argument(
        '--src-stride',
        type=parse_strides,
        metavar='N[,N...]',
        help='source strides: one value for plane 0 with the rest extrapolated, '
        'or one per plane (default: tight)',
    )
    p.add_argument(
        '--dst-stride',
        type=parse_strides,
        metavar='N[,N...]',
        help='destination strides, same form; padding bytes are zero (default: tight)',
    )
    p.add_argument(
        '--src-rec',
        type=str.lower,
        choices=list(RECS),
        help='source YCbCr encoding (default: the destination rec, else bt601)',
    )
    p.add_argument(
        '--dst-rec',
        type=str.lower,
        choices=list(RECS),
        help='destination YCbCr encoding (default: the source rec, else bt601)',
    )
    p.add_argument(
        '--src-range',
        type=str.lower,
        choices=list(RANGES),
        help='source quantization range (default: the destination range, else limited)',
    )
    p.add_argument(
        '--dst-range',
        type=str.lower,
        choices=list(RANGES),
        help='destination quantization range (default: the source range, else limited)',
    )
    p.add_argument(
        '-p',
        '--params',
        metavar='K=V[,K=V...]',
        help='pattern parameters, e.g. color=ff0000 for plain',
    )
    p.add_argument(
        '--threads', type=int, default=0, metavar='N', help='worker threads (default: one per CPU)'
    )
    p.add_argument(
        '--list-formats', action='store_true', help='print the pixel format names and exit'
    )
    p.add_argument('--list-patterns', action='store_true', help='print the pattern names and exit')
    return p


def classify_src(src: str) -> str:
    """'raw', 'png' or 'pattern'. An existing path wins over a pattern name."""
    if src == '-':
        return 'raw'
    if os.path.exists(src):
        return 'png' if src.lower().endswith('.png') else 'raw'
    if src in pixpat.supported_patterns():
        return 'pattern'
    raise ToolError(f'{src}: no such file, and not a pattern name (see --list-patterns)')


def classify_dst(dst: str) -> str:
    """'raw' or 'png'. Stdout is always raw."""
    if dst != '-' and dst.lower().endswith('.png'):
        return 'png'
    return 'raw'


def _check_no_spec(fmt: str, rec: str | None, color_range: str | None) -> None:
    """Reject a rec, or a limited range, given for a format that has
    no color spec."""
    if rec is not None:
        raise ToolError(f'{fmt} has no rec, but {rec} was given for it')
    if color_range == 'limited':
        raise ToolError(f'{fmt} is full range only, but limited was given for it')


def _inherit(a: str | None, b: str | None) -> tuple[str | None, str | None]:
    """Fill a missing value from the other side."""
    return a if a is not None else b, b if b is not None else a


def _spec(rec: str | None, color_range: str | None) -> Spec:
    """The Spec named by the tokens. A missing token means DEFAULT."""
    return Spec(
        RECS[rec] if rec is not None else pixpat.Rec.DEFAULT,
        RANGES[color_range] if color_range is not None else pixpat.Range.DEFAULT,
    )


def resolve_specs(
    args: argparse.Namespace,
    src_fmt: str,
    dst_fmt: str,
    src_hints: NameHints,
    dst_hints: NameHints,
    carries_spec: Callable[[str], bool],
) -> tuple[Spec, Spec]:
    """The color spec of each side, from its option and its file name.

    A side without a rec takes the other side's rec, and the same
    holds for the range. A conversion with a token on one side only
    therefore stays a repack. An RGB or raw side has no spec: a rec or
    a limited range given for it is an error, and it neither takes a
    value from the other side nor gives one.
    """
    src_rec = args.src_rec or src_hints.rec
    src_range = args.src_range or src_hints.range
    dst_rec = args.dst_rec or dst_hints.rec
    dst_range = args.dst_range or dst_hints.range

    src_carries = carries_spec(src_fmt)
    dst_carries = carries_spec(dst_fmt)
    if not src_carries:
        _check_no_spec(src_fmt, src_rec, src_range)
        src_rec = src_range = None
    if not dst_carries:
        _check_no_spec(dst_fmt, dst_rec, dst_range)
        dst_rec = dst_range = None
    if src_carries and dst_carries:
        src_rec, dst_rec = _inherit(src_rec, dst_rec)
        src_range, dst_range = _inherit(src_range, dst_range)
    return _spec(src_rec, src_range), _spec(dst_rec, dst_range)


def resolve(
    args: argparse.Namespace,
    src_kind: str,
    dst_kind: str,
    src_hints: NameHints,
    dst_hints: NameHints,
    carries_spec: Callable[[str], bool],
    png: tuple[int, int, bool] | None = None,
) -> Job:
    """Combine the options, the file names and the PNG header into a Job.

    'png' is (width, height, has_alpha) of a PNG source.
    """
    if args.src_stride is not None and src_kind != 'raw':
        raise ToolError('--src-stride applies only to a raw source')
    if args.dst_stride is not None and dst_kind != 'raw':
        raise ToolError('--dst-stride applies only to a raw destination')
    if args.params is not None and src_kind != 'pattern':
        raise ToolError('--params applies only to a pattern source')

    has_alpha = False
    if src_kind == 'png':
        assert png is not None
        width, height, has_alpha = png
        if args.size is not None and args.size != (width, height):
            raise ToolError(
                f'--size {args.size[0]}x{args.size[1]} does not match the PNG size {width}x{height}'
            )
        if src_hints.size is not None and src_hints.size != (width, height):
            raise ToolError(
                f'{args.src}: the name says {src_hints.width}x{src_hints.height} '
                f'but the PNG is {width}x{height}'
            )
    elif args.size is not None:
        width, height = args.size
    elif src_kind == 'raw' and src_hints.size is not None:
        width, height = src_hints.size
    elif src_kind == 'pattern' and dst_hints.size is not None:
        width, height = dst_hints.size
    elif src_kind == 'raw':
        raise ToolError(
            'source size unknown: give --size WxH or name the file like frame-640x480-NV12.raw'
        )
    else:
        raise ToolError(
            'pattern source needs a size: give --size WxH or a WxH token in the destination name'
        )
    if dst_hints.size is not None and dst_hints.size != (width, height):
        raise ToolError(
            f'destination size {dst_hints.width}x{dst_hints.height} (from the file name) '
            f'does not match the source size {width}x{height}'
        )

    if args.dst_fmt is not None:
        dst_fmt = args.dst_fmt
        if dst_hints.fmt is not None and dst_hints.fmt != dst_fmt:
            raise ToolError(f'destination name says {dst_hints.fmt} but --to is {dst_fmt}')
    elif dst_hints.fmt is not None:
        dst_fmt = dst_hints.fmt
    elif dst_kind == 'png':
        dst_fmt = PNG_RGB
    else:
        dst_fmt = None

    if src_kind == 'png':
        if args.src_fmt is not None:
            raise ToolError('--from does not apply to a PNG source')
        src_fmt = PNG_RGBA if has_alpha else PNG_RGB
    elif args.src_fmt is not None:
        src_fmt = args.src_fmt
    elif src_kind == 'raw':
        if src_hints.fmt is None:
            raise ToolError(
                'source format unknown: give --from FMT or name the file like '
                'frame-640x480-NV12.raw'
            )
        src_fmt = src_hints.fmt
    else:
        if dst_fmt is None:
            raise ToolError(
                'destination format unknown: give --to FMT or a format token in the '
                'destination name'
            )
        src_fmt = dst_fmt
    if dst_fmt is None:
        dst_fmt = src_fmt

    if dst_kind == 'png' and dst_fmt not in (PNG_RGB, PNG_RGBA):
        raise ToolError(f'PNG output supports only {PNG_RGB} and {PNG_RGBA}, not {dst_fmt}')

    src_spec, dst_spec = resolve_specs(args, src_fmt, dst_fmt, src_hints, dst_hints, carries_spec)
    return Job(width, height, src_fmt, dst_fmt, src_spec, dst_spec)


def check_size(info, fmt: str, width: int, height: int) -> None:
    """Reject a size the format cannot hold.

    pixutils asserts on such sizes, and pixpat reports them with a
    generic error. The rule below matches pixpat's own alignment checks.
    """
    aw = math.lcm(info.pixel_align[0], *(p.pixels_per_block * p.hsub for p in info.planes))
    ah = math.lcm(info.pixel_align[1], *(p.vsub for p in info.planes))
    if width % aw or height % ah:
        raise ToolError(
            f'{width}x{height} is not a valid size for {fmt}: width must be '
            f'a multiple of {aw}, height a multiple of {ah}'
        )


def plane_geometry(
    info,
    fmt: str,
    width: int,
    height: int,
    strides: list[int] | None = None,
    option: str = '--src-stride',
) -> tuple[list[int], list[int], list[int]]:
    """Per-plane (strides, row_bytes, sizes) of a frame.

    Tight unless 'strides' is given. A single stride is plane 0's; the
    other planes keep its padding ratio. A list gives every plane's
    stride. 'option' names the option in error messages.
    """
    n = len(info.planes)
    tight = [info.stride(width, i) for i in range(n)]
    if strides is None:
        strides = tight
    elif len(strides) == 1:
        try:
            strides = [info.extrapolate_stride(strides[0], i) for i in range(n)]
        except ValueError as e:
            raise ToolError(f'{option}: {e}') from None
    elif len(strides) != n:
        raise ToolError(
            f'{option}: {fmt} has {n} planes, expected 1 or {n} values, got {len(strides)}'
        )
    for i, (stride, min_stride) in enumerate(zip(strides, tight)):
        if stride < min_stride:
            raise ToolError(
                f'{option}: plane {i} stride {stride} is below the minimum '
                f'{min_stride} for {fmt} at width {width}'
            )
    sizes = [info.planesize(strides[i], height, i) for i in range(n)]
    return strides, tight, sizes


def slice_planes(data, sizes: list[int]) -> list[memoryview]:
    """Views of the planes stored back to back in 'data'."""
    mv = memoryview(data)
    planes = []
    offset = 0
    for size in sizes:
        planes.append(mv[offset : offset + size])
        offset += size
    return planes


def copy_rows(
    dst: memoryview, dst_stride: int, src: memoryview, src_stride: int, row_bytes: int
) -> None:
    """Copy a plane row by row; 'row_bytes' is the pixel data per row."""
    if dst_stride == src_stride:
        dst[:] = src[: len(dst)]
        return
    for y in range(len(dst) // dst_stride):
        dst[y * dst_stride : y * dst_stride + row_bytes] = src[
            y * src_stride : y * src_stride + row_bytes
        ]


def read_source(path: str) -> bytes:
    if path == '-':
        data = sys.stdin.buffer.read()
        if data[:2] == b'\x1f\x8b':
            data = gzip.decompress(data)
        return data
    with open(path, 'rb') as f:
        data = f.read()
    if path.endswith('.gz'):
        data = gzip.decompress(data)
    return data


def write_raw(path: str, data: bytes | bytearray) -> None:
    if path == '-':
        sys.stdout.buffer.write(data)
    elif path.endswith('.gz'):
        with gzip.open(path, 'wb') as f:
            f.write(data)
    else:
        with open(path, 'wb') as f:
            f.write(data)


def open_png(path: str):
    """Return (image, width, height, has_alpha)."""
    from PIL import Image

    img = Image.open(path)
    has_alpha = img.mode in ('RGBA', 'LA', 'PA') or 'transparency' in img.info
    return img, img.width, img.height, has_alpha


def png_plane(img, has_alpha: bool) -> bytes:
    """The image as one tight R,G,B or R,G,B,A plane."""
    if img.mode in ('I', 'I;16', 'I;16B', 'I;16L', 'I;16N'):
        # convert('L') clips 16-bit values instead of scaling them.
        img = img.convert('I').point([v >> 8 for v in range(65536)], 'L')
    return img.convert('RGBA' if has_alpha else 'RGB').tobytes()


def write_png(path: str, fmt: str, width: int, height: int, data: bytearray) -> None:
    from PIL import Image

    mode = 'RGBA' if fmt == PNG_RGBA else 'RGB'
    Image.frombytes(mode, (width, height), bytes(data)).save(path)


def run(args: argparse.Namespace) -> None:
    formats = pixpat.supported_formats()
    for attr in ('src_fmt', 'dst_fmt'):
        name = getattr(args, attr)
        if name is not None:
            name = name.upper()
            if name not in formats:
                raise ToolError(f"unknown pixel format '{name}' (see --list-formats)")
            setattr(args, attr, name)

    src_kind = classify_src(args.src)
    dst_kind = classify_dst(args.dst)

    try:
        from pixutils.formats import PixelColorEncoding, PixelFormats

        if 'png' in (src_kind, dst_kind):
            import PIL.Image  # noqa: F401
    except ModuleNotFoundError as e:
        raise ToolError(
            f"cannot import '{e.name}'; install pixpat with the 'tools' extra (pixpat[tools])"
        ) from None

    src_hints = NameHints()
    if src_kind != 'pattern' and args.src != '-':
        src_hints = parse_name_hints(args.src, formats)
    dst_hints = NameHints()
    if dst_kind == 'png':
        # A PNG name such as nv12-bt709.png describes the source, not
        # the PNG. Only the PNG formats are matched, and the rec and
        # range tokens are dropped: a PNG is RGB and has no spec.
        dst_hints = parse_name_hints(args.dst, (PNG_RGB, PNG_RGBA))
        dst_hints.rec = dst_hints.range = None
    elif args.dst != '-':
        dst_hints = parse_name_hints(args.dst, formats)

    png = None
    img = None
    has_alpha = False
    if src_kind == 'png':
        img, width, height, has_alpha = open_png(args.src)
        png = (width, height, has_alpha)

    def lookup(fmt):
        try:
            return PixelFormats.find_by_name(fmt)
        except StopIteration:
            raise ToolError(f'no geometry information for {fmt}') from None

    def carries_spec(fmt):
        """Whether a format has a color spec. YUV formats have one; RGB
        and raw formats do not."""
        return lookup(fmt).color == PixelColorEncoding.YUV

    job = resolve(args, src_kind, dst_kind, src_hints, dst_hints, carries_spec, png)

    src_info = lookup(job.src_fmt)
    dst_info = lookup(job.dst_fmt)
    check_size(src_info, job.src_fmt, job.width, job.height)
    check_size(dst_info, job.dst_fmt, job.width, job.height)

    dst_strides, row_bytes, dst_sizes = plane_geometry(
        dst_info, job.dst_fmt, job.width, job.height, args.dst_stride, '--dst-stride'
    )

    def buffer(fmt, planes, strides, spec):
        """One side of the conversion, carrying that side's spec."""
        return pixpat.Buffer(
            planes, fmt, job.width, job.height, strides, spec.rec, spec.color_range
        )

    dst_data = bytearray(sum(dst_sizes))
    dst = buffer(job.dst_fmt, slice_planes(dst_data, dst_sizes), dst_strides, job.dst_spec)

    def draw(buf):
        try:
            pixpat.draw_pattern(
                buf,
                args.src,
                num_threads=args.threads,
                params=args.params,
            )
        except pixpat.PixpatError as e:
            raise ToolError(f"pattern '{args.src}' failed; check --params: {e}") from None

    # One format and one spec on both sides: the samples pass through
    # unchanged, and a pattern is drawn straight into the destination.
    unchanged = job.src_fmt == job.dst_fmt and job.src_spec == job.dst_spec

    if src_kind == 'pattern':
        if unchanged:
            draw(dst)
        else:
            src_strides, _, src_sizes = plane_geometry(src_info, job.src_fmt, job.width, job.height)
            src = buffer(
                job.src_fmt,
                slice_planes(bytearray(sum(src_sizes)), src_sizes),
                src_strides,
                job.src_spec,
            )
            draw(src)
            pixpat.convert(dst, src, num_threads=args.threads)
    else:
        if src_kind == 'png':
            data = png_plane(img, has_alpha)
            src_strides, _, src_sizes = plane_geometry(src_info, job.src_fmt, job.width, job.height)
        else:
            data = read_source(args.src)
            src_strides, _, src_sizes = plane_geometry(
                src_info, job.src_fmt, job.width, job.height, args.src_stride
            )
        need = sum(src_sizes)
        if len(data) < need:
            what = 'stdin' if args.src == '-' else args.src
            raise ToolError(
                f'{what}: file is {len(data)} bytes, need {need} for '
                f'{job.width}x{job.height} {job.src_fmt}'
            )
        src_planes = slice_planes(data, src_sizes)
        if unchanged:
            for i in range(len(src_planes)):
                copy_rows(
                    dst.planes[i], dst_strides[i], src_planes[i], src_strides[i], row_bytes[i]
                )
        else:
            src = buffer(job.src_fmt, src_planes, src_strides, job.src_spec)
            pixpat.convert(dst, src, num_threads=args.threads)

    if dst_kind == 'png':
        write_png(args.dst, job.dst_fmt, job.width, job.height, dst_data)
    else:
        write_raw(args.dst, dst_data)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # parse_args() leaves an optional positional empty when an option
    # comes between the two positionals.
    args = parser.parse_intermixed_args(argv)

    if args.list_formats:
        print('\n'.join(pixpat.supported_formats()))
        return 0
    if args.list_patterns:
        print('\n'.join(pixpat.supported_patterns()))
        return 0
    if args.src is None or args.dst is None:
        parser.error('SRC and DST are required')
    if args.threads < 0:
        parser.error('--threads must be >= 0')

    try:
        run(args)
    except (ToolError, pixpat.PixpatError, OSError) as e:
        sys.exit(f'{PROG}: {e}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
