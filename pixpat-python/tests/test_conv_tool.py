"""Tests for the pixpat-conv tool.

The expected bytes are built with the pixpat API and pixutils geometry
directly, independent of the tool's own geometry code. Skipped when
pixutils is missing; the PNG tests are skipped when Pillow is missing.
"""

import gzip
import io
import sys

import pixpat
import pytest
from pixpat.tools import conv

pytest.importorskip('pixutils')
from pixutils.formats import PixelFormats

W, H = 64, 32
DEFAULT = (pixpat.Rec.DEFAULT, pixpat.Range.DEFAULT)


def alloc(fmt, w, h):
    """A tight frame: (planes, strides, backing bytearray)."""
    info = PixelFormats.find_by_name(fmt)
    strides = [info.stride(w, i) for i in range(len(info.planes))]
    sizes = [info.planesize(strides[i], h, i) for i in range(len(strides))]
    data = bytearray(sum(sizes))
    planes = []
    offset = 0
    for size in sizes:
        planes.append(memoryview(data)[offset : offset + size])
        offset += size
    return planes, strides, data


def draw(
    fmt,
    w=W,
    h=H,
    pattern='smpte',
    rec=pixpat.Rec.DEFAULT,
    color_range=pixpat.Range.DEFAULT,
    **kw,
) -> bytes:
    planes, strides, data = alloc(fmt, w, h)
    pixpat.draw_pattern(pixpat.Buffer(planes, fmt, w, h, strides, rec, color_range), pattern, **kw)
    return bytes(data)


def convert(
    src_data, src_fmt, dst_fmt, w=W, h=H, src_spec=DEFAULT, dst_spec=DEFAULT, **kw
) -> bytes:
    """A conversion with a (rec, range) spec per side."""
    src_planes, src_strides, _ = alloc(src_fmt, w, h)
    src_planes = conv.slice_planes(src_data, [len(p) for p in src_planes])
    dst_planes, dst_strides, dst_data = alloc(dst_fmt, w, h)
    pixpat.convert(
        pixpat.Buffer(dst_planes, dst_fmt, w, h, dst_strides, *dst_spec),
        pixpat.Buffer(src_planes, src_fmt, w, h, src_strides, *src_spec),
        **kw,
    )
    return bytes(dst_data)


def run(*argv):
    assert conv.main([str(a) for a in argv]) == 0


def fail(*argv) -> str:
    with pytest.raises(SystemExit) as ei:
        conv.main([str(a) for a in argv])
    return str(ei.value.code)


def test_pattern_to_raw(tmp_path):
    out = tmp_path / 'out.raw'
    run('-s', f'{W}x{H}', '-t', 'xrgb8888', 'smpte', out)
    assert out.read_bytes() == draw('XRGB8888')


def test_pattern_size_and_format_from_dst_name(tmp_path):
    out = tmp_path / f'smpte-{W}x{H}-nv12.raw'
    run('smpte', out)
    assert out.read_bytes() == draw('NV12')


def test_pattern_params(tmp_path):
    out = tmp_path / f'plain-{W}x{H}-bgr888.raw'
    run('plain', '-p', 'color=ff0000', out)
    assert out.read_bytes()[:3] == b'\xff\x00\x00'


def test_pattern_drawn_in_from_format_then_converted(tmp_path):
    out = tmp_path / 'out.raw'
    run('-s', f'{W}x{H}', '-f', 'nv12', '-t', 'bgr888', 'smpte', out)
    assert out.read_bytes() == convert(draw('NV12'), 'NV12', 'BGR888')


def test_pattern_rec_and_range(tmp_path):
    out = tmp_path / f'out-{W}x{H}-nv12.raw'
    run('smpte', '--dst-rec', 'bt709', '--dst-range', 'full', out)
    expected = draw('NV12', rec=pixpat.Rec.BT709, color_range=pixpat.Range.FULL)
    assert out.read_bytes() == expected


def test_pattern_rec_from_dst_name(tmp_path):
    out = tmp_path / f'out-{W}x{H}-nv12-bt709.raw'
    run('smpte', out)
    assert out.read_bytes() == draw('NV12', rec=pixpat.Rec.BT709)


def test_pattern_reencoded_between_the_two_specs(tmp_path):
    """--from and --to name the same format, but the two specs differ.
    The pattern is drawn into a source buffer with the source spec and
    re-encoded to the destination spec."""
    out = tmp_path / 'out.raw'
    spec = ('--src-rec', 'bt709', '--dst-rec', 'bt601')
    run('-s', f'{W}x{H}', '-f', 'nv12', '-t', 'nv12', *spec, 'smpte', out)
    expected = convert(
        draw('NV12', rec=pixpat.Rec.BT709),
        'NV12',
        'NV12',
        src_spec=(pixpat.Rec.BT709, pixpat.Range.DEFAULT),
        dst_spec=(pixpat.Rec.BT601, pixpat.Range.DEFAULT),
    )
    assert out.read_bytes() == expected
    assert out.read_bytes() != draw('NV12')


def test_raw_to_raw_matches_api(tmp_path):
    src = tmp_path / f'in-{W}x{H}-nv12.raw'
    src.write_bytes(draw('NV12'))
    out = tmp_path / 'out-bgr888.raw'
    run(src, out)
    assert out.read_bytes() == convert(draw('NV12'), 'NV12', 'BGR888')

    run(src, out, '--src-rec', 'bt709', '--src-range', 'full')
    expected = convert(
        draw('NV12'), 'NV12', 'BGR888', src_spec=(pixpat.Rec.BT709, pixpat.Range.FULL)
    )
    assert out.read_bytes() == expected


def test_reencode_from_the_file_names(tmp_path):
    """Both names carry a range token, so the samples are re-encoded."""
    src = tmp_path / f'in-{W}x{H}-nv12-limited.raw'
    src.write_bytes(draw('NV12'))
    out = tmp_path / f'out-{W}x{H}-nv12-full.raw'
    run(src, out)
    expected = convert(
        draw('NV12'),
        'NV12',
        'NV12',
        src_spec=(pixpat.Rec.DEFAULT, pixpat.Range.LIMITED),
        dst_spec=(pixpat.Rec.DEFAULT, pixpat.Range.FULL),
    )
    assert out.read_bytes() == expected
    assert out.read_bytes() != draw('NV12')


def test_reencode_from_the_options(tmp_path):
    """The same format on both sides with different specs is a
    re-encode, not a copy."""
    src = tmp_path / f'in-{W}x{H}-nv12.raw'
    src.write_bytes(draw('NV12'))
    out = tmp_path / 'out-nv12.raw'
    run(src, out, '--src-rec', 'bt709', '--dst-rec', 'bt601')
    expected = convert(
        draw('NV12'),
        'NV12',
        'NV12',
        src_spec=(pixpat.Rec.BT709, pixpat.Range.DEFAULT),
        dst_spec=(pixpat.Rec.BT601, pixpat.Range.DEFAULT),
    )
    assert out.read_bytes() == expected
    assert out.read_bytes() != draw('NV12')


def test_spec_inherited_by_the_unnamed_side(tmp_path):
    """One name carries a token, so both sides get it and the
    conversion stays a repack."""
    src = tmp_path / f'in-{W}x{H}-nv12-bt709.raw'
    src.write_bytes(draw('NV12'))
    out = tmp_path / 'out-yuyv.raw'
    run(src, out)
    assert out.read_bytes() == convert(draw('NV12'), 'NV12', 'YUYV')

    plain = tmp_path / f'in-{W}x{H}-nv12.raw'
    plain.write_bytes(draw('NV12'))
    out = tmp_path / 'out-nv12-full.raw'
    run(plain, out)
    assert out.read_bytes() == draw('NV12')


def test_rgb_side_carries_no_spec(tmp_path):
    """An RGB format has no matrix and is always full range."""
    src = tmp_path / f'in-{W}x{H}-nv12.raw'
    src.write_bytes(draw('NV12'))
    out = tmp_path / 'out-bgr888.raw'
    assert 'BGR888 has no rec' in fail(src, out, '--dst-rec', 'bt709')
    assert 'BGR888 has no rec' in fail(src, tmp_path / 'out-bgr888-bt709.raw')
    assert 'BGR888 is full range only' in fail(src, out, '--dst-range', 'limited')
    assert 'BGR888 is full range only' in fail(src, tmp_path / 'out-bgr888-limited.raw')

    full = tmp_path / 'out-bgr888-full.raw'
    run(src, full)
    assert full.read_bytes() == convert(draw('NV12'), 'NV12', 'BGR888')


def test_options_override_src_name(tmp_path):
    src = tmp_path / 'in-1x1-yuyv.raw'
    src.write_bytes(draw('NV12'))
    out = tmp_path / 'out.raw'
    run(src, out, '-s', f'{W}x{H}', '-f', 'nv12', '-t', 'bgr888')
    assert out.read_bytes() == convert(draw('NV12'), 'NV12', 'BGR888')


def pad(tight: bytes, row_bytes: int, rows: int, stride: int, fill=b'\0') -> bytes:
    """Pad every row of a tight plane blob to 'stride' bytes."""
    return b''.join(
        tight[i * row_bytes : (i + 1) * row_bytes] + fill * (stride - row_bytes)
        for i in range(rows)
    )


def padded_nv12(stride, fill=b'\0') -> bytes:
    tight = draw('NV12')
    y, uv = tight[: W * H], tight[W * H :]
    return pad(y, W, H, stride, fill) + pad(uv, W, H // 2, stride, fill)


@pytest.mark.parametrize('stride', ['100', '100,100'])
def test_raw_padded_src_stride(tmp_path, stride):
    src = tmp_path / f'in-{W}x{H}-nv12.raw'
    src.write_bytes(padded_nv12(100, fill=b'\xaa'))
    out = tmp_path / 'out-bgr888.raw'
    run(src, out, '--src-stride', stride)
    assert out.read_bytes() == convert(draw('NV12'), 'NV12', 'BGR888')


@pytest.mark.parametrize('stride', ['100', '100,100'])
def test_raw_padded_dst_stride(tmp_path, stride):
    src = tmp_path / f'in-{W}x{H}-bgr888.raw'
    src.write_bytes(draw('BGR888'))
    out = tmp_path / 'out-nv12.raw'
    run(src, out, '--dst-stride', stride)
    tight = convert(draw('BGR888'), 'BGR888', 'NV12')
    expected = pad(tight[: W * H], W, H, 100) + pad(tight[W * H :], W, H // 2, 100)
    assert out.read_bytes() == expected


def test_pattern_dst_stride(tmp_path):
    out = tmp_path / f'out-{W}x{H}-xrgb8888.raw'
    run('smpte', out, '--dst-stride', str(W * 4 + 16))
    assert out.read_bytes() == pad(draw('XRGB8888'), W * 4, H, W * 4 + 16)


def test_same_format_restride(tmp_path):
    src = tmp_path / f'in-{W}x{H}-nv12.raw'
    src.write_bytes(padded_nv12(100, fill=b'\xaa'))
    out = tmp_path / 'out-nv12.raw'
    run(src, out, '--src-stride', '100')
    assert out.read_bytes() == draw('NV12')

    run(src, out, '--src-stride', '100', '--dst-stride', '96')
    assert out.read_bytes() == padded_nv12(96)

    run(src, out, '--src-stride', '100', '--dst-stride', '100')
    assert out.read_bytes() == padded_nv12(100, fill=b'\xaa')


@pytest.mark.parametrize('fmt', ['T430', 'P030', 'XYYY2101010', 'SBGGR10P', 'Y12P'])
def test_packed_formats_roundtrip(tmp_path, fmt):
    """Formats with several pixels per storage word, drawn and read back."""
    w, h = 96, 48
    src = tmp_path / f'in-{w}x{h}-{fmt.lower()}.raw'
    run('smpte', src)
    assert src.read_bytes() == draw(fmt, w, h)
    out = tmp_path / 'out-bgr888.raw'
    run(src, out)
    assert out.read_bytes() == convert(draw(fmt, w, h), fmt, 'BGR888', w, h)


def test_format_name_with_underscore(tmp_path):
    """The format is found in a file name on either side, though the
    name is split on the '_' the format holds."""
    fmt = 'XVYU12_16161616'
    src = tmp_path / f'in_{W}x{H}_{fmt.lower()}.raw'
    run('smpte', src)
    assert src.read_bytes() == draw(fmt)
    out = tmp_path / 'out-bgr888.raw'
    run(src, out)
    assert out.read_bytes() == convert(draw(fmt), fmt, 'BGR888')


def test_longer_file_is_accepted(tmp_path):
    src = tmp_path / f'in-{W}x{H}-nv12.raw'
    src.write_bytes(draw('NV12') + b'\xaa' * 100)
    out = tmp_path / 'out-nv12.raw'
    run(src, out)
    assert out.read_bytes() == draw('NV12')


def test_gz_in_and_out(tmp_path):
    src = tmp_path / f'in-{W}x{H}-nv12.raw.gz'
    src.write_bytes(gzip.compress(draw('NV12')))
    out = tmp_path / 'out-yuyv.raw.gz'
    run(src, out)
    assert gzip.decompress(out.read_bytes()) == convert(draw('NV12'), 'NV12', 'YUYV')


@pytest.mark.parametrize('compressed', [False, True])
def test_stdin_stdout(monkeypatch, capsysbinary, compressed):
    data = draw('NV12')
    if compressed:
        data = gzip.compress(data)
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(data)))
    run('-', '-', '-s', f'{W}x{H}', '-f', 'nv12', '-t', 'bgr888')
    assert capsysbinary.readouterr().out == convert(draw('NV12'), 'NV12', 'BGR888')


def test_png_roundtrip_rgb(tmp_path):
    pytest.importorskip('PIL')
    src = tmp_path / f'in-{W}x{H}-bgr888.raw'
    src.write_bytes(draw('BGR888'))
    png = tmp_path / 'x.png'
    run(src, png)
    back = tmp_path / 'back-bgr888.raw'
    run(png, back)
    assert back.read_bytes() == draw('BGR888')


def test_png_roundtrip_rgba(tmp_path):
    pytest.importorskip('PIL')
    png = tmp_path / f'plain-{W}x{H}.png'
    run('plain', '-p', 'color=80112233', '-t', 'abgr8888', png)
    back = tmp_path / 'back-abgr8888.raw'
    run(png, back)
    assert back.read_bytes()[:4] == b'\x11\x22\x33\x80'


def test_png_gray_source(tmp_path):
    Image = pytest.importorskip('PIL.Image')
    png = tmp_path / 'gray.png'
    Image.frombytes('L', (W, H), bytes(range(256)) * (W * H // 256)).save(png)
    out = tmp_path / 'out-bgr888.raw'
    run(png, out)
    data = out.read_bytes()
    assert data[0:3] == b'\x00\x00\x00'
    assert data[3:6] == b'\x01\x01\x01'
    assert data[-3:] == b'\xff\xff\xff'


def test_png_dst_rejects_other_formats(tmp_path):
    pytest.importorskip('PIL')
    assert 'PNG output supports only' in fail(
        'smpte', '-s', f'{W}x{H}', '-t', 'nv12', tmp_path / 'x.png'
    )
    assert '--dst-stride applies only to a raw destination' in fail(
        'smpte', '-s', f'{W}x{H}', '--dst-stride', '256', tmp_path / 'x.png'
    )


def test_png_dst_name_may_name_the_source_format(tmp_path):
    Image = pytest.importorskip('PIL.Image')
    src = tmp_path / f'in-{W}x{H}-nv12.raw'
    src.write_bytes(draw('NV12'))
    run(src, tmp_path / 'nv12.png')
    assert Image.open(tmp_path / 'nv12.png').mode == 'RGB'
    run(src, tmp_path / 'nv12-abgr8888.png')
    assert Image.open(tmp_path / 'nv12-abgr8888.png').mode == 'RGBA'


def test_png_dst_name_spec_tokens_ignored(tmp_path):
    """A PNG is RGB. The rec and range tokens of its name are ignored."""
    Image = pytest.importorskip('PIL.Image')
    src = tmp_path / f'in-{W}x{H}-nv12.raw'
    src.write_bytes(draw('NV12'))
    png = tmp_path / 'nv12-bt709-full.png'
    run(src, png)
    assert Image.open(png).tobytes() == convert(draw('NV12'), 'NV12', 'BGR888')


def test_list_formats(capsys):
    run('--list-formats')
    assert capsys.readouterr().out.split() == pixpat.supported_formats()


def test_list_patterns(capsys):
    run('--list-patterns')
    assert capsys.readouterr().out.split() == pixpat.supported_patterns()


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('frame-640x480-nv12.raw', (640, 480, 'NV12', None, None)),
        (
            '/x/y/FRAME_1920x1080_XRGB8888_BT709_full.bin.gz',
            (1920, 1080, 'XRGB8888', 'bt709', 'full'),
        ),
        ('out.raw', (None, None, None, None, None)),
        ('a-640x480.raw', (640, 480, None, None, None)),
        ('nv12-limited', (None, None, 'NV12', None, 'limited')),
        ('x-0x10.raw', (None, None, None, None, None)),
        ('c8-64x32.raw', (64, 32, None, None, None)),
        ('smpte', (None, None, None, None, None)),
        # A format name with a '_' of its own, next to either separator.
        ('frame-640x480-XVYU12_16161616.raw', (640, 480, 'XVYU12_16161616', None, None)),
        (
            'frame_640x480_xvyu12_16161616_bt709_limited.raw.gz',
            (640, 480, 'XVYU12_16161616', 'bt709', 'limited'),
        ),
        ('xvyu12_16161616', (None, None, 'XVYU12_16161616', None, None)),
        # It has to be written whole: with its own '_', and not as a
        # part of a longer word.
        ('frame-640x480-xvyu12-16161616.raw', (640, 480, None, None, None)),
        ('frame-640x480-xvyu12_16161616x.raw', (640, 480, None, None, None)),
        ('xnv12-640x480.raw', (640, 480, None, None, None)),
        # The first format wins, and what follows it is still parsed.
        ('nv12-yuyv-640x480-full.raw', (640, 480, 'NV12', None, 'full')),
    ],
)
def test_parse_name_hints(name, expected):
    hints = conv.parse_name_hints(name, set(pixpat.supported_formats()))
    assert (hints.width, hints.height, hints.fmt, hints.rec, hints.range) == expected


def test_errors(tmp_path):
    nv12 = tmp_path / f'in-{W}x{H}-nv12.raw'
    nv12.write_bytes(draw('NV12'))
    bare = tmp_path / 'in.raw'
    bare.write_bytes(draw('NV12'))
    out = tmp_path / 'out.raw'

    assert 'source size unknown' in fail(bare, out)
    assert 'source format unknown' in fail(bare, out, '-s', f'{W}x{H}')
    assert 'pattern source needs a size' in fail('smpte', out, '-t', 'nv12')
    assert 'destination format unknown' in fail('smpte', out, '-s', f'{W}x{H}')
    assert 'no such file, and not a pattern name' in fail(tmp_path / 'nosuch', out)
    assert 'unknown pixel format' in fail(nv12, out, '-t', 'foo')
    assert 'no geometry information for Y16' in fail(nv12, out, '-t', 'y16')
    assert 'width must be a multiple of 2' in fail('smpte', out, '-s', '63x32', '-t', 'nv12')
    assert 'does not match the source size' in fail(nv12, tmp_path / 'out-32x32-nv12.raw')
    assert 'destination name says NV12' in fail(nv12, tmp_path / 'out-nv12.raw', '-t', 'yuyv')
    assert '--src-stride: plane 0 stride 10 is below the minimum' in fail(
        nv12, out, '--src-stride', '10'
    )
    assert '--dst-stride: plane 0 stride 10 is below the minimum' in fail(
        nv12, out, '--dst-stride', '10'
    )
    assert 'expected 1 or 2 values' in fail(nv12, out, '--src-stride', '1,2,3')
    assert '--src-stride applies only to a raw source' in fail(
        'smpte', out, '--src-stride', '64', '-s', f'{W}x{H}', '-t', 'nv12'
    )
    assert '--params applies only to a pattern source' in fail(nv12, out, '-p', 'a=b')

    short = tmp_path / f'short-{W}x{H}-nv12.raw'
    short.write_bytes(b'\0' * 100)
    assert 'file is 100 bytes, need 3072' in fail(short, out)

    assert 'check --params' in fail('plain', out, '-s', f'{W}x{H}', '-t', 'nv12')


def test_file_named_like_a_pattern_wins(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'smpte').write_bytes(b'')
    assert 'source size unknown' in fail('smpte', 'out.raw')
    assert 'source size unknown' in fail('./smpte', 'out.raw')


def test_png_source_rejects_from(tmp_path):
    pytest.importorskip('PIL')
    png = tmp_path / f'plain-{W}x{H}.png'
    run('plain', '-p', 'color=ff0000', png)
    assert '--from does not apply' in fail(png, tmp_path / 'out.raw', '-f', 'nv12')
    assert 'does not match the PNG size' in fail(png, tmp_path / 'out.raw', '-s', '8x8')
