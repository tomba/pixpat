"""Smoke tests for the pixpat Python bindings."""

import importlib.metadata
import struct

import pixpat
import pytest


def test_supported_formats_nonempty():
    formats = pixpat.supported_formats()
    assert isinstance(formats, list)
    assert len(formats) > 0
    assert all(isinstance(f, str) for f in formats)
    assert 'XRGB8888' in formats
    assert 'NV12' in formats


def test_is_supported():
    assert pixpat.is_supported('XRGB8888')
    assert pixpat.is_supported('NV12')
    assert not pixpat.is_supported('NOT_A_REAL_FORMAT')


def test_supported_patterns():
    patterns = pixpat.supported_patterns()
    assert isinstance(patterns, list)
    assert all(isinstance(p, str) for p in patterns)
    # The default profile enables the whole catalog, in catalog order.
    assert patterns[:2] == ['kmstest', 'smpte']
    assert len(patterns) == len(set(patterns))


def test_is_pattern_supported():
    assert pixpat.is_pattern_supported('kmstest')
    assert pixpat.is_pattern_supported('smpte')
    assert not pixpat.is_pattern_supported('NOT_A_REAL_PATTERN')


def test_every_supported_pattern_draws():
    data = bytearray(64 * 32 * 4)
    buf = pixpat.Buffer([data], 'XRGB8888', 64, 32, [64 * 4])
    # Unknown keys are ignored, so one mapping satisfies every
    # pattern's required keys.
    for name in pixpat.supported_patterns():
        pixpat.draw_pattern(buf, name, params={'color': 'ff0000', 'pos': 0})


def test_build_info():
    info = pixpat.build_info()
    for key in (
        'version',
        'compiler',
        'buildtype',
        'optimization',
        'debug',
        'ndebug',
        'lto',
        'cpp_args',
        'profile',
        'cpu_family',
    ):
        assert key in info
    # pyproject.toml and meson.build each carry the version. Nothing
    # else checks that they agree.
    assert info['version'] == importlib.metadata.version('pixpat')
    assert info['compiler'].split()[0] in ('gcc', 'clang')
    assert info['ndebug'] in ('0', '1')


def test_draw_pattern_xrgb8888():
    w, h = 64, 32
    stride = w * 4
    data = bytearray(stride * h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'smpte')
    assert any(b != 0 for b in data)


def test_draw_pattern_unknown_pattern_raises():
    data = bytearray(64 * 32 * 4)
    buf = pixpat.Buffer([data], 'XRGB8888', 64, 32, [64 * 4])
    with pytest.raises(ValueError):
        pixpat.draw_pattern(buf, 'bogus')


def test_draw_pattern_unknown_format_raises():
    data = bytearray(64 * 32 * 4)
    buf = pixpat.Buffer([data], 'NOT_A_REAL_FORMAT', 64, 32, [64 * 4])
    with pytest.raises(pixpat.PixpatError):
        pixpat.draw_pattern(buf)


def test_draw_pattern_readonly_buffer_raises():
    data = bytes(64 * 32 * 4)
    buf = pixpat.Buffer([data], 'XRGB8888', 64, 32, [64 * 4])
    with pytest.raises((TypeError, BufferError)):
        pixpat.draw_pattern(buf)


def _alloc_xrgb(w, h):
    stride = w * 4
    return bytearray(stride * h), stride


def _first_pixel_bgr(data):
    # BGR888-style byte order: pixpat XRGB8888 stores B at byte 0,
    # G at byte 1, R at byte 2, X at byte 3. See
    # README "Format names and byte order".
    return data[0], data[1], data[2]


def test_draw_pattern_plain_red_str_params():
    w, h = 32, 16
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'plain', params='color=ff0000')
    b, g, r = _first_pixel_bgr(data)
    assert (b, g, r) == (0, 0, 0xFF)


def test_draw_pattern_plain_red_dict_params():
    w, h = 32, 16
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'plain', params={'color': 'ff0000'})
    b, g, r = _first_pixel_bgr(data)
    assert (b, g, r) == (0, 0, 0xFF)


def test_draw_pattern_plain_alpha_passes_through_to_argb():
    w, h = 16, 8
    stride = w * 4
    data = bytearray(stride * h)
    buf = pixpat.Buffer([data], 'ARGB8888', w, h, [stride])
    # 8-char form is alpha-first: AARRGGBB.
    pixpat.draw_pattern(buf, 'plain', params={'color': '80112233'})
    # ARGB8888 byte order (LSB-first): B, G, R, A
    assert (data[0], data[1], data[2], data[3]) == (0x33, 0x22, 0x11, 0x80)


def test_draw_pattern_plain_accepts_0x_prefix():
    w, h = 16, 8
    stride = w * 4
    data = bytearray(stride * h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'plain', params={'color': '0xff0000'})
    assert (data[0], data[1], data[2]) == (0, 0, 0xFF)


def test_draw_pattern_plain_16bpc_rgb():
    """16-bpc form: 12 hex chars, RRRRGGGGBBBB. ABGR16161616 names
    A-B-G-R MSB-first in a 64-bit word; stored little-endian, the
    bytes are R lo, R hi, G lo, G hi, B lo, B hi, A lo, A hi."""
    w, h = 4, 2
    stride = w * 8
    data = bytearray(stride * h)
    buf = pixpat.Buffer([data], 'ABGR16161616', w, h, [stride])
    pixpat.draw_pattern(buf, 'plain', params={'color': '0xfedc00000000'})
    # R=0xFEDC, G=0x0000, B=0x0000, A=0xFFFF (default opaque).
    pix = bytes(data[:8])
    assert pix == b'\xdc\xfe\x00\x00\x00\x00\xff\xff'


def test_draw_pattern_plain_16bpc_argb():
    w, h = 4, 2
    stride = w * 8
    data = bytearray(stride * h)
    buf = pixpat.Buffer([data], 'ABGR16161616', w, h, [stride])
    # 16-char form is alpha-first: AAAARRRRGGGGBBBB.
    pixpat.draw_pattern(buf, 'plain', params={'color': '0x80007f000000ffff'})
    pix = bytes(data[:8])
    # R=0x7F00, G=0x0000, B=0xFFFF, A=0x8000.
    assert pix == b'\x00\x7f\x00\x00\xff\xff\x00\x80'


def test_draw_pattern_plain_missing_color_raises():
    w, h = 32, 16
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    with pytest.raises(pixpat.PixpatError):
        pixpat.draw_pattern(buf, 'plain')
    with pytest.raises(pixpat.PixpatError):
        pixpat.draw_pattern(buf, 'plain', params='')


def test_draw_pattern_plain_malformed_color_raises():
    w, h = 32, 16
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    for bad in ('color=zzzzzz', 'color=abc', 'color=', 'color=1234567'):
        with pytest.raises(pixpat.PixpatError):
            pixpat.draw_pattern(buf, 'plain', params=bad)


def test_draw_pattern_malformed_params_string_raises():
    """Top-level params parse failure (not pattern-specific)."""
    w, h = 32, 16
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    for bad in ('foo,bar', '=ff0000', ',color=ff0000'):
        with pytest.raises(pixpat.PixpatError):
            pixpat.draw_pattern(buf, 'plain', params=bad)


def test_draw_pattern_dict_params_with_separators_rejected_by_python():
    w, h = 32, 16
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    with pytest.raises(ValueError):
        pixpat.draw_pattern(buf, 'plain', params={'color': 'ff,00,00'})
    with pytest.raises(ValueError):
        pixpat.draw_pattern(buf, 'plain', params={'col=or': 'ff0000'})


def test_draw_pattern_unknown_params_keys_ignored():
    """Patterns silently ignore keys they don't read; unknown keys
    alongside the recognised one still let the call succeed."""
    w, h = 32, 16
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'plain', params={'color': 'ff0000', 'unknown_key': '42'})
    b, g, r = _first_pixel_bgr(data)
    assert (b, g, r) == (0, 0, 0xFF)


def test_draw_pattern_params_ignored_by_kmstest():
    """Patterns that don't read params accept arbitrary params strings."""
    w, h = 32, 16
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'kmstest', params={'whatever': 'foo'})
    assert any(b != 0 for b in data)


def _xrgb_pixel_at(data, stride, x, y):
    off = y * stride + x * 4
    return data[off], data[off + 1], data[off + 2]  # B, G, R


@pytest.mark.parametrize(
    'pattern,extra',
    [
        ('hramp', {}),
        ('vramp', {}),
        ('dramp', {}),
        ('zoneplate', {}),
        ('checker', {}),
        ('checker', {'params': 'cell=1'}),
        ('checker', {'params': {'cell': '32'}}),
    ],
)
def test_draw_pattern_phase3_smoke(pattern, extra):
    w, h = 64, 32
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, pattern, **extra)
    assert any(b != 0 for b in data)


def test_draw_pattern_checker_default_cell_first_pixel_white():
    w, h = 64, 32
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'checker')
    # (0,0) is in the first cell -> white.
    assert _xrgb_pixel_at(data, stride, 0, 0) == (0xFF, 0xFF, 0xFF)
    # Default cell=8: (8,0) is the next cell horizontally -> black.
    assert _xrgb_pixel_at(data, stride, 8, 0) == (0, 0, 0)


def test_draw_pattern_checker_cell1_alternates():
    w, h = 16, 8
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'checker', params={'cell': '1'})
    p00 = _xrgb_pixel_at(data, stride, 0, 0)
    p10 = _xrgb_pixel_at(data, stride, 1, 0)
    p01 = _xrgb_pixel_at(data, stride, 0, 1)
    p11 = _xrgb_pixel_at(data, stride, 1, 1)
    assert p00 != p10
    assert p00 != p01
    assert p00 == p11  # diagonal repeats


@pytest.mark.parametrize('cell', ['0', '-1', 'oops', '1.5'])
def test_draw_pattern_checker_invalid_cell_raises(cell):
    w, h = 16, 8
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    with pytest.raises(pixpat.PixpatError):
        pixpat.draw_pattern(buf, 'checker', params={'cell': cell})


def test_draw_pattern_hramp_stripes():
    """hramp: 4 horizontal stripes (R, G, B, gray), each ramping along x.
    The right edge (x=W-1) hits 0xFF in the active channel(s)."""
    w, h = 32, 16  # h=16 → stripes at rows [0,3], [4,7], [8,11], [12,15]
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'hramp')
    assert _xrgb_pixel_at(data, stride, w - 1, 0) == (0, 0, 0xFF)  # R
    assert _xrgb_pixel_at(data, stride, w - 1, 4) == (0, 0xFF, 0)  # G
    assert _xrgb_pixel_at(data, stride, w - 1, 8) == (0xFF, 0, 0)  # B
    assert _xrgb_pixel_at(data, stride, w - 1, h - 1) == (0xFF, 0xFF, 0xFF)  # gray
    # Left edge is the 0 end of every ramp.
    for y in (0, 4, 8, 12):
        assert _xrgb_pixel_at(data, stride, 0, y) == (0, 0, 0)


def test_draw_pattern_vramp_columns():
    """vramp: 4 vertical columns (R, G, B, gray), each ramping along y."""
    w, h = 16, 32
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'vramp')
    # Bottom row hits max in the active channel(s).
    assert _xrgb_pixel_at(data, stride, 0, h - 1) == (0, 0, 0xFF)  # R
    assert _xrgb_pixel_at(data, stride, 4, h - 1) == (0, 0xFF, 0)  # G
    assert _xrgb_pixel_at(data, stride, 8, h - 1) == (0xFF, 0, 0)  # B
    assert _xrgb_pixel_at(data, stride, 12, h - 1) == (0xFF, 0xFF, 0xFF)  # gray
    # Top row is the 0 end.
    for x in (0, 4, 8, 12):
        assert _xrgb_pixel_at(data, stride, x, 0) == (0, 0, 0)
    # Within a column, luma is monotonic.
    prev = -1
    for y in range(h):
        b, g, r = _xrgb_pixel_at(data, stride, 12, y)  # gray column
        assert b == g == r
        assert b >= prev
        prev = b


def test_draw_pattern_zoneplate_center_white():
    """Even sizes don't sample exactly at the center; pick odd dimensions
    so (W//2, H//2) is the center pixel where cos(0)=1 → white."""
    w, h = 65, 33
    data, stride = _alloc_xrgb(w, h)
    buf = pixpat.Buffer([data], 'XRGB8888', w, h, [stride])
    pixpat.draw_pattern(buf, 'zoneplate')
    b, g, r = _xrgb_pixel_at(data, stride, w // 2, h // 2)
    # Center pixel: phase=0, gray ≈ 1.0.
    assert b == g == r and b >= 0xFE


def test_convert_roundtrip_xrgb8888():
    w, h = 64, 32
    src = bytearray(w * h * 4)
    mid = bytearray(w * h * 8)
    dst = bytearray(w * h * 4)
    pixpat.draw_pattern(pixpat.Buffer([src], 'XRGB8888', w, h, [w * 4]), 'smpte')
    pixpat.convert(
        pixpat.Buffer([mid], 'ABGR16161616', w, h, [w * 8]),
        pixpat.Buffer([src], 'XRGB8888', w, h, [w * 4]),
    )
    pixpat.convert(
        pixpat.Buffer([dst], 'XRGB8888', w, h, [w * 4]),
        pixpat.Buffer([mid], 'ABGR16161616', w, h, [w * 8]),
    )
    assert src == dst


def test_convert_readonly_bytes_src():
    """Source planes may be read-only (bytes); the C library only reads src."""
    w, h = 64, 32
    src_writable = bytearray(w * h * 4)
    pixpat.draw_pattern(pixpat.Buffer([src_writable], 'XRGB8888', w, h, [w * 4]), 'smpte')
    src_readonly = bytes(src_writable)
    dst = bytearray(w * h * 8)
    pixpat.convert(
        pixpat.Buffer([dst], 'ABGR16161616', w, h, [w * 8]),
        pixpat.Buffer([src_readonly], 'XRGB8888', w, h, [w * 4]),
    )
    assert any(b != 0 for b in dst)


def test_convert_dimension_mismatch_raises():
    w, h = 64, 32
    src = bytearray(w * h * 4)
    dst = bytearray((w * 2) * h * 8)
    with pytest.raises(ValueError, match='dimensions'):
        pixpat.convert(
            pixpat.Buffer([dst], 'ABGR16161616', w * 2, h, [w * 2 * 8]),
            pixpat.Buffer([src], 'XRGB8888', w, h, [w * 4]),
        )


def _xrgb_to_nv12(rec=pixpat.Rec.DEFAULT, color_range=pixpat.Range.DEFAULT, src_rec=None):
    """The smpte pattern drawn into XRGB8888 and converted to NV12.
    Returns the NV12 planes. The color spec is set on the buffers."""
    w, h = 64, 32
    src_data = bytearray(w * h * 4)
    pixpat.draw_pattern(pixpat.Buffer([src_data], 'XRGB8888', w, h, [w * 4]), 'smpte')
    src = pixpat.Buffer([src_data], 'XRGB8888', w, h, [w * 4])
    if src_rec is not None:
        src.rec = src_rec
    y = bytearray(w * h)
    uv = bytearray(w * (h // 2))
    dst = pixpat.Buffer([y, uv], 'NV12', w, h, [w, w], rec, color_range)
    pixpat.convert(dst, src)
    return bytes(y), bytes(uv)


def test_buffer_color_spec_defaults():
    buf = pixpat.Buffer([bytearray(64 * 32 * 4)], 'XRGB8888', 64, 32, [64 * 4])
    assert buf.rec is pixpat.Rec.DEFAULT
    assert buf.color_range is pixpat.Range.DEFAULT


def test_convert_default_spec_is_bt601_limited():
    """A zero-initialised buffer means the format's natural spec."""
    assert _xrgb_to_nv12() == _xrgb_to_nv12(pixpat.Rec.BT601, pixpat.Range.LIMITED)


def test_convert_spec_reaches_the_color_math():
    assert _xrgb_to_nv12(pixpat.Rec.BT709) != _xrgb_to_nv12()
    assert _xrgb_to_nv12(color_range=pixpat.Range.FULL) != _xrgb_to_nv12()


def test_convert_rec_on_rgb_buffer_ignored():
    """An RGB buffer has no matrix, so its rec is ignored."""
    assert _xrgb_to_nv12(src_rec=pixpat.Rec.BT2020) == _xrgb_to_nv12()


def test_convert_limited_range_rgb_raises():
    """pixpat models RGB in full range only."""
    w, h = 64, 32
    src = pixpat.Buffer(
        [bytearray(w * h * 4)], 'XRGB8888', w, h, [w * 4], color_range=pixpat.Range.LIMITED
    )
    dst = pixpat.Buffer([bytearray(w * h), bytearray(w * (h // 2))], 'NV12', w, h, [w, w])
    with pytest.raises(pixpat.PixpatError):
        pixpat.convert(dst, src)


def test_draw_pattern_limited_range_rgb_raises():
    w, h = 64, 32
    dst = pixpat.Buffer(
        [bytearray(w * h * 4)], 'XRGB8888', w, h, [w * 4], color_range=pixpat.Range.LIMITED
    )
    with pytest.raises(pixpat.PixpatError):
        pixpat.draw_pattern(dst, 'smpte')


def _y8_reencode(src_range, dst_range):
    """Convert a Y8 row that holds every 8-bit code to Y8 in another
    range."""
    w, h = 256, 2
    src = bytes(range(256)) * h
    dst = bytearray(w * h)
    pixpat.convert(
        pixpat.Buffer([dst], 'Y8', w, h, [w], color_range=dst_range),
        pixpat.Buffer([src], 'Y8', w, h, [w], color_range=src_range),
    )
    return list(dst[:w])


def test_convert_y8_limited_to_full_range():
    """Limited to full maps [16, 235] onto [0, 255]. Codes outside the
    limited range clamp."""
    m = _y8_reencode(pixpat.Range.LIMITED, pixpat.Range.FULL)
    assert m[16] == 0
    assert m[235] == 255
    assert m[128] == 130
    assert m[0] == 0
    assert m[255] == 255


def test_convert_y8_full_to_limited_range():
    """The other direction compresses [0, 255] into [16, 235]."""
    m = _y8_reencode(pixpat.Range.FULL, pixpat.Range.LIMITED)
    assert m[0] == 16
    assert m[255] == 235


def test_convert_yuv_reencode_roundtrip():
    """Convert from the default spec to BT.709 / full range and back.
    Both legs re-encode. The result is within one code value of the
    original."""
    w, h = 64, 32
    y = bytearray(w * h)
    uv = bytearray(w * (h // 2))
    pixpat.draw_pattern(pixpat.Buffer([y, uv], 'NV12', w, h, [w, w]), 'kmstest')
    wide = bytearray(w * h * 8)
    pixpat.convert(
        pixpat.Buffer([wide], 'AVUY16161616', w, h, [w * 8], pixpat.Rec.BT709, pixpat.Range.FULL),
        pixpat.Buffer([y, uv], 'NV12', w, h, [w, w]),
    )
    y_back = bytearray(w * h)
    uv_back = bytearray(w * (h // 2))
    pixpat.convert(
        pixpat.Buffer([y_back, uv_back], 'NV12', w, h, [w, w]),
        pixpat.Buffer([wide], 'AVUY16161616', w, h, [w * 8], pixpat.Rec.BT709, pixpat.Range.FULL),
    )
    assert all(abs(a - b) <= 1 for a, b in zip(y, y_back))
    assert all(abs(a - b) <= 1 for a, b in zip(uv, uv_back))


def test_convert_yuv_reencode_matches_two_step():
    """The composed transform agrees with a decode to 16-bit RGB
    followed by an encode. The source is 4:4:4 YUV encoded from RGB, so
    every sample is in gamut and the two-step path never clamps."""
    w, h = 64, 32
    rgb = bytearray(w * h * 4)
    pixpat.draw_pattern(pixpat.Buffer([rgb], 'XRGB8888', w, h, [w * 4]), 'kmstest')
    src = bytearray(w * h * 8)
    pixpat.convert(
        pixpat.Buffer([src], 'AVUY16161616', w, h, [w * 8]),
        pixpat.Buffer([rgb], 'XRGB8888', w, h, [w * 4]),
    )

    def yuv709_full(data):
        return pixpat.Buffer(
            [data], 'AVUY16161616', w, h, [w * 8], pixpat.Rec.BT709, pixpat.Range.FULL
        )

    direct = bytearray(w * h * 8)
    pixpat.convert(yuv709_full(direct), pixpat.Buffer([src], 'AVUY16161616', w, h, [w * 8]))

    mid = bytearray(w * h * 8)
    pixpat.convert(
        pixpat.Buffer([mid], 'ABGR16161616', w, h, [w * 8]),
        pixpat.Buffer([src], 'AVUY16161616', w, h, [w * 8]),
    )
    two_step = bytearray(w * h * 8)
    pixpat.convert(yuv709_full(two_step), pixpat.Buffer([mid], 'ABGR16161616', w, h, [w * 8]))

    n = w * h * 4
    a = struct.unpack(f'<{n}H', bytes(direct))
    b = struct.unpack(f'<{n}H', bytes(two_step))
    assert all(abs(p - q) <= 1 for p, q in zip(a, b))


def test_convert_equal_yuv_specs_stay_a_repack():
    """The same spec on both sides is a repack, whatever the spec is."""
    w, h = 64, 32
    y = bytearray(w * h)
    uv = bytearray(w * (h // 2))
    pixpat.draw_pattern(pixpat.Buffer([y, uv], 'NV12', w, h, [w, w]), 'kmstest')

    def to_yuyv(rec, color_range):
        dst = bytearray(w * h * 2)
        pixpat.convert(
            pixpat.Buffer([dst], 'YUYV', w, h, [w * 2], rec, color_range),
            pixpat.Buffer([y, uv], 'NV12', w, h, [w, w], rec, color_range),
        )
        return bytes(dst)

    assert to_yuyv(pixpat.Rec.BT709, pixpat.Range.LIMITED) == to_yuyv(
        pixpat.Rec.DEFAULT, pixpat.Range.DEFAULT
    )


def test_convert_yuv_reencode_keeps_sub_black():
    """A matrix change keeps the range, and nothing clamps to the RGB
    gamut in between, so the sub-black PLUGE steps survive. The -2%
    step is Y = 11 in 8 bits, below the limited-range black of 16. Its
    chroma is neutral, so a matrix change does not alter its Y."""
    w, h = 64, 32
    y = bytearray(w * h)
    uv = bytearray(w * (h // 2))
    src = pixpat.Buffer([y, uv], 'NV12', w, h, [w, w], pixpat.Rec.BT709, pixpat.Range.LIMITED)
    pixpat.draw_pattern(src, 'smpte')
    y_out = bytearray(w * h)
    uv_out = bytearray(w * (h // 2))
    pixpat.convert(
        pixpat.Buffer(
            [y_out, uv_out], 'NV12', w, h, [w, w], pixpat.Rec.BT601, pixpat.Range.LIMITED
        ),
        src,
    )
    # The PLUGE occupies the last band of the pattern; the three above
    # it take 7/12, 1/12 and 1/12 of the height.
    pluge = (h * 7 // 12 + 2 * (h // 12)) * w
    assert 11 in y[pluge:]
    assert y_out[pluge:] == y[pluge:]


def test_convert_yuv_reencode_thread_counts_agree():
    """Stripes are independent: the re-encode gives the same bytes at
    any worker count."""
    w, h = 64, 32
    y = bytearray(w * h)
    uv = bytearray(w * (h // 2))
    pixpat.draw_pattern(pixpat.Buffer([y, uv], 'NV12', w, h, [w, w]), 'kmstest')

    def to_bt2020_full(num_threads):
        dst = bytearray(w * h * 2)
        pixpat.convert(
            pixpat.Buffer([dst], 'YUYV', w, h, [w * 2], pixpat.Rec.BT2020, pixpat.Range.FULL),
            pixpat.Buffer([y, uv], 'NV12', w, h, [w, w]),
            num_threads=num_threads,
        )
        return bytes(dst)

    assert to_bt2020_full(1) == to_bt2020_full(3)


def _smpte_nv12(w, h, rec=pixpat.Rec.DEFAULT, color_range=pixpat.Range.DEFAULT):
    """The smpte pattern drawn into an NV12 buffer of a given spec."""
    y = bytearray(w * h)
    uv = bytearray(w * (h // 2))
    pixpat.draw_pattern(pixpat.Buffer([y, uv], 'NV12', w, h, [w, w], rec, color_range), 'smpte')
    return y, uv


def test_draw_pattern_smpte_bt709_code_values():
    """SMPTE RP 219-1 defines the bars in BT.709 / limited range, and
    the pattern carries that spec. A destination with that spec
    receives the 12-bit code values of the spec. An 8-bit sink stores
    value >> 4."""
    w, h = 64, 32
    y, uv = _smpte_nv12(w, h, pixpat.Rec.BT709, pixpat.Range.LIMITED)
    # 75% white bar: Y = 2884, neutral chroma.
    assert y[5 * w + 10] == 180
    assert (uv[2 * w + 10], uv[2 * w + 11]) == (128, 128)
    # 40% gray margin at the left edge: Y = 1658.
    assert y[0] == 103
    # PLUGE -2% step in the bottom band: Y = 186.
    assert y[24 * w + 38] == 11


def test_draw_pattern_smpte_reencodes_to_the_destination_spec():
    """The default NV12 spec is BT.601 / limited range, so the bars
    are re-encoded from BT.709. The reference re-encodes the stored
    8-bit frame, not the 12-bit values of the pattern. Its 4:2:0 chroma
    is averaged across the bar edges before the matrix mixes it into Y,
    so the columns next to an edge differ by up to four code values."""
    w, h = 64, 32
    y, uv = _smpte_nv12(w, h)
    y709, uv709 = _smpte_nv12(w, h, pixpat.Rec.BT709, pixpat.Range.LIMITED)
    y601 = bytearray(w * h)
    uv601 = bytearray(w * (h // 2))
    pixpat.convert(
        pixpat.Buffer([y601, uv601], 'NV12', w, h, [w, w], pixpat.Rec.BT601, pixpat.Range.LIMITED),
        pixpat.Buffer([y709, uv709], 'NV12', w, h, [w, w], pixpat.Rec.BT709, pixpat.Range.LIMITED),
    )
    assert all(abs(a - b) <= 4 for a, b in zip(y, y601))
    assert all(abs(a - b) <= 1 for a, b in zip(uv, uv601))
    # The BT.709 values themselves are up to 21 code values away.
    assert y != y709


def test_draw_pattern_smpte_pluge_survives_the_reencode():
    """The -2% PLUGE step sits at Y = 11, below the limited-range
    black of 16. Its chroma is neutral and the range does not change,
    so the re-encode into the default destination keeps it at 11."""
    w, h = 64, 32
    y, _ = _smpte_nv12(w, h)
    assert y[24 * w + 38] == 11


def test_draw_pattern_smpte_rgb_destination_decodes_from_bt709():
    """An RGB destination has no spec, so the decode uses the
    pattern's spec."""
    w, h = 64, 32
    stride = w * 3
    bgr = bytearray(stride * h)
    pixpat.draw_pattern(pixpat.Buffer([bgr], 'BGR888', w, h, [stride]), 'smpte')

    wide = bytearray(w * h * 8)
    yuv709 = pixpat.Buffer(
        [wide], 'AVUY16161616', w, h, [w * 8], pixpat.Rec.BT709, pixpat.Range.LIMITED
    )
    pixpat.draw_pattern(yuv709, 'smpte')
    ref = bytearray(stride * h)
    pixpat.convert(pixpat.Buffer([ref], 'BGR888', w, h, [stride]), yuv709)
    assert all(abs(a - b) <= 1 for a, b in zip(bgr, ref))

    # 75% yellow bar. BGR888 holds B at the highest address, so the
    # bytes run R, G, B. The BT.601 decode gives (188, 204, 6).
    i = 5 * stride + 18 * 3
    assert all(abs(a - b) <= 2 for a, b in zip(bgr[i : i + 3], (190, 191, 0)))


def test_draw_pattern_rgb_native_pattern_takes_the_destination_spec():
    """kmstest emits RGB, and the destination's spec encodes it."""
    w, h = 64, 32

    def kmstest_nv12(rec, color_range):
        y = bytearray(w * h)
        uv = bytearray(w * (h // 2))
        pixpat.draw_pattern(
            pixpat.Buffer([y, uv], 'NV12', w, h, [w, w], rec, color_range), 'kmstest'
        )
        return bytes(y), bytes(uv)

    default = kmstest_nv12(pixpat.Rec.DEFAULT, pixpat.Range.DEFAULT)
    assert default == kmstest_nv12(pixpat.Rec.BT601, pixpat.Range.LIMITED)
    assert default != kmstest_nv12(pixpat.Rec.BT709, pixpat.Range.LIMITED)


@pytest.mark.parametrize('field', ['rec', 'color_range'])
def test_draw_pattern_out_of_range_spec_raises(field):
    w, h = 64, 32
    dst = pixpat.Buffer([bytearray(w * h * 4)], 'XRGB8888', w, h, [w * 4])
    setattr(dst, field, 9)
    with pytest.raises(pixpat.PixpatError):
        pixpat.draw_pattern(dst, 'smpte')


def test_draw_pattern_nv12_semi_planar():
    """Semi-planar NV12: separate Y and interleaved-UV planes."""
    w, h = 64, 32
    y = bytearray(w * h)
    uv = bytearray(w * (h // 2))
    pixpat.draw_pattern(pixpat.Buffer([y, uv], 'NV12', w, h, [w, w]), 'smpte')
    assert any(b != 0 for b in y)
    assert any(b != 0 for b in uv)


def test_draw_pattern_yuv420_three_planes():
    """Fully planar YUV420: Y, U and V all at separate plane pointers."""
    w, h = 64, 32
    yp = bytearray(w * h)
    up = bytearray((w // 2) * (h // 2))
    vp = bytearray((w // 2) * (h // 2))
    pixpat.draw_pattern(
        pixpat.Buffer([yp, up, vp], 'YUV420', w, h, [w, w // 2, w // 2]),
        'smpte',
    )
    assert any(b != 0 for b in yp)
    assert any(b != 0 for b in up)
    assert any(b != 0 for b in vp)


def test_convert_xrgb_to_nv12_writes_both_planes():
    """Convert into a multi-plane destination must populate every plane."""
    w, h = 64, 32
    src = bytearray(w * h * 4)
    pixpat.draw_pattern(pixpat.Buffer([src], 'XRGB8888', w, h, [w * 4]), 'smpte')
    y = bytearray(w * h)
    uv = bytearray(w * (h // 2))
    pixpat.convert(
        pixpat.Buffer([y, uv], 'NV12', w, h, [w, w]),
        pixpat.Buffer([src], 'XRGB8888', w, h, [w * 4]),
    )
    assert any(b != 0 for b in y)
    assert any(b != 0 for b in uv)


def test_convert_yuv420_src_three_planes():
    """Planar YUV is a supported convert source — the C library reads
    all three plane pointers, so make sure the binding wires them up."""
    w, h = 64, 32
    yp = bytearray(w * h)
    up = bytearray((w // 2) * (h // 2))
    vp = bytearray((w // 2) * (h // 2))
    pixpat.draw_pattern(
        pixpat.Buffer([yp, up, vp], 'YUV420', w, h, [w, w // 2, w // 2]),
        'smpte',
    )
    dst = bytearray(w * h * 4)
    pixpat.convert(
        pixpat.Buffer([dst], 'XRGB8888', w, h, [w * 4]),
        pixpat.Buffer([yp, up, vp], 'YUV420', w, h, [w, w // 2, w // 2]),
    )
    assert any(b != 0 for b in dst)


def test_convert_bayer_src():
    """Bayer formats are supported as a convert source (decoded by a
    3x3 bilinear demosaic per the public header docstring)."""
    w, h = 64, 32
    src = bytearray(w * h)
    pixpat.draw_pattern(pixpat.Buffer([src], 'SRGGB8', w, h, [w]), 'smpte')
    dst = bytearray(w * h * 4)
    pixpat.convert(
        pixpat.Buffer([dst], 'XRGB8888', w, h, [w * 4]),
        pixpat.Buffer([src], 'SRGGB8', w, h, [w]),
    )
    assert any(b != 0 for b in dst)


# MIPI CSI-2 RAW10: 4 samples in 5 bytes. Bytes 0..3 carry bits 9:2 of
# samples 0..3; byte 4 carries the two low bits of each sample, sample 0
# in bits 1:0 up to sample 3 in bits 7:6. Byte 4 below is 0b11100100, so
# the low bits are 0, 1, 2, 3 in sample order.
CSI2_RAW10_BYTES = bytes([0x10, 0x20, 0x30, 0x40, 0xE4])
CSI2_RAW10_SAMPLES = [0x040, 0x081, 0x0C2, 0x103]

# MIPI CSI-2 RAW12: 2 samples in 3 bytes. Bytes 0..1 carry bits 11:4 of
# samples 0..1; byte 2 carries the four low bits of each sample, sample 0
# in bits 3:0 and sample 1 in bits 7:4.
CSI2_RAW12_BYTES = bytes([0x10, 0x20, 0x21, 0x30, 0x40, 0x43])
CSI2_RAW12_SAMPLES = [0x101, 0x202, 0x303, 0x404]


@pytest.mark.parametrize(
    'packed, unpacked, packed_bytes, samples',
    [
        ('SRGGB10P', 'SRGGB10', CSI2_RAW10_BYTES, CSI2_RAW10_SAMPLES),
        ('SGBRG10P', 'SGBRG10', CSI2_RAW10_BYTES, CSI2_RAW10_SAMPLES),
        ('Y10P', 'Y10', CSI2_RAW10_BYTES, CSI2_RAW10_SAMPLES),
        ('SRGGB12P', 'SRGGB12', CSI2_RAW12_BYTES, CSI2_RAW12_SAMPLES),
        ('SGBRG12P', 'SGBRG12', CSI2_RAW12_BYTES, CSI2_RAW12_SAMPLES),
        ('Y12P', 'Y12', CSI2_RAW12_BYTES, CSI2_RAW12_SAMPLES),
    ],
)
def test_convert_csi2_packed_reference_bytes(packed, unpacked, packed_bytes, samples):
    """The CSI-2 packed formats must match the MIPI byte layout in both
    directions, not only round-trip through pixpat. Two rows cover both
    row parities of the Bayer sink."""
    w, h = len(samples), 2
    packed_stride = len(packed_bytes)
    unpacked_stride = w * 2
    unpacked_bytes = struct.pack(f'<{w}H', *samples)

    dst = bytearray(unpacked_stride * h)
    pixpat.convert(
        pixpat.Buffer([dst], unpacked, w, h, [unpacked_stride]),
        pixpat.Buffer([packed_bytes * h], packed, w, h, [packed_stride]),
    )
    assert dst == unpacked_bytes * h

    dst = bytearray(packed_stride * h)
    pixpat.convert(
        pixpat.Buffer([dst], packed, w, h, [packed_stride]),
        pixpat.Buffer([unpacked_bytes * h], unpacked, w, h, [unpacked_stride]),
    )
    assert dst == packed_bytes * h


@pytest.mark.parametrize(
    'unpacked, packed',
    [
        ('SRGGB10', 'SRGGB10P'),
        ('SRGGB12', 'SRGGB12P'),
        ('Y10', 'Y10P'),
        ('Y12', 'Y12P'),
    ],
)
def test_convert_csi2_packed_reads_like_unpacked(unpacked, packed):
    """A packed source must decode to the same pixels as the unpacked
    format holding the same samples, in 8-bit and 16-bit outputs alike."""
    w, h = 64, 32
    src = bytearray(w * h * 2)
    pixpat.draw_pattern(pixpat.Buffer([src], unpacked, w, h, [w * 2]), 'zoneplate')
    pstride = w // 4 * 5 if packed.endswith('10P') else w // 2 * 3
    psrc = bytearray(pstride * h)
    pixpat.convert(
        pixpat.Buffer([psrc], packed, w, h, [pstride]),
        pixpat.Buffer([src], unpacked, w, h, [w * 2]),
    )
    for out, bpp in [('XRGB8888', 4), ('YUYV', 2), ('AVUY16161616', 8)]:
        from_unpacked = bytearray(w * h * bpp)
        from_packed = bytearray(w * h * bpp)
        pixpat.convert(
            pixpat.Buffer([from_unpacked], out, w, h, [w * bpp]),
            pixpat.Buffer([src], unpacked, w, h, [w * 2]),
        )
        pixpat.convert(
            pixpat.Buffer([from_packed], out, w, h, [w * bpp]),
            pixpat.Buffer([psrc], packed, w, h, [pstride]),
        )
        assert from_unpacked == from_packed, out


def test_convert_roundtrip_yuyv():
    """YUYV (packed 4:2:2) — chroma is averaged on write and replicated on
    read, so the second leg must not change the buffer."""
    w, h = 64, 32
    src = bytearray(w * h * 2)
    mid = bytearray(w * h * 8)
    dst = bytearray(w * h * 2)
    pixpat.draw_pattern(pixpat.Buffer([src], 'YUYV', w, h, [w * 2]), 'smpte')
    pixpat.convert(
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
        pixpat.Buffer([src], 'YUYV', w, h, [w * 2]),
    )
    pixpat.convert(
        pixpat.Buffer([dst], 'YUYV', w, h, [w * 2]),
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
    )
    assert src == dst


def test_convert_roundtrip_y8():
    """Y8 grayscale — chroma is discarded on write and synthesized on read,
    Y values themselves should roundtrip exactly."""
    w, h = 64, 32
    src = bytearray(w * h)
    mid = bytearray(w * h * 8)
    dst = bytearray(w * h)
    pixpat.draw_pattern(pixpat.Buffer([src], 'Y8', w, h, [w]), 'smpte')
    pixpat.convert(
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
        pixpat.Buffer([src], 'Y8', w, h, [w]),
    )
    pixpat.convert(
        pixpat.Buffer([dst], 'Y8', w, h, [w]),
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
    )
    assert src == dst


def test_convert_roundtrip_nv12():
    """NV12 semi-planar 4:2:0 — chroma averaged into a 2x2 block on write,
    replicated on read; second leg is a no-op."""
    w, h = 64, 32
    y_src = bytearray(w * h)
    uv_src = bytearray(w * (h // 2))
    mid = bytearray(w * h * 8)
    y_dst = bytearray(w * h)
    uv_dst = bytearray(w * (h // 2))
    pixpat.draw_pattern(pixpat.Buffer([y_src, uv_src], 'NV12', w, h, [w, w]), 'smpte')
    pixpat.convert(
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
        pixpat.Buffer([y_src, uv_src], 'NV12', w, h, [w, w]),
    )
    pixpat.convert(
        pixpat.Buffer([y_dst, uv_dst], 'NV12', w, h, [w, w]),
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
    )
    assert y_src == y_dst
    assert uv_src == uv_dst


def test_convert_roundtrip_xv15():
    """P030 semi-planar 4:2:0, 10 bits packed 3-per-32-bit. Width and height
    chosen so the Y plane fits 3 samples per word and chroma is on a 2x2 grid."""
    w, h = 96, 32  # multiples of 3 (Y group) and 2 (v_sub)
    y_words = (w // 3) * h
    uv_words = (w // 3 // 2) * (h // 2)
    y_src = bytearray(y_words * 4)
    uv_src = bytearray(uv_words * 8)
    mid = bytearray(w * h * 8)
    y_dst = bytearray(y_words * 4)
    uv_dst = bytearray(uv_words * 8)
    pixpat.draw_pattern(
        pixpat.Buffer([y_src, uv_src], 'P030', w, h, [(w // 3) * 4, (w // 3 // 2) * 8]),
        'smpte',
    )
    pixpat.convert(
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
        pixpat.Buffer([y_src, uv_src], 'P030', w, h, [(w // 3) * 4, (w // 3 // 2) * 8]),
    )
    pixpat.convert(
        pixpat.Buffer([y_dst, uv_dst], 'P030', w, h, [(w // 3) * 4, (w // 3 // 2) * 8]),
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
    )
    assert y_src == y_dst
    assert uv_src == uv_dst


def test_convert_roundtrip_x403():
    """T430 fully-planar 4:4:4 with 3-samples-per-32-bit packing on each
    plane; no chroma subsampling so first leg is already lossless."""
    w, h = 96, 32  # width must be a multiple of 3
    plane_words = (w // 3) * h
    y_src = bytearray(plane_words * 4)
    cb_src = bytearray(plane_words * 4)
    cr_src = bytearray(plane_words * 4)
    mid = bytearray(w * h * 8)
    y_dst = bytearray(plane_words * 4)
    cb_dst = bytearray(plane_words * 4)
    cr_dst = bytearray(plane_words * 4)
    strides = [(w // 3) * 4] * 3
    pixpat.draw_pattern(
        pixpat.Buffer([y_src, cb_src, cr_src], 'T430', w, h, strides),
        'smpte',
    )
    pixpat.convert(
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
        pixpat.Buffer([y_src, cb_src, cr_src], 'T430', w, h, strides),
    )
    pixpat.convert(
        pixpat.Buffer([y_dst, cb_dst, cr_dst], 'T430', w, h, strides),
        pixpat.Buffer([mid], 'AVUY16161616', w, h, [w * 8]),
    )
    assert y_src == y_dst
    assert cb_src == cb_dst
    assert cr_src == cr_dst


def test_strides_length_mismatch_multi_plane_raises():
    """Strides count must match planes count — caught in Python before C."""
    w, h = 64, 32
    y = bytearray(w * h)
    uv = bytearray(w * (h // 2))
    with pytest.raises(ValueError, match='strides'):
        pixpat.draw_pattern(
            pixpat.Buffer([y, uv], 'NV12', w, h, [w]),  # 1 stride, 2 planes
            'smpte',
        )
