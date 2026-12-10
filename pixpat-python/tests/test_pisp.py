"""Raspberry Pi PiSP compressed raw (PISP_COMP1_* / PISP_COMP2_*).

The reference vectors and the reference decoder below are derived from
the format description in the kernel documentation
(pixfmt-srggb8-pisp-comp.rst), independently of the C++ in
pixpat-native/src/io/pisp.h.
"""

import itertools
import random
import struct

import pixpat
import pytest

BAYER = ['RGGB', 'GRBG', 'GBRG', 'BGGR']


def delta_word(qmode, mid, delta, f0, f3):
    """A COMP1 word in quantization mode 0..2: fields of 2, 9, 7, 7, 7
    bits, LS first."""
    return qmode | mid << 2 | delta << 11 | f0 << 18 | f3 << 25


def escape_word(q):
    """A COMP1 word in quantization mode 3: two 15-bit pair fields."""
    lo = 2816 * (q[0] >> 4) + 16 * q[1] + (q[0] & 15)
    hi = 2816 * (q[2] >> 4) + 16 * q[3] + (q[2] & 15)
    return 3 | lo << 2 | hi << 17


# (word, the four 16-bit samples it holds). Each set of samples is
# picked so that no lower quantization mode can hold it.
COMP1_VECTORS = {
    # Mode 0, levels of 16: a flat field, q = 10.
    'flat': (delta_word(0, 10, 64, 10, 10), [160, 160, 160, 160]),
    # Mode 0 above level 320, where the step doubles: q = 330, 340, 335, 350.
    'mode0-coarse': (delta_word(0, 335, 59, 54, 79), [5440, 5760, 5600, 6080]),
    # Mode 1, levels of 64: q = 130, 180, 150, 200.
    'mode1': (delta_word(1, 150, 34, 14, 114), [8320, 11520, 9600, 12800]),
    # Mode 2, levels of 128, below the top range: q = 300, 350, 330, 390.
    'mode2': (delta_word(2, 330, 44, 14, 124), [38400, 44800, 42240, 49920]),
    # Mode 2 with both middle samples >= 384 and q1 >= 448:
    # q = 500, 510, 400, 390.
    'mode2-top': (delta_word(2, 510, 16, 116, 54), [64000, 65280, 51200, 49920]),
    # Mode 3: q = 0, 175, 0, 175. Level 175 saturates.
    'escape-extremes': (escape_word([0, 175, 0, 175]), [0, 65535, 0, 65535]),
    # Mode 3 on both sides of level 94, where the step doubles:
    # q = 20, 100, 94, 3.
    'escape': (escape_word([20, 100, 94, 3]), [5120, 27136, 24064, 768]),
}


def interleave(even, odd):
    """Samples of a block of 8 pixels from its even and odd halves."""
    return [v for pair in zip(even, odd) for v in pair]


@pytest.mark.parametrize('even', COMP1_VECTORS)
@pytest.mark.parametrize('odd', ['flat', 'mode2-top', 'escape'])
@pytest.mark.parametrize(
    'packed, unpacked',
    [
        ('MONO_PISP_COMP1', 'Y16'),
        ('RGGB_PISP_COMP1', 'SRGGB16'),
        ('GBRG_PISP_COMP1', 'SGBRG16'),
    ],
)
def test_comp1_reference_words(packed, unpacked, even, odd):
    """Both directions against words built from the documented fields.
    The even pixels' word comes first. Two rows cover both row parities
    of the Bayer sink."""
    even_word, even_samples = COMP1_VECTORS[even]
    odd_word, odd_samples = COMP1_VECTORS[odd]
    w, h = 8, 2
    packed_bytes = struct.pack('<2I', even_word, odd_word)
    unpacked_bytes = struct.pack('<8H', *interleave(even_samples, odd_samples))

    dst = bytearray(w * 2 * h)
    pixpat.convert(
        pixpat.Buffer([dst], unpacked, w, h, [w * 2]),
        pixpat.Buffer([packed_bytes * h], packed, w, h, [w]),
    )
    assert dst == unpacked_bytes * h

    dst = bytearray(w * h)
    pixpat.convert(
        pixpat.Buffer([dst], packed, w, h, [w]),
        pixpat.Buffer([unpacked_bytes * h], unpacked, w, h, [w * 2]),
    )
    assert dst == packed_bytes * h


def ref_decode_word(word):
    """The four samples of a COMP1 word, as the kernel documentation
    describes them."""
    qmode = word & 3
    if qmode == 3:
        q = []
        for field in ((word >> 2) & 0x7FFF, word >> 17):
            hi, rem = divmod(field, 2816)
            q += [hi * 16 + rem % 16, rem // 16]
        levels = [256 * v if v <= 94 else 512 * v - 24064 for v in q]
        return [min(v, 65535) for v in levels]

    mid = (word >> 2) & 0x1FF
    delta = (word >> 11) & 0x7F
    f0 = (word >> 18) & 0x7F
    f3 = word >> 25
    if qmode == 2 and mid >= 384:
        q1, q2 = mid, 384 + delta
    elif delta >= 64:
        q1, q2 = mid, mid + delta - 64
    else:
        q1, q2 = mid + 64 - delta, mid

    def outer(field, inner):
        if qmode == 2 and inner >= 448:
            return field + 384
        return field + max(0, inner - 64)

    q = [outer(f0, q1), q1, q2, outer(f3, q2)]
    if qmode == 0:
        levels = [16 * v if v <= 320 else 32 * v - 5120 for v in q]
    else:
        levels = [(64 if qmode == 1 else 128) * v for v in q]
    return [min(v, 65535) for v in levels]


def comp1_to_y16(data, w, h):
    dst = bytearray(w * 2 * h)
    pixpat.convert(
        pixpat.Buffer([dst], 'Y16', w, h, [w * 2]),
        pixpat.Buffer([data], 'PISP_COMP1_MONO', w, h, [w]),
    )
    return dst


def y16_to_comp1(data, w, h):
    dst = bytearray(w * h)
    pixpat.convert(
        pixpat.Buffer([dst], 'PISP_COMP1_MONO', w, h, [w]),
        pixpat.Buffer([data], 'Y16', w, h, [w * 2]),
    )
    return dst


def test_comp1_decodes_any_word():
    """Random words, valid or not, decode as the reference decoder says.
    Whatever decodes without saturating is on the levels of its
    quantization mode, so encoding it again must reproduce the samples."""
    rng = random.Random(1)
    w, h = 64, 512
    data = rng.randbytes(w * h)
    decoded = comp1_to_y16(data, w, h)

    words = struct.unpack(f'<{w * h // 4}I', data)
    samples = struct.unpack(f'<{w * h}H', decoded)
    recoded = struct.unpack(f'<{w * h}H', comp1_to_y16(y16_to_comp1(decoded, w, h), w, h))
    for i in range(0, len(words), 2):
        expected = interleave(ref_decode_word(words[i]), ref_decode_word(words[i + 1]))
        assert list(samples[i * 4 : i * 4 + 8]) == expected, f'words {i}, {i + 1}'
        for half in (0, 1):
            got = samples[i * 4 + half : i * 4 + 8 : 2]
            if 65535 not in got:
                assert recoded[i * 4 + half : i * 4 + 8 : 2] == got, f'word {i + half}'


def test_comp1_error_bound():
    """The escape mode limits the error of any sample to 256. Smooth
    data fits the delta fields and does much better."""
    rng = random.Random(2)
    w, h = 64, 512

    noise = struct.pack(f'<{w * h}H', *(rng.randrange(65536) for _ in range(w * h)))
    out = struct.unpack(f'<{w * h}H', comp1_to_y16(y16_to_comp1(noise, w, h), w, h))
    src = struct.unpack(f'<{w * h}H', noise)
    assert max(abs(a - b) for a, b in zip(src, out)) <= 256

    # A 10-bit-like ramp over the low quarter of the range, with a few
    # LSBs of noise: mode 0 and 1 territory.
    smooth = [(x * 16384 // w) + rng.randrange(64) for _ in range(h) for x in range(w)]
    data = struct.pack(f'<{w * h}H', *smooth)
    out = struct.unpack(f'<{w * h}H', comp1_to_y16(y16_to_comp1(data, w, h), w, h))
    assert max(abs(a - b) for a, b in zip(smooth, out)) <= 32


# The companding curve of COMP2: (16-bit value, 8-bit code) corners,
# linear in between.
COMP2_CORNERS = [
    (0, 0),
    (256, 16),
    (512, 24),
    (2048, 48),
    (8192, 96),
    (32768, 192),
    (65024, 255),
]


def ref_expand(code):
    for (v0, c0), (v1, c1) in itertools.pairwise(COMP2_CORNERS):
        if code <= c1:
            return v0 + (code - c0) * (v1 - v0) // (c1 - c0)
    raise AssertionError(code)


@pytest.mark.parametrize(
    'packed, unpacked',
    [
        ('PISP_COMP2_MONO', 'Y16'),
        ('PISP_COMP2_RGGB', 'SRGGB16'),
        ('PISP_COMP2_GBRG', 'SGBRG16'),
    ],
)
def test_comp2_companding_curve(packed, unpacked):
    """Every code expands to its point on the documented curve, and
    every 16-bit value compands to the nearest code."""
    w, h = 256, 2
    codes = bytes(range(256)) * h
    dst = bytearray(w * 2 * h)
    pixpat.convert(
        pixpat.Buffer([dst], unpacked, w, h, [w * 2]),
        pixpat.Buffer([codes], packed, w, h, [w]),
    )
    levels = [ref_expand(c) for c in range(256)]
    assert list(struct.unpack(f'<{w * h}H', dst)) == levels * h

    w, h = 256, 256
    values = struct.pack(f'<{w * h}H', *range(65536))
    dst = bytearray(w * h)
    pixpat.convert(
        pixpat.Buffer([dst], packed, w, h, [w]),
        pixpat.Buffer([values], unpacked, w, h, [w * 2]),
    )
    for v, code in enumerate(dst):
        nearest = min(abs(v - level) for level in levels)
        assert abs(v - levels[code]) == nearest, v


@pytest.mark.parametrize('comp', [1, 2])
@pytest.mark.parametrize('phase', BAYER)
def test_bayer_phases_match_unpacked(comp, phase):
    """Samples that the format holds exactly must demosaic like the
    same samples in the unpacked 16-bit format of that phase."""
    w, h = 64, 32
    packed, unpacked = f'PISP_COMP{comp}_{phase}', f'S{phase}16'
    drawn = bytearray(w * h)
    pixpat.draw_pattern(pixpat.Buffer([drawn], packed, w, h, [w]), 'smpte')
    samples = bytearray(w * 2 * h)
    pixpat.convert(
        pixpat.Buffer([samples], unpacked, w, h, [w * 2]),
        pixpat.Buffer([drawn], packed, w, h, [w]),
    )
    # The pattern lands in the phase's own colour sites: drawing into
    # the unpacked format and compressing that gives the same bytes.
    direct = bytearray(w * 2 * h)
    pixpat.draw_pattern(pixpat.Buffer([direct], unpacked, w, h, [w * 2]), 'smpte')
    compressed = bytearray(w * h)
    pixpat.convert(
        pixpat.Buffer([compressed], packed, w, h, [w]),
        pixpat.Buffer([direct], unpacked, w, h, [w * 2]),
    )
    assert compressed == drawn

    outputs = [
        ('XRGB8888', [w * h * 4], [w * 4]),
        ('NV12', [w * h, w * h // 2], [w, w]),
        ('ABGR16161616', [w * h * 8], [w * 8]),
    ]
    for out, sizes, strides in outputs:
        from_packed = [bytearray(n) for n in sizes]
        from_unpacked = [bytearray(n) for n in sizes]
        pixpat.convert(
            pixpat.Buffer(from_packed, out, w, h, strides),
            pixpat.Buffer([drawn], packed, w, h, [w]),
        )
        pixpat.convert(
            pixpat.Buffer(from_unpacked, out, w, h, strides),
            pixpat.Buffer([samples], unpacked, w, h, [w * 2]),
        )
        assert from_packed == from_unpacked, out


@pytest.mark.parametrize('comp', [1, 2])
def test_source_width_need_not_fill_a_block(comp):
    """A row is padded to whole blocks in memory, but the image may end
    inside one when the format is read."""
    w, h, stride = 12, 2, 16
    src = bytearray(stride * h)
    pixpat.draw_pattern(pixpat.Buffer([src], f'PISP_COMP{comp}_MONO', stride, h, [stride]), 'hramp')
    full = bytearray(stride * 2 * h)
    pixpat.convert(
        pixpat.Buffer([full], 'Y16', stride, h, [stride * 2]),
        pixpat.Buffer([src], f'PISP_COMP{comp}_MONO', stride, h, [stride]),
    )
    part = bytearray(w * 2 * h)
    pixpat.convert(
        pixpat.Buffer([part], 'Y16', w, h, [w * 2]),
        pixpat.Buffer([src], f'PISP_COMP{comp}_MONO', w, h, [stride]),
    )
    for y in range(h):
        assert part[y * w * 2 : (y + 1) * w * 2] == full[y * stride * 2 :][: w * 2]


@pytest.mark.parametrize('fmt', ['RGGB_PISP_COMP1', 'PISP_COMP2_BGGR', 'PISP_COMP1_MONO'])
def test_destination_width_must_fill_blocks(fmt):
    w, h = 12, 2
    with pytest.raises(pixpat.PixpatError):
        pixpat.draw_pattern(pixpat.Buffer([bytearray(16 * h)], fmt, w, h, [16]), 'smpte')
