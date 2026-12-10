#pragma once

// Raspberry Pi PiSP compressed raw (V4L2_PIX_FMT_PISP_COMP1_* and
// _COMP2_*): fixed rate, 8 bits per pixel, each block of 8 horizontally
// adjacent pixels coded in 8 bytes. Written from the format description
// in the kernel documentation (userspace-api/media/v4l/
// pixfmt-srggb8-pisp-comp.rst) and the PiSP specification, section 4.
//
// The samples are 16-bit values justified to the MS bits, which is the
// normalized pivot as it is. FSD below is 65536. The black-level offset
// the hardware can subtract is signalled out of band and is not
// modelled: samples are coded as they are.
//
// COMP1 (compression mode 1) splits the block into its even and odd
// pixels, 4 samples each, and codes each half in a 32-bit little-endian
// word, the even half first. Bits 1:0 of a word are its quantization
// mode. Each sample is rounded to the nearest level:
//
//   mode 0: 16 * q up to q = 320, then 32 * q - 5120
//   mode 1: 64 * q
//   mode 2: 128 * q, q <= 511
//   mode 3: 256 * q up to q = 94, then 512 * q - 24064, q <= 175
//           (level 175 is FSD and saturates)
//
// Modes 0..2 pack four fields above the mode bits, LS first:
//
//   9 bits  min(q1, q2); or q1, in mode 2 with q1 and q2 both >= 384
//   7 bits  q2 - q1 + 64; or q2 - 384 in that same case
//   7 bits  q0 - max(0, q1 - 64); or q0 - 384, in mode 2 with q1 >= 448
//   7 bits  q3, coded against q2 the same way
//
// The encoder takes the lowest mode whose fields all fit. Mode 3 is the
// escape that always fits: two 15-bit fields, one per sample pair
// (a, b) = (q0, q1) and (q2, q3), each 2816 * (a >> 4) + 16 * b +
// (a & 15).
//
// COMP2 (compression mode 2) is plain companding, one byte per sample:
// linear interpolation between (0,0), (256,16), (512,24), (2048,48),
// (8192,96), (32768,192) and (65024,255), so the six chords have steps
// of 16, 32, 64, 128, 256 and 512. The documents do not say how a value
// between two codes rounds; this rounds to the nearest code, as COMP1
// does.
//
// PispComp1Codec and PispComp2Codec are sample codecs (io/codec.h).

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pixpat
{

namespace detail::pisp
{

constexpr uint32_t quantize(unsigned qmode, uint32_t v) noexcept
{
	switch (qmode) {
	case 0:
		return v < 5120 ? (v + 8) >> 4 : 320 + ((v - 5104) >> 5);
	case 1:
		return (v + 32) >> 6;
	case 2:
		return std::min((v + 64) >> 7, uint32_t(511));
	default:
		return v < 24064 ? (v + 128) >> 8 : 94 + ((v - 23808) >> 9);
	}
}

// A corrupt word can carry levels past FSD; they saturate too.
constexpr uint16_t dequantize(unsigned qmode, uint32_t q) noexcept
{
	uint32_t v = 0;
	switch (qmode) {
	case 0:
		v = q <= 320 ? q * 16 : q * 32 - 5120;
		break;
	case 1:
		v = q * 64;
		break;
	case 2:
		v = q * 128;
		break;
	default:
		v = q <= 94 ? q * 256 : q * 512 - 24064;
		break;
	}
	return uint16_t(std::min(v, uint32_t(0xFFFF)));
}

// The level an outer sample is coded against, from its inner neighbour.
constexpr int32_t outer_base(unsigned qmode, int32_t inner) noexcept
{
	if (qmode == 2 && inner >= 448)
		return 384;
	return std::max(int32_t(0), inner - 64);
}

// Code four samples in quantization mode 0, 1 or 2. Returns false if a
// field does not fit.
constexpr bool encode_delta(unsigned qmode, const std::array<uint16_t, 4>& v,
                            uint32_t& word) noexcept
{
	int32_t q[4] = {};
	for (size_t i = 0; i < 4; ++i)
		q[i] = int32_t(quantize(qmode, v[i]));

	int32_t mid = 0, delta = 0;
	if (qmode == 2 && q[1] >= 384 && q[2] >= 384) {
		mid = q[1];
		delta = q[2] - 384;
	} else {
		mid = std::min(q[1], q[2]);
		delta = q[2] - q[1] + 64;
		if (mid > 511 || delta < 0 || delta > 127)
			return false;
	}

	const int32_t f0 = q[0] - outer_base(qmode, q[1]);
	const int32_t f3 = q[3] - outer_base(qmode, q[2]);
	if (f0 < 0 || f0 > 127 || f3 < 0 || f3 > 127)
		return false;

	word = qmode | uint32_t(mid) << 2 | uint32_t(delta) << 11
	        | uint32_t(f0) << 18 | uint32_t(f3) << 25;
	return true;
}

constexpr uint32_t encode_word(const std::array<uint16_t, 4>& v) noexcept
{
	uint32_t word = 0;
	for (unsigned qmode = 0; qmode < 3; ++qmode)
		if (encode_delta(qmode, v, word))
			return word;

	uint32_t q[4] = {};
	for (size_t i = 0; i < 4; ++i)
		q[i] = quantize(3, v[i]);
	const uint32_t lo = 2816 * (q[0] >> 4) + 16 * q[1] + (q[0] & 15);
	const uint32_t hi = 2816 * (q[2] >> 4) + 16 * q[3] + (q[2] & 15);
	return 3 | lo << 2 | hi << 17;
}

constexpr std::array<uint16_t, 4> decode_word(uint32_t word) noexcept
{
	const unsigned qmode = word & 3;
	uint32_t q[4] = {};

	if (qmode == 3) {
		const uint32_t lo = (word >> 2) & 0x7FFF;
		const uint32_t hi = word >> 17;
		q[0] = (lo / 2816) * 16 + (lo % 2816) % 16;
		q[1] = (lo % 2816) / 16;
		q[2] = (hi / 2816) * 16 + (hi % 2816) % 16;
		q[3] = (hi % 2816) / 16;
	} else {
		const int32_t mid = int32_t((word >> 2) & 0x1FF);
		const int32_t delta = int32_t((word >> 11) & 0x7F);
		const int32_t f0 = int32_t((word >> 18) & 0x7F);
		const int32_t f3 = int32_t(word >> 25);

		int32_t q1 = 0, q2 = 0;
		if (qmode == 2 && mid >= 384) {
			q1 = mid;
			q2 = 384 + delta;
		} else if (delta >= 64) {
			q1 = mid;
			q2 = mid + delta - 64;
		} else {
			q1 = mid + 64 - delta;
			q2 = mid;
		}
		q[0] = uint32_t(f0 + outer_base(qmode, q1));
		q[1] = uint32_t(q1);
		q[2] = uint32_t(q2);
		q[3] = uint32_t(f3 + outer_base(qmode, q2));
	}

	return {
	        dequantize(qmode, q[0]), dequantize(qmode, q[1]),
	        dequantize(qmode, q[2]), dequantize(qmode, q[3]),
	};
}

// The six chords of the companding curve: the first value and the
// first code of each, and the shift from a value step to a code step.
struct Chord {
	uint32_t value;
	uint32_t code;
	unsigned shift;
};

inline constexpr std::array<Chord, 6> chords{ {
	{ 0, 0, 4 }, { 256, 16, 5 }, { 512, 24, 6 },
	{ 2048, 48, 7 }, { 8192, 96, 8 }, { 32768, 192, 9 },
} };

// The chord of a value, by the width of its high byte: a chord starts
// at a power of two, and all but the first two span two octaves. No
// branch on the value: the chord of a sample is not predictable.
constexpr const Chord& chord_of(uint16_t value) noexcept
{
	constexpr std::array<uint8_t, 9> by_width{ 0, 1, 2, 2, 3, 3, 4, 4, 5 };
	return chords[by_width[std::bit_width(unsigned(value >> 8))]];
}

// Round to the nearest code. Past the last code the value saturates.
constexpr uint8_t compand(uint16_t value) noexcept
{
	const Chord& c = chord_of(value);
	const uint32_t half = 1u << (c.shift - 1);
	return uint8_t(std::min(c.code + ((value - c.value + half) >> c.shift),
	                        uint32_t(255)));
}

constexpr uint16_t expand(uint8_t code) noexcept
{
	size_t i = chords.size() - 1;
	while (code < chords[i].code)
		--i;
	return uint16_t(chords[i].value
	                + ((code - chords[i].code) << chords[i].shift));
}

constexpr std::array<uint16_t, 256> make_expand_table() noexcept
{
	std::array<uint16_t, 256> table{};
	for (size_t code = 0; code < table.size(); ++code)
		table[code] = expand(uint8_t(code));
	return table;
}

// expand() of every code. Decoding looks it up: there is no branch on
// the code then, either.
inline constexpr auto expand_table = make_expand_table();

} // namespace detail::pisp

// The delta-coded words of compression mode 1.
struct PispComp1Codec {
	static constexpr size_t block_px = 8;
	static constexpr size_t block_bytes = 8;

	static void decode(const uint8_t* src, uint16_t* out) noexcept
	{
		uint32_t words[2];
		std::memcpy(words, src, sizeof(words));
		const auto even = detail::pisp::decode_word(words[0]);
		const auto odd  = detail::pisp::decode_word(words[1]);
		for (size_t i = 0; i < 4; ++i) {
			out[2 * i]     = even[i];
			out[2 * i + 1] = odd[i];
		}
	}

	static void encode(uint8_t* dst,
	                   const std::array<uint16_t, block_px>& v) noexcept
	{
		const uint32_t words[2] = {
			detail::pisp::encode_word({ v[0], v[2], v[4], v[6] }),
			detail::pisp::encode_word({ v[1], v[3], v[5], v[7] }),
		};
		std::memcpy(dst, words, sizeof(words));
	}
};

// The companded bytes of compression mode 2. A sample is a byte of its
// own; the block is the unit a row is padded to.
struct PispComp2Codec {
	static constexpr size_t block_px = 8;
	static constexpr size_t block_bytes = 8;

	static void decode(const uint8_t* src, uint16_t* out) noexcept
	{
		for (size_t i = 0; i < block_px; ++i)
			out[i] = detail::pisp::expand_table[src[i]];
	}

	static void encode(uint8_t* dst,
	                   const std::array<uint16_t, block_px>& v) noexcept
	{
		for (size_t i = 0; i < block_px; ++i)
			dst[i] = detail::pisp::compand(v[i]);
	}
};

} // namespace pixpat
