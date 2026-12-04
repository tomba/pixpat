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
// The Layout slot is a placeholder, as for the CSI-2 packed formats.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

#include "../layout.h"
#include "bayer.h"

namespace pixpat
{

namespace detail::pisp
{

inline constexpr size_t block_px = 8;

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

constexpr uint8_t compand(uint16_t value) noexcept
{
	const uint32_t v = value;
	if (v < 256)
		return uint8_t((v + 8) >> 4);
	if (v < 512)
		return uint8_t(16 + ((v - 256 + 16) >> 5));
	if (v < 2048)
		return uint8_t(24 + ((v - 512 + 32) >> 6));
	if (v < 8192)
		return uint8_t(48 + ((v - 2048 + 64) >> 7));
	if (v < 32768)
		return uint8_t(96 + ((v - 8192 + 128) >> 8));
	return uint8_t(std::min(192 + ((v - 32768 + 256) >> 9), uint32_t(255)));
}

constexpr uint16_t expand(uint8_t code) noexcept
{
	const uint32_t c = code;
	if (c < 16)
		return uint16_t(c << 4);
	if (c < 24)
		return uint16_t(256 + ((c - 16) << 5));
	if (c < 48)
		return uint16_t(512 + ((c - 24) << 6));
	if (c < 96)
		return uint16_t(2048 + ((c - 48) << 7));
	if (c < 192)
		return uint16_t(8192 + ((c - 96) << 8));
	return uint16_t(32768 + ((c - 192) << 9));
}

// Sample `x` of the row at `row`. `Comp` is the V4L2 name's number: 1
// for the delta-coded words, 2 for the companded bytes.
template <unsigned Comp>
inline uint16_t read_sample(const uint8_t* row, size_t x) noexcept
{
	static_assert(Comp == 1 || Comp == 2);
	if constexpr (Comp == 1) {
		uint32_t word;
		std::memcpy(&word, row + (x / block_px) * block_px + (x & 1) * 4,
		            sizeof(word));
		return decode_word(word)[(x % block_px) / 2];
	} else {
		return expand(row[x]);
	}
}

// Write one block of 8 samples at `dst`.
template <unsigned Comp>
inline void write_block(uint8_t* dst,
                        const std::array<uint16_t, block_px>& v) noexcept
{
	static_assert(Comp == 1 || Comp == 2);
	if constexpr (Comp == 1) {
		const uint32_t even = encode_word({ v[0], v[2], v[4], v[6] });
		const uint32_t odd  = encode_word({ v[1], v[3], v[5], v[7] });
		std::memcpy(dst, &even, sizeof(even));
		std::memcpy(dst + 4, &odd, sizeof(odd));
	} else {
		for (size_t i = 0; i < block_px; ++i)
			dst[i] = compand(v[i]);
	}
}

// 3x3 bilinear demosaic around (x, y), as described in io/bayer.h.
// `sample(x, y)` returns one normalized mosaic sample.
template <BayerOrder Order, typename Sample>
inline RGB16 demosaic(size_t x, size_t y, size_t W, size_t H,
                      Sample sample) noexcept
{
	const bool x_even = (x & 1) == 0;
	const bool y_even = (y & 1) == 0;
	const C self = detail::bayer_pick(Order, x_even, y_even);

	const size_t xL = detail::clamp_coord(int(x) - 1, W);
	const size_t xR = detail::clamp_coord(int(x) + 1, W);
	const size_t yT = detail::clamp_coord(int(y) - 1, H);
	const size_t yB = detail::clamp_coord(int(y) + 1, H);

	const uint16_t s = sample(x, y);

	uint16_t r = 0, g = 0, b = 0;

	if (self == C::G) {
		const C h_color = detail::bayer_pick(Order, !x_even, y_even);
		const uint16_t h_avg = uint16_t(
			(uint32_t(sample(xL, y)) + sample(xR, y) + 1u) >> 1);
		const uint16_t v_avg = uint16_t(
			(uint32_t(sample(x, yT)) + sample(x, yB) + 1u) >> 1);
		g = s;
		if (h_color == C::R) { r = h_avg; b = v_avg; }
		else                 { b = h_avg; r = v_avg; }
	} else {
		const uint16_t g_avg = uint16_t(
			(uint32_t(sample(x, yT)) + sample(x, yB)
			 + sample(xL, y) + sample(xR, y) + 2u) >> 2);
		const uint16_t o_avg = uint16_t(
			(uint32_t(sample(xL, yT)) + sample(xR, yT)
			 + sample(xL, yB) + sample(xR, yB) + 2u) >> 2);
		g = g_avg;
		if (self == C::R) { r = s;     b = o_avg; }
		else              { b = s;     r = o_avg; }
	}

	return RGB16{ r, g, b, uint16_t(0) };
}

} // namespace detail::pisp

template <typename L, BayerOrder Order, unsigned Comp>
struct PispBayerSource {
	using Layout = L;
	using Pixel  = RGB16;

	static_assert(L::kind == ColorKind::RGB);
	static_assert(L::num_planes == 1);

	static RGB16 read(const Buffer<1>& buf, size_t x, size_t y,
	                  size_t W, size_t H) noexcept
	{
		return detail::pisp::demosaic<Order>(
			x, y, W, H, [&buf](size_t sx, size_t sy) noexcept {
				return detail::pisp::read_sample<Comp>(
					buf.data[0] + sy * buf.stride[0], sx);
			});
	}
};

template <typename L, BayerOrder Order, unsigned Comp>
struct PispBayerSink {
	using Layout = L;
	using Pixel  = RGB16;

	static_assert(L::kind == ColorKind::RGB);
	static_assert(L::num_planes == 1);

	static constexpr size_t block_h = 1;
	static constexpr size_t block_w = detail::pisp::block_px;

	// The colour pick depends on the row parity; see BayerPackedSink.
	static constexpr bool split_row_parity = true;

	template <bool y_even>
	static void write_block_parity(Buffer<1>& buf, size_t bx, size_t by,
	                               const RGB16 (&block)[1][block_w]) noexcept
	{
		std::array<uint16_t, block_w> vals{};
		for (size_t i = 0; i < block_w; ++i) {
			const C pick = detail::bayer_pick(
				Order, (i & 1) == 0, y_even);
			vals[i] = pick == C::R ? block[0][i].r
			          : pick == C::G ? block[0][i].g
			          : block[0][i].b;
		}

		detail::pisp::write_block<Comp>(
			buf.data[0] + by * buf.stride[0] + bx, vals);
	}
};

// Monochrome: every sample is Y. Neutral chroma is synthesized on read,
// as in GraySource.
template <typename L, unsigned Comp>
struct PispMonoSource {
	using Layout = L;
	using Pixel  = YUV16;

	static_assert(L::kind == ColorKind::YUV);
	static_assert(L::num_planes == 1);

	static YUV16 read(const Buffer<1>& buf, size_t x, size_t y,
	                  [[maybe_unused]] size_t W,
	                  [[maybe_unused]] size_t H) noexcept
	{
		return YUV16{
		        detail::pisp::read_sample<Comp>(
				buf.data[0] + y * buf.stride[0], x),
		        0x8000, 0x8000, uint16_t(0),
		};
	}
};

template <typename L, unsigned Comp>
struct PispMonoSink {
	using Layout = L;
	using Pixel  = YUV16;

	static_assert(L::kind == ColorKind::YUV);
	static_assert(L::num_planes == 1);

	static constexpr size_t block_h = 1;
	static constexpr size_t block_w = detail::pisp::block_px;

	static void write_block(Buffer<1>& buf, size_t bx, size_t by,
	                        const YUV16 (&block)[1][block_w]) noexcept
	{
		std::array<uint16_t, block_w> vals{};
		for (size_t i = 0; i < block_w; ++i)
			vals[i] = block[0][i].y;

		detail::pisp::write_block<Comp>(
			buf.data[0] + by * buf.stride[0] + bx, vals);
	}
};

} // namespace pixpat
