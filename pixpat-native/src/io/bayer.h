#pragma once

// Bayer raw read/write support.
//
// Write side: each pixel carries one of R/G/B selected by (x mod 2,
// y mod 2) and a fixed BayerOrder. Two missing channels per pixel are
// dropped on encode.
//
// Read side: bilinear demosaic over a 3x3 window. The pixel's own
// channel comes from self; missing channels are averaged from the
// same-channel neighbours that the Bayer phase guarantees to exist:
//
//   * At an R or B pixel, all four cardinal (N, E, S, W) neighbours
//     carry G and all four diagonal (NE, NW, SE, SW) neighbours carry
//     the other colour, so each missing channel averages four samples.
//   * At a G pixel, one missing colour sits in the row neighbours
//     (W, E) and the other in the column neighbours (N, S), so each
//     missing channel averages two samples.
//
// Sampled coordinates are clamped to the image bounds.
//
// How the samples are stored is a sample codec (io/codec.h): a
// PlaneCodec for the unpacked formats, whose Layout is that of a
// Y-only single-plane format (one component plus optional X padding),
// and a codec of its own for a format whose bits don't fit
// `Plane<Storage, Comp...>`. The Layout of the latter is a placeholder
// (the unpacked 8-bit shape, so the dispatch plumbing is uniform);
// bytes_per_pixel from its Plane is unused.
//
// The BayerOrder is a separate template parameter on the Source /
// Sink.

#include <algorithm>
#include <array>
#include <cstdint>

#include "../layout.h"
#include "codec.h"
#include "detail.h"

namespace pixpat
{

enum class BayerOrder { RGGB, BGGR, GRBG, GBRG };

namespace detail
{
constexpr C bayer_pick(BayerOrder o, bool x_even, bool y_even) noexcept
{
	switch (o) {
	case BayerOrder::RGGB:
		return y_even ? (x_even ? C::R : C::G)
		              : (x_even ? C::G : C::B);
	case BayerOrder::BGGR:
		return y_even ? (x_even ? C::B : C::G)
		              : (x_even ? C::G : C::R);
	case BayerOrder::GRBG:
		return y_even ? (x_even ? C::G : C::R)
		              : (x_even ? C::B : C::G);
	case BayerOrder::GBRG:
		return y_even ? (x_even ? C::G : C::B)
		              : (x_even ? C::R : C::G);
	}
	return C::G;
}

constexpr size_t clamp_coord(int v, size_t max_excl) noexcept
{
	if (v < 0)
		return 0;
	if (size_t(v) >= max_excl)
		return max_excl - 1;
	return size_t(v);
}

// Demosaic `n` pixels of a row whose even columns carry `Even` and
// whose odd columns carry `Odd`, starting on an even column. `top`,
// `mid` and `bot` point at the samples of the first of them, in the
// rows above, at and below; the sample before and the one after the
// run are there too.
//
// Out of line: the four kinds of row there are (RG, GR, GB, BG) serve
// every Bayer format, whatever its order and its codec.
template <C Even, C Odd>
[[gnu::noinline]] void bayer_demosaic_row(const uint16_t* top,
                                          const uint16_t* mid,
                                          const uint16_t* bot, size_t n,
                                          RGB16* out) noexcept
{
	static_assert((Even == C::G) != (Odd == C::G));

	for (size_t i = 0; i < n; ++i) {
		const bool x_even = (i & 1) == 0;
		const C self = x_even ? Even : Odd;
		const uint16_t s = mid[i];

		uint16_t r = 0, g = 0, b = 0;

		if (self == C::G) {
			const C h_color = x_even ? Odd : Even;
			const uint16_t h_avg = uint16_t(
				(uint32_t(mid[i - 1]) + mid[i + 1] + 1u) >> 1);
			const uint16_t v_avg = uint16_t(
				(uint32_t(top[i]) + bot[i] + 1u) >> 1);
			g = s;
			if (h_color == C::R) { r = h_avg; b = v_avg; }
			else                 { b = h_avg; r = v_avg; }
		} else {
			const uint16_t g_avg = uint16_t(
				(uint32_t(top[i]) + bot[i]
				 + mid[i - 1] + mid[i + 1] + 2u) >> 2);
			const uint16_t o_avg = uint16_t(
				(uint32_t(top[i - 1]) + top[i + 1]
				 + bot[i - 1] + bot[i + 1] + 2u) >> 2);
			g = g_avg;
			if (self == C::R) { r = s;     b = o_avg; }
			else              { b = s;     r = o_avg; }
		}

		out[i] = RGB16{ r, g, b, uint16_t(0) };
	}
}
} // namespace detail

// The source decodes a row at a time (RowSource, pipeline.h): the
// three sample rows a row is demosaiced from are decoded into lines,
// a block once for all of its samples, and the demosaic runs over the
// lines.
template <typename L, BayerOrder Order, typename Codec>
struct BayerSource {
	using Layout = L;
	using Pixel  = RGB16;

	static_assert(L::kind == ColorKind::RGB);
	static_assert(L::num_planes == 1);

	static constexpr size_t block_px = Codec::block_px;

	// A chunk starts on a block and on an even column.
	static constexpr size_t chunk_px = detail::codec_chunk_px;
	static_assert(chunk_px % 2 == 0);

	template <bool x_even, bool y_even>
	static constexpr C pick = detail::bayer_pick(Order, x_even, y_even);

	// W need not fill the last block, but the row holds it whole.
	static void read_row(const Buffer<1>& buf, size_t y, size_t W, size_t H,
	                     RGB16* out) noexcept
	{
		const uint8_t* const rows[3] = {
			buf.data[0] + detail::clamp_coord(int(y) - 1, H) * buf.stride[0],
			buf.data[0] + y * buf.stride[0],
			buf.data[0] + detail::clamp_coord(int(y) + 1, H) * buf.stride[0],
		};

		for (size_t x = 0; x < W; x += chunk_px) {
			const size_t n = std::min(chunk_px, W - x);

			// The blocks that hold columns x - 1 to x + n, as far
			// as the image has them. A line holds their samples
			// from index 1 on; `col` is the index of column x.
			const size_t b0 = (x ? x - 1 : 0) / block_px;
			const size_t b1 = std::min(x + n, W - 1) / block_px;
			const size_t col = 1 + x - b0 * block_px;

			uint16_t lines[3][chunk_px + 2 * block_px + 2];
			for (size_t r = 0; r < 3; ++r) {
				uint16_t* line = lines[r];
				detail::decode_blocks<Codec>(
					rows[r] + b0 * Codec::block_bytes,
					b1 - b0 + 1, line + 1);

				// Clamp at the image edges.
				if (x == 0)
					line[col - 1] = line[col];
				if (x + n == W)
					line[col + n] = line[col + n - 1];
			}

			if ((y & 1) == 0)
				detail::bayer_demosaic_row<pick<true, true>, pick<false, true> >(
					lines[0] + col, lines[1] + col,
					lines[2] + col, n, out + x);
			else
				detail::bayer_demosaic_row<pick<true, false>, pick<false, false> >(
					lines[0] + col, lines[1] + col,
					lines[2] + col, n, out + x);
		}
	}
};

template <typename L, BayerOrder Order>
struct BayerSink {
	using Layout = L;
	using Pixel  = RGB16;

	static_assert(L::kind == ColorKind::RGB);
	static_assert(L::num_planes == 1);

	using P = typename L::template plane<0>;
	static constexpr size_t y_idx = P::template find_pos<C::Y>();
	static constexpr size_t x_idx = P::template find_pos<C::X>();
	static constexpr bool has_x = (x_idx < P::num_comps);
	static_assert(y_idx < P::num_comps);

	static constexpr size_t block_h = 1;
	static constexpr size_t block_w = 1;

	static void write_block(Buffer<1>& buf, size_t bx, size_t by,
	                        const RGB16 (&block)[1][1]) noexcept
	{
		const C pick = detail::bayer_pick(Order, (bx & 1) == 0,
		                                  (by & 1) == 0);
		const uint16_t val = pick == C::R ? block[0][0].r
		                   : pick == C::G ? block[0][0].g
		                                  : block[0][0].b;

		std::array<uint16_t, P::num_comps> v{};
		v[y_idx] = detail::encode_norm(P::comps[y_idx].bits, val);
		if constexpr (has_x)
			v[x_idx] = 0;

		uint8_t* p = buf.data[0] + by * buf.stride[0]
		             + bx * P::bytes_per_pixel;
		detail::store_word<P>(p, P::pack(v));
	}
};

// The sink of a format whose samples go through a sample codec of its
// own, a block at a time.
template <typename L, BayerOrder Order, typename Codec>
struct BayerPackedSink {
	using Layout = L;
	using Pixel  = RGB16;

	static_assert(L::kind == ColorKind::RGB);
	static_assert(L::num_planes == 1);

	static constexpr size_t block_h = 1;
	static constexpr size_t block_w = Codec::block_px;

	// Which colour a pixel carries flips between even and odd rows, and
	// the pick has to be a compile-time constant for the group to
	// compile down to plain byte moves. The row loops dispatch on the
	// parity once per row (SplitsRowParity, pipeline.h); bx is a
	// multiple of block_w, so pixel i's column parity is i & 1.
	static constexpr bool split_row_parity = true;

	template <bool y_even>
	static void write_block_parity(Buffer<1>& buf, size_t bx, size_t by,
	                               const RGB16 (&block)[1][block_w]) noexcept
	{
		static_assert(block_w % 2 == 0);
		std::array<uint16_t, block_w> vals{};
		for (size_t i = 0; i < block_w; ++i) {
			const C pick = detail::bayer_pick(
				Order, (i & 1) == 0, y_even);
			vals[i] = pick == C::R ? block[0][i].r
			          : pick == C::G ? block[0][i].g
			          : block[0][i].b;
		}

		Codec::encode(buf.data[0] + by * buf.stride[0]
		              + (bx / block_w) * Codec::block_bytes, vals);
	}
};

} // namespace pixpat
