#pragma once

// Sample codecs: how the samples of a single-component raw format
// (Bayer, grayscale) are stored in a row. A row is a run of blocks,
// and a codec says how one block is coded:
//
//   block_px          samples in a block
//   block_bytes       bytes in a block
//   decode(src, out)  one block to block_px samples
//   encode(dst, v)    block_px samples to one block
//
// The samples are in the 16-bit normalized pivot, so a codec does its
// own scaling (see decode_norm / encode_norm in detail.h). A codec
// that is only read through needs no encode.
//
// The sources and sinks written against this are BayerSource,
// BayerPackedSink (io/bayer.h) and GrayPackedSource, GrayPackedSink
// (io/gray_packed.h). The codecs are PlaneCodec below, Csi2Codec
// (io/csi2.h) and the PiSP ones (io/pisp.h).

#include <cstddef>
#include <cstdint>

#include "../layout.h"
#include "detail.h"

namespace pixpat
{

// The samples of a Plane that holds one Y component per storage word.
template <typename P>
struct PlaneCodec {
	static constexpr size_t y_idx = P::template find_pos<C::Y>();
	static_assert(y_idx < P::num_comps);

	static constexpr size_t block_px = 1;
	static constexpr size_t block_bytes = P::bytes_per_pixel;

	static void decode(const uint8_t* src, uint16_t* out) noexcept
	{
		const auto vals = P::unpack(detail::load_word<P>(src));
		out[0] = detail::decode_norm(P::comps[y_idx].bits, vals[y_idx]);
	}
};

namespace detail
{

// A row source decodes its samples in chunks of this many, to keep
// them on the stack. A multiple of every codec's block_px.
inline constexpr size_t codec_chunk_px = 128;

// Decode `n` blocks from `src` into `n * block_px` samples. Out of
// line on purpose. One copy per codec serves every format coded with
// it, and the loop is compiled on its own: inlined into the demosaic
// of a Bayer row, gcc-15 vectorizes a two-sample block through a
// stack temporary, which stalls store forwarding on every block
// (SRGGB12P -> BGR888 at a fifth of the speed).
template <typename Codec>
[[gnu::noinline]] void decode_blocks(const uint8_t* src, size_t n,
                                     uint16_t* out) noexcept
{
	static_assert(codec_chunk_px % Codec::block_px == 0);
	for (size_t b = 0; b < n; ++b)
		Codec::decode(src + b * Codec::block_bytes,
		              out + b * Codec::block_px);
}

} // namespace detail

} // namespace pixpat
