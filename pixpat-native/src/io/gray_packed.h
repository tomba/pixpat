#pragma once

// Block-coded grayscale (Y10P / Y12P): every sample of a sample codec
// (io/codec.h) is Y. The source emits neutral chroma to keep
// cross-color-kind ColorXfm consistent with GraySource.
//
// The source decodes a row at a time (RowSource, pipeline.h), so that
// a block is decoded once for all of its samples.
//
// The Layout slot is a placeholder (matches the unpacked Y8 storage
// shape so dispatch plumbing is uniform); bytes_per_pixel from the
// Plane is unused.

#include <algorithm>
#include <array>
#include <cstdint>

#include "../layout.h"
#include "codec.h"

namespace pixpat
{

template <typename L, typename Codec>
struct GrayPackedSource {
	using Layout = L;
	using Pixel  = YUV16;

	static_assert(L::kind == ColorKind::YUV);
	static_assert(L::num_planes == 1);

	static constexpr size_t block_px = Codec::block_px;
	static constexpr size_t chunk_px = detail::codec_chunk_px;

	// W need not fill the last block, but the row holds it whole.
	static void read_row(const Buffer<1>& buf, size_t y, size_t W,
	                     [[maybe_unused]] size_t H, YUV16* out) noexcept
	{
		const uint8_t* src = buf.data[0] + y * buf.stride[0];
		for (size_t x = 0; x < W; x += chunk_px) {
			const size_t n = std::min(chunk_px, W - x);

			uint16_t line[chunk_px];
			detail::decode_blocks<Codec>(
				src + x / block_px * Codec::block_bytes,
				(n + block_px - 1) / block_px, line);

			for (size_t i = 0; i < n; ++i)
				out[x + i] = YUV16{ line[i], 0x8000, 0x8000,
					            uint16_t(0) };
		}
	}
};

template <typename L, typename Codec>
struct GrayPackedSink {
	using Layout = L;
	using Pixel  = YUV16;

	static_assert(L::kind == ColorKind::YUV);
	static_assert(L::num_planes == 1);

	static constexpr size_t block_h = 1;
	static constexpr size_t block_w = Codec::block_px;

	static void write_block(Buffer<1>& buf, size_t bx, size_t by,
	                        const YUV16 (&block)[1][block_w]) noexcept
	{
		std::array<uint16_t, block_w> vals{};
		for (size_t i = 0; i < block_w; ++i)
			vals[i] = block[0][i].y;

		Codec::encode(buf.data[0] + by * buf.stride[0]
		              + (bx / block_w) * Codec::block_bytes, vals);
	}
};

} // namespace pixpat
