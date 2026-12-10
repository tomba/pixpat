#pragma once

// MIPI CSI-2 byte packing, the 10P / 12P forms used by Bayer raw and
// Y-only grayscale.
//
//   10P: 4 samples in 5 bytes — bytes 0..3 hold the high 8 bits of
//        samples 0..3; byte 4 holds 4 x 2 LSBs (sample 0 in bits 0..1,
//        sample 1 in bits 2..3, ...).
//   12P: 2 samples in 3 bytes — bytes 0..1 hold the high 8 bits of
//        samples 0..1; byte 2 holds 2 x 4 LSBs (sample 0 in bits 0..3,
//        sample 1 in bits 4..7).
//
// Csi2Codec is a sample codec (io/codec.h).

#include <array>
#include <cstddef>
#include <cstdint>

#include "detail.h"

namespace pixpat
{

template <size_t BitDepth>
struct Csi2Codec {
	static_assert(BitDepth == 10 || BitDepth == 12);

	// Bits of a sample in the shared LSB byte.
	static constexpr size_t lsb_bits = BitDepth - 8;

	static constexpr size_t block_px = 8 / lsb_bits;
	static constexpr size_t block_bytes = block_px + 1;

	static void decode(const uint8_t* src, uint16_t* out) noexcept
	{
#pragma GCC unroll 8
		for (size_t i = 0; i < block_px; ++i) {
			const unsigned lsb = (src[block_px] >> (i * lsb_bits))
			                     & ((1u << lsb_bits) - 1);
			out[i] = detail::decode_norm(
				BitDepth, uint16_t(src[i] << lsb_bits | lsb));
		}
	}

	// A normalized sample has its stored bits at the top: the high
	// byte is the sample's own byte, and the bits below it go to the
	// shared one.
	static void encode(uint8_t* dst,
	                   const std::array<uint16_t, block_px>& v) noexcept
	{
		constexpr unsigned lsb_shift = 16 - BitDepth;
		constexpr unsigned lsb_mask = ((1u << lsb_bits) - 1) << lsb_shift;

		unsigned lsbs = 0;
#pragma GCC unroll 8
		for (size_t i = 0; i < block_px; ++i) {
			dst[i] = uint8_t(v[i] >> 8);
			lsbs |= (v[i] & lsb_mask) >> lsb_shift << (i * lsb_bits);
		}
		dst[block_px] = uint8_t(lsbs);
	}
};

} // namespace pixpat
