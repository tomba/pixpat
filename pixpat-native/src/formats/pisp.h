#pragma once

// Raspberry Pi PiSP compressed raw, named after the V4L2 formats
// (V4L2_PIX_FMT_PISP_COMP1_RGGB, ...). COMP1 is the delta-coded
// compression mode 1, COMP2 the companded mode 2; io/pisp.h has the
// two as sample codecs. Compression mode 3 has no V4L2 format and is
// not here.
//
// The Bayer phases are RGB-kind like the other Bayer formats, MONO is
// YUV-kind like the Y-only ones, and they go through the same Sources
// and Sinks as the MIPI-packed formats of each. The Layout doesn't
// capture the bitstream; the uint8_t plane shape is a placeholder so
// the dispatch plumbing is uniform (mirrors bayer_detail::Bayer10P).

#include "../layout.h"
#include "../io/bayer.h"
#include "../io/gray_packed.h"
#include "../io/pisp.h"

namespace pixpat::formats
{

namespace pisp_detail
{
using Bayer = Layout<ColorKind::RGB, 1, 1,
                     Plane<uint8_t, Comp { C::Y, 8, 0 }> >;
using Mono  = Layout<ColorKind::YUV, 1, 1,
                     Plane<uint8_t, Comp { C::Y, 8, 0 }> >;
} // namespace pisp_detail

#define PIXPAT_PISP_BAYER(name, pat, codec)                               \
	struct name : pisp_detail::Bayer {                                \
		using Source = BayerSource<name, BayerOrder::pat, codec>; \
		using Sink   = BayerPackedSink<name, BayerOrder::pat,     \
					       codec>;                    \
	}

PIXPAT_PISP_BAYER(PISP_COMP1_RGGB, RGGB, PispComp1Codec);
PIXPAT_PISP_BAYER(PISP_COMP1_GRBG, GRBG, PispComp1Codec);
PIXPAT_PISP_BAYER(PISP_COMP1_GBRG, GBRG, PispComp1Codec);
PIXPAT_PISP_BAYER(PISP_COMP1_BGGR, BGGR, PispComp1Codec);

PIXPAT_PISP_BAYER(PISP_COMP2_RGGB, RGGB, PispComp2Codec);
PIXPAT_PISP_BAYER(PISP_COMP2_GRBG, GRBG, PispComp2Codec);
PIXPAT_PISP_BAYER(PISP_COMP2_GBRG, GBRG, PispComp2Codec);
PIXPAT_PISP_BAYER(PISP_COMP2_BGGR, BGGR, PispComp2Codec);

#undef PIXPAT_PISP_BAYER

#define PIXPAT_PISP_MONO(name, codec)                         \
	struct name : pisp_detail::Mono {                     \
		using Source = GrayPackedSource<name, codec>; \
		using Sink   = GrayPackedSink<name, codec>;   \
	}

PIXPAT_PISP_MONO(PISP_COMP1_MONO, PispComp1Codec);
PIXPAT_PISP_MONO(PISP_COMP2_MONO, PispComp2Codec);

#undef PIXPAT_PISP_MONO

} // namespace pixpat::formats
