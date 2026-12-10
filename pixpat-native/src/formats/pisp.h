#pragma once

// Raspberry Pi PiSP compressed raw, named after the V4L2 formats
// (V4L2_PIX_FMT_PISP_COMP1_RGGB, ...). COMP1 is the delta-coded
// compression mode 1, COMP2 the companded mode 2; io/pisp.h has the
// bitstream. Compression mode 3 has no V4L2 format and is not here.
//
// The Bayer phases are RGB-kind like the other Bayer formats, MONO is
// YUV-kind like the Y-only ones. The Layout doesn't capture the
// bitstream; the uint8_t plane shape is a placeholder so the dispatch
// plumbing is uniform (mirrors bayer_detail::Bayer10P).

#include "../layout.h"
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

#define PIXPAT_PISP_BAYER(name, pat, comp)                                   \
	struct name : pisp_detail::Bayer {                                   \
		using Source = PispBayerSource<name, BayerOrder::pat, comp>; \
		using Sink   = PispBayerSink<name, BayerOrder::pat, comp>;   \
	}

PIXPAT_PISP_BAYER(RGGB_PISP_COMP1, RGGB, 1);
PIXPAT_PISP_BAYER(GRBG_PISP_COMP1, GRBG, 1);
PIXPAT_PISP_BAYER(GBRG_PISP_COMP1, GBRG, 1);
PIXPAT_PISP_BAYER(BGGR_PISP_COMP1, BGGR, 1);

PIXPAT_PISP_BAYER(RGGB_PISP_COMP2, RGGB, 2);
PIXPAT_PISP_BAYER(GRBG_PISP_COMP2, GRBG, 2);
PIXPAT_PISP_BAYER(GBRG_PISP_COMP2, GBRG, 2);
PIXPAT_PISP_BAYER(BGGR_PISP_COMP2, BGGR, 2);

#undef PIXPAT_PISP_BAYER

#define PIXPAT_PISP_MONO(name, comp)                       \
	struct name : pisp_detail::Mono {                  \
		using Source = PispMonoSource<name, comp>; \
		using Sink   = PispMonoSink<name, comp>;   \
	}

PIXPAT_PISP_MONO(MONO_PISP_COMP1, 1);
PIXPAT_PISP_MONO(MONO_PISP_COMP2, 2);

#undef PIXPAT_PISP_MONO

} // namespace pixpat::formats
