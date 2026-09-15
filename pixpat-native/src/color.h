#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "layout.h"

namespace pixpat
{

// BT.601 / BT.709 / BT.2020 × Limited / Full range, dispatched at
// runtime via a small `ColorCoeffs` struct that the caller hoists out
// of the per-pixel loop. coeffs_for() runs once per stripe, in
// Converter::run() on the hot path and in run_norm() and
// run_pattern_norm() on the cold path. The resulting struct is passed
// into every ColorXfm::apply() in the inner loop.
// This avoids per-pixel matrix branching and also the alternative of
// a 6×-instantiated template (would push the hot pivot from 121 to
// 726 `Converter` bodies). The coefficient values are loop-invariant
// broadcast scalars, so the compiler vectorizes the inner loop with
// vbroadcastss + vmulps in place of constant folds.
//
// Math runs in float.

enum class Rec   : uint8_t { BT601, BT709, BT2020 };
enum class Range : uint8_t { Limited, Full };

struct ColorSpec {
	Rec rec;
	Range range;
	constexpr bool operator==(const ColorSpec&) const = default;
};

inline constexpr ColorSpec kDefaultColorSpec{ Rec::BT601, Range::Limited };

struct ColorCoeffs {
	// RGB->YUV
	float kr, kg, kb;
	float y_scale, y_offset;
	float c_scale, c_offset;
	float u_factor, v_factor;
	// YUV->RGB
	float y_inv, c_inv;
	float gu, gv, ru, bv;
	// normalized 16-bit scale (kNormMax in float, plus its inverse)
	float norm_scale, norm_inv_scale;
};

namespace detail
{
constexpr ColorCoeffs make_coeffs(float kr, float kg, float kb, bool full) noexcept
{
	const float y_min = full ? 0.0f :  16.0f / 255.0f;
	const float y_max = full ? 1.0f : 235.0f / 255.0f;
	const float c_min = full ? 0.0f :  16.0f / 255.0f;
	const float c_max = full ? 1.0f : 240.0f / 255.0f;

	const float y_scale  = y_max - y_min;
	const float y_offset = y_min;
	const float c_scale  = c_max - c_min;
	const float c_offset = (c_max + c_min) * 0.5f;

	const float u_factor = 1.0f / (2.0f * (1.0f - kb));
	const float v_factor = 1.0f / (2.0f * (1.0f - kr));
	const float y_inv = 1.0f / y_scale;
	const float c_inv = 1.0f / c_scale;
	const float gu = -2.0f * (1.0f - kb) * kb / kg;
	const float gv = -2.0f * (1.0f - kr) * kr / kg;
	const float ru =  2.0f * (1.0f - kr);
	const float bv =  2.0f * (1.0f - kb);

	const float norm_scale     = float(kNormMax);
	const float norm_inv_scale = 1.0f / norm_scale;

	return ColorCoeffs{
	        kr, kg, kb,
	        y_scale, y_offset,
	        c_scale, c_offset,
	        u_factor, v_factor,
	        y_inv, c_inv,
	        gu, gv, ru, bv,
	        norm_scale, norm_inv_scale,
	};
}
} // namespace detail

constexpr ColorCoeffs coeffs_for(ColorSpec spec) noexcept
{
	const bool full = spec.range == Range::Full;
	switch (spec.rec) {
	case Rec::BT601:  return detail::make_coeffs(0.299f,  0.587f,  0.114f,  full);
	case Rec::BT2020: return detail::make_coeffs(0.2627f, 0.6780f, 0.0593f, full);
	default:          return detail::make_coeffs(0.2126f, 0.7152f, 0.0722f, full);
	}
}

// Re-encoding between two YUV color specs. The decode with the source
// spec and the encode with the destination spec are both affine maps
// on the normalized components. Their composition is one 3x3 matrix
// plus an offset. The composition is applied in one step: the pixel is
// rounded once and never becomes RGB. Chaining the two cross-kind
// passes instead would round twice and clamp to the RGB gamut in
// between. Without that clamp a sub-black or super-white sample, such
// as a PLUGE step of the SMPTE bars, keeps its value when the
// destination range has room for it.
struct ReencodeCoeffs {
	float m[3][3];
	float off[3];
	float norm_scale, norm_inv_scale;
};

// The composition is recovered by evaluating decode-then-encode,
// without a clamp, on the origin and the three unit vectors. The
// offset is the image of the origin. Column j is the image of unit
// vector j minus the offset. The derivation runs in double, and the
// result is stored as float like every other coefficient here.
inline ReencodeCoeffs reencode_coeffs_for(ColorSpec src, ColorSpec dst) noexcept
{
	const ColorCoeffs cs = coeffs_for(src);
	const ColorCoeffs cd = coeffs_for(dst);

	constexpr double basis[4][3] = {
		{ 0.0, 0.0, 0.0 },
		{ 1.0, 0.0, 0.0 },
		{ 0.0, 1.0, 0.0 },
		{ 0.0, 0.0, 1.0 },
	};
	double img[4][3];

	for (size_t k = 0; k < 4; ++k) {
		const double yp = (basis[k][0] - cs.y_offset) * cs.y_inv;
		const double u  = (basis[k][1] - cs.c_offset) * cs.c_inv;
		const double v  = (basis[k][2] - cs.c_offset) * cs.c_inv;

		const double r = yp + cs.ru * v;
		const double g = yp + cs.gu * u + cs.gv * v;
		const double b = yp + cs.bv * u;

		const double yo = cd.kr * r + cd.kg * g + cd.kb * b;

		img[k][0] = yo * cd.y_scale + cd.y_offset;
		img[k][1] = (b - yo) * cd.u_factor * cd.c_scale + cd.c_offset;
		img[k][2] = (r - yo) * cd.v_factor * cd.c_scale + cd.c_offset;
	}

	ReencodeCoeffs c{};
	for (size_t i = 0; i < 3; ++i) {
		c.off[i] = float(img[0][i]);
		for (size_t j = 0; j < 3; ++j)
			c.m[i][j] = float(img[j + 1][i] - img[0][i]);
	}
	c.norm_scale     = float(kNormMax);
	c.norm_inv_scale = 1.0f / c.norm_scale;
	return c;
}

template <typename SrcPix, typename DstPix>
struct ColorXfm;

template <>
struct ColorXfm<RGB16, RGB16> {
	static constexpr RGB16 apply(RGB16 p) noexcept {
		return p;
	}
	static constexpr RGB16 apply(RGB16 p, const ColorCoeffs&) noexcept {
		return p;
	}
};

template <>
struct ColorXfm<YUV16, YUV16> {
	static constexpr YUV16 apply(YUV16 p) noexcept {
		return p;
	}
	static constexpr YUV16 apply(YUV16 p, const ColorCoeffs&) noexcept {
		return p;
	}
};

// Cross-color-kind conversions reset `a` to kNormMax (sinks with X
// write 0; sinks with A see fully opaque pixels). Within the same
// color kind, identity ColorXfm propagates `a` unchanged.
template <>
struct ColorXfm<RGB16, YUV16> {
	static YUV16 apply(RGB16 rgb, const ColorCoeffs& c) noexcept
	{
		const float r = float(rgb.r) * c.norm_inv_scale;
		const float g = float(rgb.g) * c.norm_inv_scale;
		const float b = float(rgb.b) * c.norm_inv_scale;

		const float yp = c.kr * r + c.kg * g + c.kb * b;
		const float u  = (b - yp) * c.u_factor;
		const float v  = (r - yp) * c.v_factor;

		// No clamp on RGB→YUV: for any uint16_t (RGB) input the
		// output Y/U/V is structurally in [0, 1] (limited-range
		// chroma stays within [c_min, c_max] ⊂ [0, 1]). The +0.5
		// rounds half-up before the integer cast.
		return YUV16{
		        uint16_t((yp * c.y_scale + c.y_offset) * c.norm_scale + 0.5f),
		        uint16_t((u  * c.c_scale + c.c_offset) * c.norm_scale + 0.5f),
		        uint16_t((v  * c.c_scale + c.c_offset) * c.norm_scale + 0.5f),
		        kNormMax,
		};
	}
};

template <>
struct ColorXfm<YUV16, RGB16> {
	static RGB16 apply(YUV16 yuv, const ColorCoeffs& c) noexcept
	{
		const float yp = (float(yuv.y) * c.norm_inv_scale - c.y_offset) * c.y_inv;
		const float u  = (float(yuv.u) * c.norm_inv_scale - c.c_offset) * c.c_inv;
		const float v  = (float(yuv.v) * c.norm_inv_scale - c.c_offset) * c.c_inv;

		const float r = yp + c.ru * v;
		const float g = yp + c.gu * u + c.gv * v;
		const float b = yp + c.bv * u;

		// Clamp on YUV→RGB: the inverse matrix produces out-of-range
		// RGB for some valid YUV inputs. Written as min/max so it
		// vectorizes to vminps/vmaxps; std::clamp can defeat that.
		auto pack = [&](float x) -> uint16_t {
				    x = x * c.norm_scale + 0.5f;
				    x = std::min(std::max(x, 0.0f), c.norm_scale);
				    return uint16_t(x);
			    };

		return RGB16{
		        pack(r), pack(g), pack(b),
		        kNormMax,
		};
	}
};

// In-place cross-color-kind passes over a normalized line buffer.
// RGB16 and YUV16 are both 4 uint16_t with identical layout, so we
// can memcpy through the same buffer pixel-by-pixel without aliasing.
inline void norm_rgb_to_yuv(uint8_t* buf, size_t n, const ColorCoeffs& c) noexcept
{
	for (size_t i = 0; i < n; ++i) {
		RGB16 rgb;
		std::memcpy(&rgb, buf + i * sizeof(RGB16), sizeof(RGB16));
		YUV16 yuv = ColorXfm<RGB16, YUV16>::apply(rgb, c);
		std::memcpy(buf + i * sizeof(YUV16), &yuv, sizeof(YUV16));
	}
}

inline void norm_yuv_to_rgb(uint8_t* buf, size_t n, const ColorCoeffs& c) noexcept
{
	for (size_t i = 0; i < n; ++i) {
		YUV16 yuv;
		std::memcpy(&yuv, buf + i * sizeof(YUV16), sizeof(YUV16));
		RGB16 rgb = ColorXfm<YUV16, RGB16>::apply(yuv, c);
		std::memcpy(buf + i * sizeof(RGB16), &rgb, sizeof(RGB16));
	}
}

// In-place re-encode of the normalized line buffer between two YUV
// specs: out = M * (y, u, v) + off on the normalized components. 'a'
// passes through unchanged, as in every same-color-kind conversion.
inline void norm_yuv_to_yuv(uint8_t* buf, size_t n, const ReencodeCoeffs& c) noexcept
{
	for (size_t i = 0; i < n; ++i) {
		YUV16 p;
		std::memcpy(&p, buf + i * sizeof(YUV16), sizeof(YUV16));

		const float y = float(p.y) * c.norm_inv_scale;
		const float u = float(p.u) * c.norm_inv_scale;
		const float v = float(p.v) * c.norm_inv_scale;

		// min/max so it vectorizes; std::clamp can defeat that,
		// as in ColorXfm above.
		auto pack = [&](const float m[3], float off) -> uint16_t {
				    float x = m[0] * y + m[1] * u + m[2] * v + off;
				    x = x * c.norm_scale + 0.5f;
				    x = std::min(std::max(x, 0.0f), c.norm_scale);
				    return uint16_t(x);
			    };

		const YUV16 out{
			pack(c.m[0], c.off[0]),
			pack(c.m[1], c.off[1]),
			pack(c.m[2], c.off[2]),
			p.a,
		};
		std::memcpy(buf + i * sizeof(YUV16), &out, sizeof(YUV16));
	}
}

} // namespace pixpat
