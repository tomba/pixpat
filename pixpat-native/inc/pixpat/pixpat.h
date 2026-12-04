#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * libpixpat — draw test patterns and convert pixel data in a wide range
 * of pixel formats (planar / semi-planar / packed YUV, RGB, raw, ...).
 *
 * The library writes directly into caller-owned pixel buffers. The
 * caller is responsible for allocating each plane with the correct size
 * and stride for the chosen format; pixpat does not own or allocate any
 * pixel memory itself.
 *
 * Every pixpat_buffer states the color spec of the data it holds:
 * primaries, transfer function, YCbCr matrix and quantization range.
 * pixpat decodes a source with the source's spec and encodes a
 * destination with the destination's spec. A conversion between two
 * YUV buffers with different specs re-encodes the samples.
 *
 * Format names follow the convention used by kms++ and pixutils
 * (e.g. "XRGB8888", "NV12", "YUYV") — not the DRM/V4L2 four-character
 * codes ("XR24", etc.). Use pixpat_format_count() / pixpat_format_name()
 * to enumerate the names accepted by pixpat_buffer::format, and
 * pixpat_format_supported() to test a single name.
 *
 * Pattern names are lowercase identifiers ("kmstest", "smpte", ...).
 * Use pixpat_pattern_count() / pixpat_pattern_name() to enumerate the
 * names accepted by pixpat_draw_pattern(), and
 * pixpat_pattern_supported() to test a single name.
 *
 * All functions are thread-safe in the sense that independent calls on
 * disjoint buffers may run concurrently from different threads. Pixpat
 * does not spawn threads internally.
 */

/* Maximum number of planes any pixpat_buffer may reference. */
#define PIXPAT_MAX_PLANES 4

/*
 * Color primaries. Only PIXPAT_PRIMARIES_DEFAULT is accepted; any other
 * value makes the call fail. The field exists so that a gamut
 * conversion can be added later without an ABI change.
 *
 *   PIXPAT_PRIMARIES_DEFAULT - the primaries of the data as it is.
 *                              pixpat does not convert primaries.
 */
typedef enum {
	PIXPAT_PRIMARIES_DEFAULT = 0,
} pixpat_primaries;

/*
 * Transfer function. Only PIXPAT_XFER_DEFAULT is accepted; any other
 * value makes the call fail. The field exists for the same reason as
 * pixpat_primaries.
 *
 *   PIXPAT_XFER_DEFAULT - the transfer function of the data as it is.
 */
typedef enum {
	PIXPAT_XFER_DEFAULT = 0,
} pixpat_xfer;

/*
 * YCbCr color encoding standard.
 *
 * Selects the matrix used to convert between RGB and YUV. The field is
 * read from YUV-format buffers only. An RGB or raw buffer has no
 * matrix, and the field is ignored for it.
 *
 *   PIXPAT_REC_DEFAULT - the format's natural matrix, BT.601 for a
 *                        YUV format.
 *   PIXPAT_REC_BT601   - ITU-R BT.601 (standard definition).
 *   PIXPAT_REC_BT709   - ITU-R BT.709 (HD).
 *   PIXPAT_REC_BT2020  - ITU-R BT.2020 (UHD / HDR, non-constant
 *                        luminance).
 */
typedef enum {
	PIXPAT_REC_DEFAULT = 0,
	PIXPAT_REC_BT601 = 1,
	PIXPAT_REC_BT709 = 2,
	PIXPAT_REC_BT2020 = 3,
} pixpat_rec;

/*
 * Quantization range of the components.
 *
 *   PIXPAT_RANGE_DEFAULT - the format's natural range: limited for a
 *                          YUV format, full for an RGB or raw one.
 *   PIXPAT_RANGE_LIMITED - "TV" / studio range: Y in [16, 235], C in
 *                          [16, 240] (scaled to bit depth). What most
 *                          video pipelines expect. pixpat models RGB
 *                          and raw buffers in full range only, so this
 *                          value is rejected for them.
 *   PIXPAT_RANGE_FULL    - "PC" / full range: every component uses the
 *                          full code range (e.g. [0, 255] for 8-bit).
 */
typedef enum {
	PIXPAT_RANGE_DEFAULT = 0,
	PIXPAT_RANGE_LIMITED = 1,
	PIXPAT_RANGE_FULL = 2,
} pixpat_range;

/*
 * Description of a pixel buffer passed to or from the library.
 *
 * The four color fields describe the data the buffer holds. pixpat
 * decodes a source according to the source's fields and encodes a
 * destination according to the destination's fields. Each field has a
 * DEFAULT value of zero that means the format's natural spec, so a
 * zero-initialised buffer is valid. The format's color kind decides
 * which fields have a meaning. The grayscale (Y-only) formats count as
 * YUV; R8 and the Bayer formats count as RGB.
 *
 *   format     - Pixel-format name (NUL-terminated ASCII), e.g.
 *                "XRGB8888", "NV12", "YUYV". Must be a name accepted by
 *                pixpat_format_supported(). The string is read during
 *                the call and need not outlive it.
 *   width      - Image width in pixels. Some formats constrain this:
 *                chroma-subsampled YUV formats require a multiple of
 *                the horizontal subsampling factor (2 for NV12 /
 *                YUV420 / YUYV), and packed formats add a further
 *                multiple from their pixel-group size (e.g. 6 for
 *                P030, 4 for SBGGR10P, 8 for the PISP_COMP formats).
 *   height     - Image height in pixels. Vertically-subsampled formats
 *                (e.g. NV12, YUV420) require a multiple of the vertical
 *                subsampling factor.
 *   num_planes - Number of planes the format uses. Must be in
 *                [1, PIXPAT_MAX_PLANES] and match `format`.
 *   planes     - Per-plane base pointers. Each plane must have at least
 *                strides[i] * plane_height bytes addressable, where
 *                plane_height is `height` for the main plane and
 *                height / vertical_subsampling for chroma planes (e.g.
 *                height / 2 for the UV plane of NV12). Entries beyond
 *                num_planes are ignored.
 *   strides    - Per-plane row stride in bytes. Strides larger than the
 *                minimum row size are allowed — useful for hardware
 *                that requires aligned rows. Entries beyond num_planes
 *                are ignored.
 *   primaries  - Color primaries of the data. Only
 *                PIXPAT_PRIMARIES_DEFAULT is accepted.
 *   xfer       - Transfer function of the data. Only PIXPAT_XFER_DEFAULT
 *                is accepted.
 *   rec        - YCbCr matrix of the data. Ignored for an RGB or raw
 *                format; any valid value is accepted there.
 *   range      - Quantization range of the data. PIXPAT_RANGE_LIMITED
 *                is rejected for an RGB or raw format.
 */
typedef struct {
	const char* format;
	uint32_t width;
	uint32_t height;
	uint32_t num_planes;
	void* planes[PIXPAT_MAX_PLANES];
	uint32_t strides[PIXPAT_MAX_PLANES];
	pixpat_primaries primaries;
	pixpat_xfer xfer;
	pixpat_rec rec;
	pixpat_range range;
} pixpat_buffer;

/*
 * Optional settings for pixpat_draw_pattern().
 *
 *   num_threads - Worker-thread count. Zero selects a sensible default
 *              (one per online CPU, capped to a sane maximum); one runs
 *              single-threaded with no thread-spawn overhead; N > 1 uses
 *              exactly N workers. Negative values are rejected. Output
 *              is bit-identical regardless of the chosen count.
 *   params   - Pattern-specific parameters as a NUL-terminated ASCII
 *              string of comma-separated "key=value" items, e.g.
 *              "color=ff0000". Whitespace around tokens is trimmed;
 *              keys and values are case-insensitive and may not contain
 *              ',' or '='. NULL or "" selects per-pattern defaults.
 *              Unknown keys are silently ignored; malformed input
 *              (missing '=', empty key, …) makes the call fail with
 *              -1. Per-pattern keys are documented per pattern.
 */
typedef struct {
	int num_threads;
	const char* params;
} pixpat_pattern_opts;

/*
 * Draw a test pattern into `dst`.
 *
 * `dst` must be non-NULL; `dst->format` must name a supported format,
 * and `dst->width` / `dst->height` / strides must satisfy the format's
 * constraints (see pixpat_buffer). The pattern is encoded to the
 * destination's color spec: a YUV destination receives the colors
 * encoded with its rec and range, an RGB or raw destination receives
 * full-range RGB. A pattern whose samples are defined in a fixed color
 * spec ("smpte" below) carries that spec. Its samples are re-encoded
 * from that spec to a YUV destination's rec and range, and decoded
 * from that spec for an RGB or raw destination.
 *
 * `pattern` selects the pattern to draw (NUL-terminated ASCII). NULL
 * selects the default ("kmstest"); any other unrecognized name returns
 * -1. A build profile may leave patterns out of the library, and a
 * name left out is unrecognized. pixpat_pattern_count() /
 * pixpat_pattern_name() enumerate the names this build accepts. The
 * catalog:
 *   "kmstest"  - default test pattern (color gradients with ramps),
 *                originally from kmstest.
 *   "smpte"    - SMPTE RP 219-1 color bars. The spec defines the
 *                pixel values in BT.709 / Limited, and the pattern
 *                carries that spec. A YUV destination receives the
 *                values re-encoded to its own rec and range. A
 *                destination with rec=BT709 and range=LIMITED receives
 *                the exact code values of the spec. An RGB destination
 *                receives the values decoded from BT.709 / Limited.
 *   "plain"    - solid color fill from opts->params. Reads "color=<hex>"
 *                (hex, case-insensitive, optional "0x" prefix). The
 *                number of hex digits selects the layout:
 *                  6  digits: 8-bit  RRGGBB
 *                  8  digits: 8-bit  AARRGGBB           (alpha first)
 *                  12 digits: 16-bit RRRRGGGGBBBB
 *                  16 digits: 16-bit AAAARRRRGGGGBBBB   (alpha first)
 *                8-bit components are byte-replicated to the internal
 *                16-bit normalized form (0xFF -> 0xFFFF). Missing or
 *                malformed `color` returns -1.
 *   "checker"  - black/white checkerboard. Reads optional "cell=<N>"
 *                (positive integer; default 8) for cell size in pixels.
 *                "cell=1" gives the 1-pixel chroma-subsampling stress
 *                test. A non-positive or non-numeric value returns -1.
 *   "hramp"    - four horizontal stripes (R, G, B, gray), each a
 *                0->max ramp along x. Per-channel and luma
 *                quantization in one pattern.
 *   "vramp"    - same as hramp rotated 90°: four vertical columns
 *                (R, G, B, gray), each a 0->max ramp along y.
 *   "hbar"     - horizontal bar (full image width, narrow along y)
 *                over a black background. Reads required "pos=<N>"
 *                (signed integer, top edge in pixels; negative values
 *                clip at the top) and optional "width=<N>" (positive
 *                integer, bar thickness in pixels; default 32). The
 *                bar is split into seven equal-width regions colored
 *                white/red/white/green/white/blue/white. Missing or
 *                non-numeric pos, or non-positive width, returns -1.
 *   "vbar"     - same as hbar rotated 90°: vertical bar (full image
 *                height, narrow along x), with "pos" measured along x
 *                and the bar split into seven equal-height regions
 *                with the same color sequence.
 *   "dramp"    - diagonal RGB ramp (R sweeps with x, G with y,
 *                B with x+y).
 *   "zoneplate"- centered radial cosine pattern; spatial frequency
 *                ramps from DC at the center to Nyquist at the longer
 *                edge. Useful for spotting scaling/aliasing artifacts.
 *
 * `opts` may be NULL: equivalent to passing a zero-initialised
 * pixpat_pattern_opts. That is the auto thread count (one worker per
 * online CPU, capped) and no pattern parameters.
 *
 * Returns 0 on success, -1 on failure — typically a NULL `dst`, an
 * unknown format name, zero-sized dimensions, or a color spec that is
 * not valid for `dst`. Strides and plane sizes are not validated
 * against the buffers; an undersized plane leads to undefined behavior.
 */
int pixpat_draw_pattern(const pixpat_buffer* dst,
                        const char* pattern,
                        const pixpat_pattern_opts* opts);

/*
 * Options for pixpat_convert().
 *
 *   num_threads - Worker-thread count. Zero selects a sensible default
 *              (one per online CPU, capped to a sane maximum); one runs
 *              single-threaded with no thread-spawn overhead; N > 1 uses
 *              exactly N workers. Negative values are rejected. Output
 *              is bit-identical regardless of the chosen count.
 */
typedef struct {
	int num_threads;
} pixpat_convert_opts;

/*
 * Convert pixel data from src into dst. Both buffers must have matching
 * width and height.
 *
 * A cross-color-kind conversion (RGB <-> YUV) uses the color spec of
 * the YUV buffer, whether it is the source or the destination. RGB to
 * RGB needs no color math. YUV to YUV with the same spec on both sides
 * repacks the samples unchanged.
 *
 * YUV to YUV with different rec or range re-encodes the samples. The
 * decode with the source spec and the encode with the destination spec
 * are composed into one matrix and offset, applied once per pixel.
 * Nothing clamps the intermediate values to the RGB gamut. A sample
 * outside the nominal range, such as a sub-black or super-white PLUGE
 * step, keeps its value if the destination range has room for it.
 *
 * Bayer sources are decoded with a 3x3 bilinear demosaic.
 *
 * `opts` may be NULL: equivalent to passing a zero-initialised
 * pixpat_convert_opts. That is the auto thread count (one worker per
 * online CPU, capped).
 *
 * Returns 0 on success, -1 on failure — typically a NULL buffer, an
 * unknown format name, dimensions that differ between the two buffers,
 * or a color spec that is not valid for one of the buffers.
 */
int pixpat_convert(const pixpat_buffer* dst,
                   const pixpat_buffer* src,
                   const pixpat_convert_opts* opts);

/*
 * Return non-zero if `format` is a known pixel-format name accepted by
 * pixpat_buffer::format, zero otherwise. Passing NULL returns zero.
 */
int pixpat_format_supported(const char* format);

/*
 * Return the number of pixel-format names known to the library. Use
 * with pixpat_format_name() to enumerate the formats.
 */
size_t pixpat_format_count(void);

/*
 * Return the name of the format at index `idx`, or NULL if `idx` is
 * out of range (>= pixpat_format_count()).
 *
 * The returned pointer references storage owned by the library and is
 * valid for the lifetime of the process; the caller must not free it.
 */
const char* pixpat_format_name(size_t idx);

/*
 * Return non-zero if `pattern` is a pattern name accepted by
 * pixpat_draw_pattern() in this build, zero otherwise. Passing NULL
 * returns zero, although pixpat_draw_pattern() takes NULL as the
 * default pattern.
 */
int pixpat_pattern_supported(const char* pattern);

/*
 * Return the number of pattern names accepted by this build of the
 * library. Use with pixpat_pattern_name() to enumerate the patterns.
 */
size_t pixpat_pattern_count(void);

/*
 * Return the name of the pattern at index `idx`, or NULL if `idx` is
 * out of range (>= pixpat_pattern_count()).
 *
 * The returned pointer references storage owned by the library and is
 * valid for the lifetime of the process; the caller must not free it.
 */
const char* pixpat_pattern_name(size_t idx);

/*
 * Return a description of this build of the library: one
 * "pixpat.<key>=<value>" line per item, newline-separated. The keys are
 * version, compiler, buildtype, optimization, debug, ndebug, lto,
 * cpp_args, profile and cpu_family. More may be added; readers must
 * ignore keys they do not know.
 *
 * The same text is stored verbatim in the library image, so it can be
 * read from the file without loading the library:
 *
 *     strings libpixpat.so | grep '^pixpat\.'
 *
 * The returned pointer references storage owned by the library and is
 * valid for the lifetime of the process; the caller must not free it.
 */
const char* pixpat_build_info(void);

#ifdef __cplusplus
}
#endif
