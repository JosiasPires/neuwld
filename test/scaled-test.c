/* wld: scaled-test.c
 *
 * Phase 4 check of GFX9 compute blend_scaled() through the public wld API:
 * compare the target buffer byte-for-byte with a direct pixman reference
 * using the same scaled_transform(), PIXMAN_FILTER_BILINEAR and
 * PIXMAN_OP_OVER.  ARGB destinations compare all 32 bits; XRGB destinations
 * compare RGB only (mask 0x00ffffff).  Covers upscaling, downscaling,
 * fractional source rectangles, clipping (target, renderer clip, source
 * odd sizes, 1x1, ARGB/XRGB format combinations, the default (env unset,
 * expected on gfx90c), explicit =1 and =0 fallback, with destroy stats
 * checking scaled_gpu/scaled_cpu.  Exits 77 without an amdgpu context.
 */

#include "../wld.h"
#include "../drm.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t rng = 0xd1b54a32d192ed03ull;

static uint32_t
rnd(void)
{
	rng = rng * 6364136223846793005ull + 1442695040888963407ull;
	return (uint32_t)(rng >> 32);
}

static pixman_format_code_t
pfmt(uint32_t f)
{
	return f == WLD_FORMAT_XRGB8888 ? PIXMAN_x8r8g8b8 : PIXMAN_a8r8g8b8;
}

static uint32_t
pixel(int xrgb)
{
	uint32_t r = rnd() & 0xff, g = rnd() & 0xff, b = rnd() & 0xff;
	uint32_t a = (rnd() % 4 == 0) ? 0 : (rnd() % 4 == 1) ? 0x80 :
	             (rnd() % 4 == 2) ? 0xff : (rnd() & 0xff);

	if (xrgb)
		return ((rnd() & 0xff) << 24) | (r << 16) | (g << 8) | b;
	if (!a)
		return 0;
	r %= a + 1; g %= a + 1; b %= a + 1;
	return (a << 24) | (r << 16) | (g << 8) | b;
}

static bool
paint(struct wld_buffer *b, bool background)
{
	if (!wld_map(b))
		return false;
	for (uint32_t y = 0; y < b->height; ++y) {
		uint32_t *row = (uint32_t *)((uint8_t *)b->map +
		                             (size_t)y * b->pitch);
		for (uint32_t x = 0; x < b->width; ++x)
			row[x] = background ? (0xff102030u ^ (x * 0x010101u) ^
			                       (y * 0x000101u))
			                    : pixel(b->format == WLD_FORMAT_XRGB8888);
	}
	wld_unmap(b);
	return true;
}

static bool
snapshot(struct wld_buffer *b, uint32_t *out)
{
	size_t pitch_px = b->pitch / 4;

	if (!wld_map(b))
		return false;
	for (uint32_t y = 0; y < b->height; ++y)
		memcpy(out + (size_t)y * pitch_px,
		       (const uint8_t *)b->map + (size_t)y * b->pitch,
		       (size_t)b->width * 4);
	wld_unmap(b);
	return true;
}

static bool
compare_mask(struct wld_buffer *b, const uint32_t *exp, uint32_t mask,
             const char *what)
{
	size_t pitch_px = b->pitch / 4;

	if (!wld_map(b))
		return false;
	for (uint32_t y = 0; y < b->height; ++y) {
		const uint32_t *row = (const uint32_t *)
		    ((const uint8_t *)b->map + (size_t)y * b->pitch);
		for (uint32_t x = 0; x < b->width; ++x) {
			uint32_t got = row[x], want = exp[(size_t)y * pitch_px + x];
			if ((got & mask) != (want & mask)) {
				printf("%s: at %u,%u got %08x want %08x mask %08x\n",
				       what, x, y, got, want, mask);
				wld_unmap(b);
				return false;
			}
		}
	}
	wld_unmap(b);
	return true;
}

/* Same transform as wld-private.h scaled_transform(). */
static void
make_transform(pixman_transform_t *t, const struct wld_rect *dst,
               const struct wld_frect *src)
{
	double sx = src->width / (double)dst->width;
	double sy = src->height / (double)dst->height;
	double ox = src->x + sx / 2 - 0.5;
	double oy = src->y + sy / 2 - 0.5;

	pixman_transform_init_identity(t);
	t->matrix[0][0] = (int32_t)(sx * 65536.0);
	t->matrix[1][1] = (int32_t)(sy * 65536.0);
	t->matrix[0][2] = (int32_t)(ox * 65536.0);
	t->matrix[1][2] = (int32_t)(oy * 65536.0);
}

/* Direct pixman reference with the same clipping as wld_blend_scaled(). */
static void
ref_scaled(uint32_t *dst, int dw, int dh, int dpitch, uint32_t dfmt,
           const uint32_t *src, int sw, int sh, int spitch, uint32_t sfmt,
           const struct wld_rect *dr, const struct wld_frect *sr,
           const pixman_box32_t *rclip)
{
	pixman_image_t *si = pixman_image_create_bits(pfmt(sfmt), sw, sh,
	                                              (uint32_t *)(uintptr_t)src,
	                                              spitch);
	pixman_image_t *di = pixman_image_create_bits(pfmt(dfmt), dw, dh,
	                                              dst, dpitch);
	pixman_transform_t t;
	pixman_region32_t clip;

	make_transform(&t, dr, sr);
	pixman_region32_init_rect(&clip, dr->x, dr->y, dr->width, dr->height);
	pixman_region32_intersect_rect(&clip, &clip, 0, 0, dw, dh);
	if (rclip) {
		pixman_region32_t c;

		pixman_region32_init_with_extents(&c, rclip);
		pixman_region32_intersect(&clip, &clip, &c);
		pixman_region32_fini(&c);
	}
	pixman_image_set_clip_region32(di, &clip);
	pixman_image_set_transform(si, &t);
	pixman_image_set_filter(si, PIXMAN_FILTER_BILINEAR, NULL, 0);
	pixman_image_composite32(PIXMAN_OP_OVER, si, NULL, di, 0, 0, 0, 0,
	                         dr->x, dr->y, dr->width, dr->height);
	pixman_image_unref(si);
	pixman_image_unref(di);
	pixman_region32_fini(&clip);
}

static bool
scaled_case(struct wld_context *ctx, struct wld_renderer *renderer,
            const char *name, int dw, int dh, int sw, int sh,
            uint32_t dfmt, uint32_t sfmt, struct wld_rect dr,
            struct wld_frect sr, const pixman_box32_t *rclip)
{
	struct wld_buffer *dst = NULL, *src = NULL;
	uint32_t *d0 = NULL, *sp = NULL, *ref = NULL;
	bool ok = false;

	dst = wld_create_buffer(ctx, dw, dh, dfmt, WLD_FLAG_MAP);
	src = wld_create_buffer(ctx, sw, sh, sfmt, WLD_FLAG_MAP);
	if (!dst || !src || !paint(dst, true) || !paint(src, false))
		goto out;
	d0 = calloc((size_t)dst->pitch / 4 * dh, 4);
	sp = calloc((size_t)src->pitch / 4 * sh, 4);
	ref = calloc((size_t)dst->pitch / 4 * dh, 4);
	if (!d0 || !sp || !ref || !snapshot(dst, d0) || !snapshot(src, sp))
		goto out;
	memcpy(ref, d0, (size_t)dst->pitch / 4 * dh * 4);
	ref_scaled(ref, dw, dh, dst->pitch, dfmt, sp, sw, sh, src->pitch, sfmt,
	           &dr, &sr, rclip);

	wld_set_target_buffer(renderer, dst);
	if (rclip)
		wld_set_clip(renderer, rclip);
	wld_blend_scaled(renderer, src, &dr, &sr);
	if (rclip)
		wld_set_clip(renderer, NULL);
	wld_flush(renderer);
	ok = compare_mask(dst, ref, dfmt == WLD_FORMAT_XRGB8888
	                  ? 0x00ffffffu : 0xffffffffu, name);
out:
	free(d0); free(sp); free(ref);
	if (dst) wld_buffer_unreference(dst);
	if (src) wld_buffer_unreference(src);
	return ok;
}

static void
destroy_with_stats(struct wld_context *context, int want_gpu, int *pass,
                   int *fail, const char *kind)
{
	char buf[4096];
	FILE *tmp = tmpfile();
	int saved = -1, n;
	unsigned calls = 0, gpu = 0, cpu = 0;
	char *p;

	if (tmp) {
		saved = dup(STDERR_FILENO);
		setenv("WLD_AMDGPU_STATS", "1", 1);
		dup2(fileno(tmp), STDERR_FILENO);
	}
	wld_destroy_context(context);
	if (!tmp) {
		printf("stats check (%s): tmpfile failed\n", kind);
		++*fail;
		return;
	}
	fflush(stderr);
	if (saved >= 0) {
		dup2(saved, STDERR_FILENO);
		close(saved);
	}
	lseek(fileno(tmp), 0, SEEK_SET);
	n = read(fileno(tmp), buf, sizeof(buf) - 1);
	if (n < 0)
		n = 0;
	buf[n] = 0;
	fclose(tmp);
	if (strcmp(kind, "scaled") == 0) {
		p = strstr(buf, "scaled_calls=");
		if (p)
			sscanf(p, "scaled_calls=%u scaled_gpu=%u scaled_cpu=%u",
			       &calls, &gpu, &cpu);
	} else {
		p = strstr(buf, "blend_calls=");
		if (p)
			sscanf(p, "blend_calls=%u gpu=%u cpu=%u", &calls, &gpu, &cpu);
	}
	if (calls == 0 || (want_gpu ? (gpu == 0 || cpu != 0) : (gpu != 0 || cpu == 0))) {
		printf("stats check (%s want_gpu=%d): calls=%u gpu=%u cpu=%u\n",
		       kind, want_gpu, calls, gpu, cpu);
		++*fail;
	} else {
		++*pass;
	}
}

static int
run_with_env(int mode)
{
	struct wld_context *context;
	struct wld_renderer *renderer;
	int fd, pass = 0, fail = 0;
	int compute_on = mode != 0;

	setenv("WLD_DRM_DRIVER", "amdgpu", 1);
	if (mode < 0)
		unsetenv("WLD_AMDGPU_COMPUTE");
	else
		setenv("WLD_AMDGPU_COMPUTE", mode ? "1" : "0", 1);
	/* These tests exercise the compute path even for small test areas; the
	 * production min-pixel threshold is tested by the Phase 5 scenes. */
	setenv("WLD_AMDGPU_MIN_PIXELS", "0", 1);
	setenv("WLD_AMDGPU_SCALED_MIN_PIXELS", "0", 1);
	fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		printf("skip: %s\n", strerror(errno));
		return 77;
	}
	context = wld_drm_create_context(fd);
	if (!context || wld_drm_is_dumb(context)) {
		printf("skip: no amdgpu context\n");
		close(fd);
		return 77;
	}
	renderer = wld_create_renderer(context);
	if (!renderer) {
		wld_destroy_context(context);
		close(fd);
		return 1;
	}
	printf("=== scaled blend, WLD_AMDGPU_COMPUTE=%s ===\n",
	       mode < 0 ? "unset (default)" : mode ? "1" : "0");

	struct {
		const char *name; int dw, dh, sw, sh;
		uint32_t df, sf; struct wld_rect dr; struct wld_frect sr;
		pixman_box32_t rc; int has_clip, has_rclip;
	} cases[] = {
		{ "ar_ar_up_2x", 64, 48, 32, 24, WLD_FORMAT_ARGB8888,
		  WLD_FORMAT_ARGB8888, { 0, 0, 64, 48 },
		  { 0, 0, 32, 24 }, {0}, 0, 0 },
		{ "ar_ar_down_2x", 16, 12, 32, 24, WLD_FORMAT_ARGB8888,
		  WLD_FORMAT_ARGB8888, { 0, 0, 16, 12 },
		  { 0, 0, 32, 24 }, {0}, 0, 0 },
		{ "ar_ar_frac", 50, 33, 37, 29, WLD_FORMAT_ARGB8888,
		  WLD_FORMAT_ARGB8888, { 3, 2, 41, 27 },
		  { 1.5, 2.25, 21.5, 17.75 }, {0}, 0, 0 },
		{ "ar_xr_frac", 50, 33, 37, 29, WLD_FORMAT_XRGB8888,
		  WLD_FORMAT_ARGB8888, { 3, 2, 41, 27 },
		  { 1.5, 2.25, 21.5, 17.75 }, {0}, 0, 0 },
		{ "xr_ar_frac", 50, 33, 37, 29, WLD_FORMAT_ARGB8888,
		  WLD_FORMAT_XRGB8888, { 3, 2, 41, 27 },
		  { 1.5, 2.25, 21.5, 17.75 }, {0}, 0, 0 },
		{ "xr_xr_frac", 50, 33, 37, 29, WLD_FORMAT_XRGB8888,
		  WLD_FORMAT_XRGB8888, { 3, 2, 41, 27 },
		  { 1.5, 2.25, 21.5, 17.75 }, {0}, 0, 0 },
		{ "ar_ar_odd_1x1", 3, 3, 5, 4, WLD_FORMAT_ARGB8888,
		  WLD_FORMAT_ARGB8888, { 1, 1, 1, 1 },
		  { 2.5, 1.5, 1.0, 1.0 }, {0}, 0, 0 },
		{ "ar_ar_clip", 60, 30, 50, 26, WLD_FORMAT_ARGB8888,
		  WLD_FORMAT_ARGB8888, { 4, 2, 40, 24 },
		  { 2, 3, 30, 18 }, { 10, 6, 38, 22 }, 0, 1 },
		{ "xr_xr_rclip", 60, 30, 50, 26, WLD_FORMAT_XRGB8888,
		  WLD_FORMAT_XRGB8888, { -3, -2, 44, 26 },
		  { 1.25, 2.5, 28.5, 19.25 }, { 8, 4, 40, 20 }, 0, 1 },
		{ "ar_ar_src_outside", 40, 30, 20, 16, WLD_FORMAT_ARGB8888,
		  WLD_FORMAT_ARGB8888, { 0, 0, 40, 30 },
		  { -3.5, -2.5, 27.25, 21.75 }, {0}, 0, 0 },
		{ "ar_xr_offscreen", 48, 32, 24, 18, WLD_FORMAT_XRGB8888,
		  WLD_FORMAT_ARGB8888, { -6, -4, 36, 28 },
		  { 1.0, 2.0, 20.0, 14.0 }, {0}, 0, 0 },
		{ "ar_ar_same_size", 33, 21, 33, 21, WLD_FORMAT_ARGB8888,
		  WLD_FORMAT_ARGB8888, { 2, 3, 33, 21 },
		  { 4.0, 1.0, 33.0, 21.0 }, {0}, 0, 0 },
	};
	for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
		bool ok = scaled_case(context, renderer, cases[i].name,
		                      cases[i].dw, cases[i].dh,
		                      cases[i].sw, cases[i].sh,
		                      cases[i].df, cases[i].sf,
		                      cases[i].dr, cases[i].sr,
		                      cases[i].has_rclip ? &cases[i].rc : NULL);
		if (ok) ++pass; else ++fail;
	}
	wld_destroy_renderer(renderer);
	destroy_with_stats(context, compute_on, &pass, &fail, "scaled");
	close(fd);
	printf("%s: %u passed, %u failed\n",
	       mode < 0 ? "compute-default" : compute_on ? "compute" : "cpu-fallback",
	       pass, fail);
	return fail ? 1 : 0;
}

int
main(void)
{
	int r;

	setvbuf(stdout, NULL, _IONBF, 0);
	r = run_with_env(-1);
	if (r == 77)
		return 77;
	if (r != 0)
		return r;
	r = run_with_env(1);
	if (r != 0)
		return r;
	return run_with_env(0);
}
