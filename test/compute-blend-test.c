/* wld: compute-blend-test.c
 *
 * Phase 3 integration check of the GFX9 compute blend through the public wld
 * API: blend_region compared with pixman on normal and scanout (shadow)
 * targets, interleaved SDMA fill/copy and compute blends, cache coherence
 * CPU -> compute -> SDMA -> CPU, formats, offsets, odd sizes, clip regions,
 * renderer clip and many source buffers (BO list > 64).  Runs the default
 * (WLD_AMDGPU_COMPUTE unset, expected compute on gfx90c), explicit =1 and
 * =0 fallback, and checks the destroy stats for blend_gpu/blend_cpu.  Needs
 * an AMD GPU with SDMA 4.x; exits 77 when there is no amdgpu context.
 */

#include "../wld.h"
#include "../drm.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t rng = 0x9e3779b97f4a7c15ull;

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
premul_pixel(int x, int y, int xrgb)
{
	uint32_t r, g, b, a;

	if (xrgb) {
		r = rnd() & 0xff;
		g = rnd() & 0xff;
		b = rnd() & 0xff;
		switch ((x + y * 3) & 3) {
		case 0: return (r << 16) | (g << 8) | b;
		case 1: return 0x12000000u | (r << 16) | (g << 8) | b;
		case 2: return 0xff000000u | (r << 16) | (g << 8) | b;
		default: return ((rnd() & 0xff) << 24) | (r << 16) |
		                (g << 8) | b;
		}
	}
	switch ((x + y * 3) & 3) {
	case 0: a = 0x00; break;
	case 1: a = 0x80; break;
	case 2: a = 0xff; break;
	default: a = rnd() & 0xff; break;
	}
	if (a == 0)
		return 0;
	r = rnd() % (a + 1);
	g = rnd() % (a + 1);
	b = rnd() % (a + 1);
	return (a << 24) | (r << 16) | (g << 8) | b;
}

static bool
paint_pattern(struct wld_buffer *b)
{
	uint32_t x, y;
	int xrgb = b->format == WLD_FORMAT_XRGB8888;

	if (!wld_map(b))
		return false;
	for (y = 0; y < b->height; ++y) {
		uint32_t *row = (uint32_t *)((uint8_t *)b->map +
		                             (size_t)y * b->pitch);
		for (x = 0; x < b->width; ++x)
			row[x] = premul_pixel((int)x, (int)y, xrgb);
	}
	wld_unmap(b);
	return true;
}

static bool
paint_color(struct wld_buffer *b, uint32_t color)
{
	uint32_t x, y;

	if (!wld_map(b))
		return false;
	for (y = 0; y < b->height; ++y) {
		uint32_t *row = (uint32_t *)((uint8_t *)b->map +
		                             (size_t)y * b->pitch);
		for (x = 0; x < b->width; ++x)
			row[x] = color;
	}
	wld_unmap(b);
	return true;
}

static bool
snapshot(struct wld_buffer *b, uint32_t *out)
{
	uint32_t y, pitch_px = b->pitch / 4;

	if (!wld_map(b))
		return false;
	for (y = 0; y < b->height; ++y)
		memcpy(out + (size_t)y * pitch_px,
		       (const uint8_t *)b->map + (size_t)y * b->pitch,
		       (size_t)b->width * 4);
	wld_unmap(b);
	return true;
}

static bool
compare_buf(struct wld_buffer *b, const uint32_t *exp, const char *what)
{
	uint32_t x, y, pitch_px = b->pitch / 4;
	bool ok = true;

	if (!wld_map(b)) {
		printf("%s: map failed\n", what);
		return false;
	}
	for (y = 0; y < b->height && ok; ++y) {
		const uint32_t *row = (const uint32_t *)
		    ((const uint8_t *)b->map + (size_t)y * b->pitch);
		for (x = 0; x < b->width; ++x) {
			if (row[x] != exp[(size_t)y * pitch_px + x]) {
				printf("%s: at %u,%u got %08x want %08x\n",
				       what, x, y, row[x],
				       exp[(size_t)y * pitch_px + x]);
				ok = false;
				break;
			}
		}
	}
	wld_unmap(b);
	return ok;
}

static void
ref_fill(uint32_t *dst, int pitch_px, int x, int y, int w, int h,
         uint32_t color)
{
	for (int row = 0; row < h; ++row)
		for (int col = 0; col < w; ++col)
			dst[(size_t)(y + row) * pitch_px + (x + col)] = color;
}

static void
ref_copy(uint32_t *dst, int dpitch, int dx, int dy,
         const uint32_t *src, int spitch, int sx, int sy, int w, int h)
{
	for (int row = 0; row < h; ++row)
		memmove(dst + (size_t)(dy + row) * dpitch + dx,
		        src + (size_t)(sy + row) * spitch + sx,
		        (size_t)w * 4);
}

static void
ref_blend(uint32_t *dst, int dpitch_px, int dw, int dh,
          const uint32_t *src, int spitch_px, int sw, int sh,
          uint32_t sfmt, uint32_t dfmt,
          int32_t dx, int32_t dy, pixman_region32_t *region,
          const pixman_box32_t *clipbox)
{
	pixman_image_t *si = pixman_image_create_bits(
	    pfmt(sfmt), sw, sh, (uint32_t *)(uintptr_t)src, spitch_px * 4);
	pixman_image_t *di = pixman_image_create_bits(
	    pfmt(dfmt), dw, dh, dst, dpitch_px * 4);
	pixman_region32_t clip;
	pixman_box32_t *extents;

	pixman_region32_init(&clip);
	pixman_region32_copy(&clip, region);
	pixman_region32_translate(&clip, dx, dy);
	pixman_region32_intersect_rect(&clip, &clip, 0, 0, dw, dh);
	if (clipbox) {
		pixman_region32_t c;

		pixman_region32_init_with_extents(&c, clipbox);
		pixman_region32_intersect(&clip, &clip, &c);
		pixman_region32_fini(&c);
	}
	extents = pixman_region32_extents(region);
	pixman_image_set_clip_region32(di, &clip);
	pixman_image_composite32(PIXMAN_OP_OVER, si, NULL, di,
	                         extents->x1, extents->y1, 0, 0,
	                         extents->x1 + dx, extents->y1 + dy,
	                         extents->x2 - extents->x1,
	                         extents->y2 - extents->y1);
	pixman_image_unref(si);
	pixman_image_unref(di);
	pixman_region32_fini(&clip);
}

/* One blend compared against pixman, on a normal GTT target. */
static bool
blend_case(struct wld_context *ctx, struct wld_renderer *renderer,
           const char *name, int dw, int dh, int sw, int sh,
           uint32_t dfmt, uint32_t sfmt, int dx, int dy,
           int nclip, const pixman_box32_t *clipboxes,
           const pixman_box32_t *renderer_clip, int clip_region_extra)
{
	struct wld_buffer *dst = NULL, *src = NULL;
	uint32_t *ref = NULL, *sp = NULL, *dcopy = NULL;
	int dpitch, spitch;
	pixman_region32_t region;
	bool ok = false;

	dst = wld_create_buffer(ctx, dw, dh, dfmt, WLD_FLAG_MAP);
	src = wld_create_buffer(ctx, sw, sh, sfmt, WLD_FLAG_MAP);
	if (!dst || !src || !paint_color(dst, 0xff102030) ||
	    !paint_pattern(src)) {
		printf("%s: setup failed\n", name);
		goto out;
	}
	dpitch = dst->pitch / 4;
	spitch = src->pitch / 4;
	ref = calloc((size_t)dpitch * dh, 4);
	sp = calloc((size_t)spitch * sh, 4);
	dcopy = calloc((size_t)spitch * sh, 4);
	if (!ref || !sp || !dcopy) {
		printf("%s: out of memory\n", name);
		goto out;
	}
	wld_set_target_buffer(renderer, dst);
	wld_fill_rectangle(renderer, 0xff102030, 0, 0, dw, dh);
	if (!snapshot(dst, ref) || !snapshot(src, sp))
		goto out;
	memcpy(dcopy, sp, (size_t)spitch * sh * 4);

	pixman_region32_init(&region);
	if (nclip == 0) {
		pixman_region32_init_rect(&region, 0, 0, sw, sh);
	} else {
		for (int i = 0; i < nclip; ++i) {
			pixman_region32_t tmp;

			pixman_region32_init_rect(&tmp, clipboxes[i].x1,
			                          clipboxes[i].y1,
			                          clipboxes[i].x2 - clipboxes[i].x1,
			                          clipboxes[i].y2 - clipboxes[i].y1);
			pixman_region32_union(&region, &region, &tmp);
			pixman_region32_fini(&tmp);
		}
		if (clip_region_extra) {
			pixman_region32_t tmp;

			pixman_region32_init_rect(&tmp, -10, -5,
			                          sw + 30, sh + 20);
			pixman_region32_union(&region, &region, &tmp);
			pixman_region32_fini(&tmp);
		}
	}
	ref_blend(ref, dpitch, dw, dh, sp, spitch, sw, sh, sfmt, dfmt,
	          dx, dy, &region, renderer_clip);
	if (renderer_clip)
		wld_set_clip(renderer, renderer_clip);
	wld_blend_region(renderer, src, dx, dy, &region);
	if (renderer_clip)
		wld_set_clip(renderer, NULL);
	wld_flush(renderer);
	pixman_region32_fini(&region);

	if (!compare_buf(dst, ref, name))
		goto out;
	/* source buffer must not have been modified */
	{
		uint32_t *after = calloc((size_t)spitch * sh, 4);

		if (!after || !snapshot(src, after))
			goto out;
		if (memcmp(after, dcopy, (size_t)spitch * sh * 4) != 0) {
			printf("%s: source buffer modified\n", name);
			free(after);
			goto out;
		}
		free(after);
	}
	ok = true;
out:
	free(ref);
	free(sp);
	free(dcopy);
	if (src)
		wld_buffer_unreference(src);
	if (dst)
		wld_buffer_unreference(dst);
	return ok;
}

static bool
test_interleaved(struct wld_context *ctx, struct wld_renderer *renderer)
{
	const int W = 60, H = 20;
	struct wld_buffer *dst, *src, *pat;
	uint32_t *ref, *sp, *pp, *dcopy;
	int dp, spx, ppx;
	pixman_region32_t r1, r2, r3;
	bool ok = false;

	dst = wld_create_buffer(ctx, W, H, WLD_FORMAT_ARGB8888, WLD_FLAG_MAP);
	src = wld_create_buffer(ctx, 40, 14, WLD_FORMAT_ARGB8888, WLD_FLAG_MAP);
	pat = wld_create_buffer(ctx, 20, 10, WLD_FORMAT_ARGB8888, WLD_FLAG_MAP);
	if (!dst || !src || !pat || !paint_pattern(src) || !paint_pattern(pat)) {
		printf("interleaved: setup failed\n");
		return false;
	}
	dp = dst->pitch / 4;
	spx = src->pitch / 4;
	ppx = pat->pitch / 4;
	ref = calloc((size_t)dp * H, 4);
	sp = calloc((size_t)spx * 14, 4);
	pp = calloc((size_t)ppx * 10, 4);
	dcopy = calloc((size_t)spx * 14, 4);
	if (!ref || !sp || !pp || !dcopy)
		goto out;
	if (!snapshot(src, sp) || !snapshot(pat, pp))
		goto out;
	memcpy(dcopy, sp, (size_t)spx * 14 * 4);

	wld_set_target_buffer(renderer, dst);
	/* SDMA fill */
	wld_fill_rectangle(renderer, 0xff800000, 0, 0, W, H);
	ref_fill(ref, dp, 0, 0, W, H, 0xff800000);
	/* compute blend */
	pixman_region32_init_rect(&r1, 0, 0, 40, 14);
	wld_blend_region(renderer, src, 3, 2, &r1);
	ref_blend(ref, dp, W, H, sp, spx, 40, 14, WLD_FORMAT_ARGB8888,
	          WLD_FORMAT_ARGB8888, 3, 2, &r1, NULL);
	pixman_region32_fini(&r1);
	/* SDMA fill overlapping the blended area */
	wld_fill_rectangle(renderer, 0xff00a000, 10, 5, 18, 7);
	ref_fill(ref, dp, 10, 5, 18, 7, 0xff00a000);
	/* compute blend over the fill */
	pixman_region32_init_rect(&r2, 0, 0, 25, 9);
	wld_blend_region(renderer, src, 8, 4, &r2);
	ref_blend(ref, dp, W, H, sp, spx, 40, 14, WLD_FORMAT_ARGB8888,
	          WLD_FORMAT_ARGB8888, 8, 4, &r2, NULL);
	pixman_region32_fini(&r2);
	/* SDMA copy */
	wld_copy_rectangle(renderer, pat, 30, 3, 0, 0, 20, 10);
	ref_copy(ref, dp, 30, 3, pp, ppx, 0, 0, 20, 10);
	/* compute blend over the copy */
	pixman_region32_init_rect(&r3, 5, 2, 30, 8);
	wld_blend_region(renderer, src, 20, 1, &r3);
	ref_blend(ref, dp, W, H, sp, spx, 40, 14, WLD_FORMAT_ARGB8888,
	          WLD_FORMAT_ARGB8888, 20, 1, &r3, NULL);
	pixman_region32_fini(&r3);
	wld_flush(renderer);
	if (!compare_buf(dst, ref, "interleaved"))
		goto out;
	{
		uint32_t *after = calloc((size_t)spx * 14, 4);

		if (!after || !snapshot(src, after))
			goto out;
		if (memcmp(after, dcopy, (size_t)spx * 14 * 4) != 0) {
			printf("interleaved: source modified\n");
			free(after);
			goto out;
		}
		free(after);
	}
	ok = true;
out:
	free(ref); free(sp); free(pp); free(dcopy);
	wld_buffer_unreference(pat);
	wld_buffer_unreference(src);
	wld_buffer_unreference(dst);
	return ok;
}

static bool
test_shadow(struct wld_context *ctx, struct wld_renderer *renderer,
            const char *mode)
{
	const uint32_t W = 32, H = 16;
	struct wld_buffer *s = NULL, *real = NULL, *src = NULL, *pat = NULL;
	uint32_t *ref = NULL, *sp = NULL, *pp = NULL, *pre = NULL;
	int dp, spx, ppx;
	pixman_region32_t region;
	union wld_object object;
	int pfd;
	bool ok = false;

	setenv("WLD_AMDGPU_SCANOUT", mode, 1);
	s = wld_create_buffer(ctx, W, H, WLD_FORMAT_ARGB8888,
	                      WLD_DRM_FLAG_SCANOUT);
	src = wld_create_buffer(ctx, 20, 10, WLD_FORMAT_ARGB8888, WLD_FLAG_MAP);
	pat = wld_create_buffer(ctx, 16, 8, WLD_FORMAT_ARGB8888, WLD_FLAG_MAP);
	if (!s || !src || !pat || !paint_pattern(src) || !paint_pattern(pat)) {
		printf("shadow %s: setup failed\n", mode);
		goto out;
	}
	if (!wld_export(s, WLD_DRM_OBJECT_PRIME_FD, &object)) {
		printf("shadow %s: export failed\n", mode);
		goto out;
	}
	pfd = object.i;
	object.i = pfd;
	real = wld_import_buffer(ctx, WLD_DRM_OBJECT_PRIME_FD, object, W, H,
	                         WLD_FORMAT_ARGB8888, s->pitch);
	close(pfd);
	if (!real) {
		printf("shadow %s: import failed\n", mode);
		goto out;
	}
	dp = s->pitch / 4;
	spx = src->pitch / 4;
	ppx = pat->pitch / 4;
	ref = calloc((size_t)dp * H, 4);
	sp = calloc((size_t)spx * 10, 4);
	pp = calloc((size_t)ppx * 8, 4);
	pre = calloc((size_t)dp * H, 4);
	if (!ref || !sp || !pp || !pre)
		goto out;
	if (!snapshot(src, sp) || !snapshot(pat, pp))
		goto out;
	wld_set_target_buffer(renderer, s);
	wld_fill_rectangle(renderer, 0xff101010, 0, 0, W, H);
	ref_fill(ref, dp, 0, 0, W, H, 0xff101010);
	wld_copy_rectangle(renderer, pat, 4, 1, 0, 0, 12, 6);
	ref_copy(ref, dp, 4, 1, pp, ppx, 0, 0, 12, 6);
	if (!snapshot(s, pre)) /* flushes fill+copy, keeps the target */
		goto out;
	pixman_region32_init_rects(&region, (pixman_box32_t[]){
		{ 0, 0, 8, 4 }, { 10, 5, 18, 9 } }, 2);
	wld_blend_region(renderer, src, 12, 2, &region);
	ref_blend(ref, dp, W, H, sp, spx, 20, 10, WLD_FORMAT_ARGB8888,
	          WLD_FORMAT_ARGB8888, 12, 2, &region, NULL);
	pixman_region32_fini(&region);
	wld_flush(renderer);
	if (!compare_buf(s, ref, mode[0] == 'v' ? "shadow_vram" : "shadow_uswc"))
		goto out;
	if (!compare_buf(real, ref, "shadow_real"))
		goto out;
	if (memcmp(pre, ref, (size_t)dp * H * 4) == 0) {
		printf("shadow %s: blend changed nothing\n", mode);
		goto out;
	}
	ok = true;
out:
	unsetenv("WLD_AMDGPU_SCANOUT");
	free(ref); free(sp); free(pp); free(pre);
	if (real) wld_buffer_unreference(real);
	if (pat) wld_buffer_unreference(pat);
	if (src) wld_buffer_unreference(src);
	if (s) wld_buffer_unreference(s);
	return ok;
}

static bool
test_many_sources(struct wld_context *ctx, struct wld_renderer *renderer)
{
	enum { N = 70, W = 16, H = 12 };
	struct wld_buffer *dst, *src[N];
	uint32_t *ref, *sp[N];
	int dp, spx = 0;
	pixman_region32_t region;
	bool ok = false;

	memset(src, 0, sizeof src);
	memset(sp, 0, sizeof sp);
	/* Create, paint and snapshot all sources BEFORE queueing the target
	 * work: mapping a source flushes the context, so doing it here keeps
	 * the 70 blends in one compute batch (with the BO list limit forcing
	 * a flush after 62 sources). */
	for (int i = 0; i < N; ++i) {
		uint32_t a = (i % 3 == 0) ? 0x40 :
		             (i % 3 == 1) ? 0x80 : 0xff;
		uint32_t c;

		src[i] = wld_create_buffer(ctx, 8, 8, WLD_FORMAT_ARGB8888,
		                           WLD_FLAG_MAP);
		if (!src[i])
			goto out;
		c = (a << 24) | ((a * ((i * 37) & 0xff) / 255) << 16) |
		    ((a * ((i * 53) & 0xff) / 255) << 8) |
		    (a * ((i * 71) & 0xff) / 255);
		if (!paint_color(src[i], c))
			goto out;
		spx = src[i]->pitch / 4;
		sp[i] = calloc((size_t)spx * 8, 4);
		if (!sp[i] || !snapshot(src[i], sp[i]))
			goto out;
	}
	dst = wld_create_buffer(ctx, W, H, WLD_FORMAT_ARGB8888, WLD_FLAG_MAP);
	if (!dst)
		return false;
	dp = dst->pitch / 4;
	ref = calloc((size_t)dp * H, 4);
	if (!ref)
		goto out;
	wld_set_target_buffer(renderer, dst);
	wld_fill_rectangle(renderer, 0xff223344, 0, 0, W, H);
	ref_fill(ref, dp, 0, 0, W, H, 0xff223344);
	pixman_region32_init_rect(&region, 0, 0, 8, 8);
	for (int i = 0; i < N; ++i) {
		wld_blend_region(renderer, src[i], (i * 3) % (W - 8),
		                 (i * 5) % (H - 8), &region);
		ref_blend(ref, dp, W, H, sp[i], spx, 8, 8, WLD_FORMAT_ARGB8888,
		          WLD_FORMAT_ARGB8888, (i * 3) % (W - 8),
		          (i * 5) % (H - 8), &region, NULL);
	}
	pixman_region32_fini(&region);
	wld_flush(renderer);
	if (!compare_buf(dst, ref, "many_sources"))
		goto out;
	ok = true;
out:
	free(ref);
	for (int i = 0; i < N; ++i) {
		free(sp[i]);
		if (src[i])
			wld_buffer_unreference(src[i]);
	}
	if (dst)
		wld_buffer_unreference(dst);
	return ok;
}

static void
destroy_with_stats(struct wld_context *context, int want_gpu, unsigned *pass,
                   unsigned *fail, const char *kind)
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
	unsigned pass = 0, fail = 0;
	bool ok;
	int fd;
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
		printf("skip: no amdgpu SDMA 4.x context\n");
		close(fd);
		return 77;
	}
	renderer = wld_create_renderer(context);
	if (!renderer) {
		wld_destroy_context(context);
		close(fd);
		return 1;
	}
	printf("=== compute blend integration, WLD_AMDGPU_COMPUTE=%s ===\n",
	       mode < 0 ? "unset (default)" : mode ? "1" : "0");

	/* formats, odd sizes, offsets, clips, renderer clip */
	{
		struct { const char *name; int dw, dh, sw, sh; uint32_t df, sf;
		         int dx, dy; } cases[] = {
			{ "ar_ar_63x17", 96, 32, 80, 28, WLD_FORMAT_ARGB8888,
			  WLD_FORMAT_ARGB8888, 7, 4 },
			{ "ar_xr_63x17", 96, 32, 80, 28, WLD_FORMAT_XRGB8888,
			  WLD_FORMAT_ARGB8888, 7, 4 },
			{ "xr_ar_63x17", 96, 32, 80, 28, WLD_FORMAT_ARGB8888,
			  WLD_FORMAT_XRGB8888, 7, 4 },
			{ "xr_xr_63x17", 96, 32, 80, 28, WLD_FORMAT_XRGB8888,
			  WLD_FORMAT_XRGB8888, 7, 4 },
			{ "ar_ar_1x1", 4, 4, 4, 4, WLD_FORMAT_ARGB8888,
			  WLD_FORMAT_ARGB8888, 1, 1 },
			{ "ar_ar_65x3", 72, 8, 70, 8, WLD_FORMAT_ARGB8888,
			  WLD_FORMAT_ARGB8888, 3, 2 },
			{ "ar_xr_127x2", 132, 6, 130, 6, WLD_FORMAT_XRGB8888,
			  WLD_FORMAT_ARGB8888, 2, 1 },
		};

		for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
			ok = blend_case(context, renderer, cases[i].name,
			                cases[i].dw, cases[i].dh,
			                cases[i].sw, cases[i].sh,
			                cases[i].df, cases[i].sf,
			                cases[i].dx, cases[i].dy,
			                0, NULL, NULL, 0);
			if (ok) ++pass; else ++fail;
		}
	}
	/* clip regions: two rects, region outside source/target, renderer clip */
	{
		pixman_box32_t two[2] = { { 2, 1, 22, 12 }, { 30, 14, 55, 25 } };
		pixman_box32_t one[1] = { { 10, 6, 45, 20 } };
		pixman_box32_t rclip = { 8, 4, 40, 18 };

		ok = blend_case(context, renderer, "clip_two", 60, 30, 50, 26,
		                WLD_FORMAT_ARGB8888, WLD_FORMAT_ARGB8888,
		                5, 3, 2, two, NULL, 0);
		if (ok) ++pass; else ++fail;
		ok = blend_case(context, renderer, "clip_region_extra", 60, 30,
		                50, 26, WLD_FORMAT_ARGB8888,
		                WLD_FORMAT_ARGB8888, -4, -2, 1, one, NULL, 1);
		if (ok) ++pass; else ++fail;
		ok = blend_case(context, renderer, "renderer_clip", 60, 30,
		                50, 26, WLD_FORMAT_ARGB8888,
		                WLD_FORMAT_ARGB8888, 4, 2, 0, NULL, &rclip, 0);
		if (ok) ++pass; else ++fail;
	}
	ok = test_interleaved(context, renderer);
	if (ok) ++pass; else ++fail;
	ok = test_many_sources(context, renderer);
	if (ok) ++pass; else ++fail;
	if (compute_on) {
		ok = test_shadow(context, renderer, "uswc");
		if (ok) ++pass; else ++fail;
		ok = test_shadow(context, renderer, "vram");
		if (ok) ++pass; else ++fail;
	}
	wld_destroy_renderer(renderer);
	destroy_with_stats(context, compute_on, &pass, &fail, "blend");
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
