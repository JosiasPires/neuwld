/* wld: amdgpu_backend_test.c
 *
 * Phase 2 check of the amdgpu SDMA backend through the public wld API:
 * buffers, fills, copies (including a self-overlapping scroll), the CPU
 * blend path and mapping.  Needs an AMD GPU with SDMA 4.x; exits 77 (which
 * meson reports as a skip) when there is no amdgpu context.
 */

#include "../wld.h"
#include "../drm.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define W 60
#define H 20

static uint32_t
pixel(uint32_t x, uint32_t y)
{
	return 0xff000000u | ((y & 0xff) << 16) | ((x & 0xff) << 8) |
	       ((x + y) & 0xff);
}

static bool
check_pixels(const char *what, struct wld_buffer *buffer,
             const uint32_t *expected)
{
	uint32_t x, y;
	bool ok = true;

	if (!wld_map(buffer)) {
		printf("%s: wld_map failed\n", what);
		return false;
	}
	for (y = 0; y < H && ok; ++y) {
		const uint32_t *row = (const uint32_t *)
		    ((const uint8_t *)buffer->map + (size_t)y * buffer->pitch);

		for (x = 0; x < W; ++x)
			if (row[x] != expected[y * W + x]) {
				printf("%s: at %u,%u got %08x want %08x\n",
				       what, x, y, row[x],
				       expected[y * W + x]);
				ok = false;
				break;
			}
	}
	wld_unmap(buffer);
	return ok;
}

static bool
paint_cpu(struct wld_buffer *buffer, uint32_t color)
{
	uint32_t x, y;

	if (!wld_map(buffer))
		return false;
	for (y = 0; y < H; ++y) {
		uint32_t *row = (uint32_t *)
		    ((uint8_t *)buffer->map + (size_t)y * buffer->pitch);
		for (x = 0; x < W; ++x)
			row[x] = color;
	}
	wld_unmap(buffer);
	return true;
}

int
main(void)
{
	struct wld_context *context;
	struct wld_renderer *renderer;
	struct wld_buffer *a, *b, *c;
	uint32_t exp[W * H], tmp[W * H];
	pixman_region32_t region;
	unsigned pass = 0, fail = 0;
	uint32_t x, y;
	int fd, ret = 1;

	fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		printf("skip: %s\n", strerror(errno));
		return 77;
	}
	setenv("WLD_DRM_DRIVER", "amdgpu", 1);
	context = wld_drm_create_context(fd);
	if (!context || wld_drm_is_dumb(context)) {
		printf("skip: no amdgpu SDMA 4.x context\n");
		return 77;
	}
	renderer = wld_create_renderer(context);
	a = wld_create_buffer(context, W, H, WLD_FORMAT_ARGB8888,
	                      WLD_FLAG_MAP);
	b = wld_create_buffer(context, W, H, WLD_FORMAT_ARGB8888,
	                      WLD_FLAG_MAP);
	c = wld_create_buffer(context, W, H, WLD_FORMAT_ARGB8888,
	                      WLD_FLAG_MAP);
	if (!renderer || !a || !b || !c) {
		printf("creating renderer/buffers failed\n");
		goto out;
	}

	printf("buffer pitch %u (width %u bytes), capabilities %#x\n",
	       a->pitch, W * 4, wld_capabilities(renderer, a));
	if (a->pitch <= W * 4)
		printf("note: pitch is not larger than the row\n");

	for (x = 0; x < W * H; ++x)
		exp[x] = 0xff000000;

	/* 1. fill_rectangle over the whole buffer, through the engine. */
	wld_set_target_buffer(renderer, a);
	wld_fill_rectangle(renderer, 0xff000000, 0, 0, W, H);
	if (check_pixels("fill_clear", a, exp))
		++pass;
	else
		++fail;

	/* 2. a sub-rectangle, leaving the rest untouched. */
	wld_fill_rectangle(renderer, 0xff112233, 5, 3, 17, 9);
	for (y = 3; y < 12; ++y)
		for (x = 5; x < 22; ++x)
			exp[y * W + x] = 0xff112233;
	if (check_pixels("fill_rect", a, exp))
		++pass;
	else
		++fail;

	/* 3. fill_region (two boxes; the default region path is per rect). */
	pixman_region32_init_rects(&region, (pixman_box32_t[]){
		{ 40, 2, 50, 6 }, { 2, 14, 12, 18 } }, 2);
	wld_fill_region(renderer, 0xff445566, &region);
	for (y = 2; y < 6; ++y)
		for (x = 40; x < 50; ++x)
			exp[y * W + x] = 0xff445566;
	for (y = 14; y < 18; ++y)
		for (x = 2; x < 12; ++x)
			exp[y * W + x] = 0xff445566;
	pixman_region32_fini(&region);
	if (check_pixels("fill_region", a, exp))
		++pass;
	else
		++fail;

	/* 4. copy_rectangle from a second buffer, source with an offset. */
	for (y = 0; y < H; ++y)
		for (x = 0; x < W; ++x)
			tmp[y * W + x] = pixel(x, y);
	if (!wld_map(b)) {
		printf("map b failed\n");
		goto out;
	}
	for (y = 0; y < H; ++y)
		memcpy((uint8_t *)b->map + (size_t)y * b->pitch,
		       &tmp[y * W], W * 4);
	wld_unmap(b);
	wld_copy_rectangle(renderer, b, 9, 6, 4, 2, 20, 8);
	for (y = 0; y < 8; ++y)
		for (x = 0; x < 20; ++x)
			exp[(6 + y) * W + (9 + x)] = tmp[(2 + y) * W + (4 + x)];
	if (check_pixels("copy_rect", a, exp))
		++pass;
	else
		++fail;

	/* 5. copy_region, one box; source coordinates come from the region. */
	/* The destination is dst_x + box->x1: (10+30, 2+8) = (40, 10). */
	pixman_region32_init_rect(&region, 30, 8, 12, 5);
	wld_copy_region(renderer, b, 10, 2, &region);
	for (y = 0; y < 5; ++y)
		for (x = 0; x < 12; ++x)
			exp[(10 + y) * W + (40 + x)] = tmp[(8 + y) * W + (30 + x)];
	pixman_region32_fini(&region);
	if (check_pixels("copy_region", a, exp))
		++pass;
	else
		++fail;

	/* 6. self-overlapping scroll inside the target: memmove semantics. */
	memcpy(tmp, exp, sizeof tmp);
	wld_copy_rectangle(renderer, a, 6, 7, 3, 4, 20, 6);
	for (y = 0; y < 6; ++y)
		for (x = 0; x < 20; ++x)
			exp[(7 + y) * W + (6 + x)] = tmp[(4 + y) * W + (3 + x)];
	if (check_pixels("overlap_scroll", a, exp))
		++pass;
	else
		++fail;

	/* 7. CPU blend path: an opaque source rect lands exactly. */
	if (!paint_cpu(c, 0xff336699)) {
		printf("paint c failed\n");
		goto out;
	}
	pixman_region32_init_rect(&region, 0, 0, 8, 5);
	wld_blend_region(renderer, c, 20, 4, &region);
	for (y = 4; y < 9; ++y)
		for (x = 20; x < 28; ++x)
			exp[y * W + x] = 0xff336699;
	pixman_region32_fini(&region);
	if (check_pixels("cpu_blend", a, exp))
		++pass;
	else
		++fail;

	/* 8. a fill queued and then mapped without an explicit flush. */
	wld_fill_rectangle(renderer, 0xffabcdef, 0, 0, 4, 4);
	for (y = 0; y < 4; ++y)
		for (x = 0; x < 4; ++x)
			exp[y * W + x] = 0xffabcdef;
	if (check_pixels("map_after_fill", a, exp))
		++pass;
	else
		++fail;

	printf("%u passed, %u failed\n", pass, fail);
	ret = fail ? 1 : 0;

out:
	wld_destroy_renderer(renderer);
	if (c) wld_buffer_unreference(c);
	if (b) wld_buffer_unreference(b);
	if (a) wld_buffer_unreference(a);
	wld_destroy_context(context);
	close(fd);
	return ret;
}
