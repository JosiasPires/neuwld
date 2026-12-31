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

/* Tall buffers for the IB-reload test: 5 dwords a row for a partial fill
 * and 13 for a copy, so 3300 rows pass the 16384-dword indirect buffer. */
#define BW 64
#define BH 3300

/* The batch holds at most 64 buffers (IB_BOS): this many dst buffers plus
 * the source force several flushes inside one loop. */
#define SW 16
#define SH 4
#define MANY 68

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

static bool
paint_pattern(struct wld_buffer *buffer)
{
	uint32_t x, y;

	if (!wld_map(buffer))
		return false;
	for (y = 0; y < buffer->height; ++y) {
		uint32_t *row = (uint32_t *)
		    ((uint8_t *)buffer->map + (size_t)y * buffer->pitch);
		for (x = 0; x < buffer->width; ++x)
			row[x] = pixel(x, y);
	}
	wld_unmap(buffer);
	return true;
}

static bool
check_pattern(struct wld_buffer *buffer)
{
	uint32_t x, y;
	bool ok = true;

	if (!wld_map(buffer))
		return false;
	for (y = 0; y < buffer->height && ok; ++y) {
		const uint32_t *row = (const uint32_t *)
		    ((const uint8_t *)buffer->map + (size_t)y * buffer->pitch);
		for (x = 0; x < buffer->width; ++x)
			if (row[x] != pixel(x, y)) {
				printf("pattern %ux%u: at %u,%u got %08x "
				       "want %08x\n", buffer->width,
				       buffer->height, x, y, row[x],
				       pixel(x, y));
				ok = false;
				break;
			}
	}
	wld_unmap(buffer);
	return ok;
}

int
main(void)
{
	struct wld_context *context;
	struct wld_renderer *renderer;
	struct wld_buffer *a, *b, *c;
	struct wld_buffer *big_src = NULL, *big_dst = NULL, *src_small = NULL;
	struct wld_buffer *many[MANY] = { 0 };
	uint32_t exp[W * H], tmp[W * H];
	pixman_region32_t region;
	unsigned pass = 0, fail = 0, i;
	uint32_t x, y;
	bool ok;
	int fd, ret = 1;

	setvbuf(stdout, NULL, _IONBF, 0);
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

	/* 9. more than 16384 dwords queued inside ONE call: a partial-row
	 * fill (5 dwords per row) and a copy (13 per row) over 3300 rows
	 * make ib_reserve() flush in the middle of the call, and the
	 * packets that follow must still be submitted with their buffers. */
	big_src = wld_create_buffer(context, BW, BH, WLD_FORMAT_ARGB8888,
	                            WLD_FLAG_MAP);
	big_dst = wld_create_buffer(context, BW, BH, WLD_FORMAT_ARGB8888,
	                            WLD_FLAG_MAP);
	if (!big_src || !big_dst) {
		printf("creating the tall buffers failed\n");
		++fail;
	} else {
		wld_set_target_buffer(renderer, big_dst);
		wld_fill_rectangle(renderer, 0xff000000, 0, 0, BW, BH);
		wld_fill_rectangle(renderer, 0xff00ff00, 8, 0, 16, BH);
		ok = false;
		if (wld_map(big_dst)) {
			ok = true;
			for (y = 0; y < BH && ok; ++y) {
				const uint32_t *row = (const uint32_t *)
				    ((const uint8_t *)big_dst->map +
				     (size_t)y * big_dst->pitch);
				ok = row[0] == 0xff000000 &&
				     row[7] == 0xff000000 &&
				     row[8] == 0xff00ff00 &&
				     row[23] == 0xff00ff00 &&
				     row[24] == 0xff000000 &&
				     row[63] == 0xff000000;
				if (!ok)
					printf("ib_reload_fill: row %u\n", y);
			}
			wld_unmap(big_dst);
		}
		if (ok)
			++pass;
		else {
			printf("ib_reload_fill failed\n");
			++fail;
		}

		if (!paint_pattern(big_src)) {
			printf("painting the tall source failed\n");
			++fail;
		} else {
			wld_set_target_buffer(renderer, big_dst);
			wld_copy_rectangle(renderer, big_src, 0, 0, 0, 0,
			                   BW, BH);
			ok = false;
			if (wld_map(big_dst)) {
				ok = true;
				for (y = 0; y < BH && ok; ++y) {
					const uint32_t *row = (const uint32_t *)
					    ((const uint8_t *)big_dst->map +
					     (size_t)y * big_dst->pitch);
					ok = row[0] == pixel(0, y) &&
					     row[31] == pixel(31, y) &&
					     row[63] == pixel(63, y);
					if (!ok)
						printf("ib_reload_copy: row %u\n",
						       y);
				}
				wld_unmap(big_dst);
			}
			if (ok)
				++pass;
			else {
				printf("ib_reload_copy failed\n");
				++fail;
			}
		}
	}

	/* 10. more than 64 buffers in the queue: the source plus 68
	 * destinations, copied without an intermediate flush. */
	src_small = wld_create_buffer(context, SW, SH, WLD_FORMAT_ARGB8888,
	                              WLD_FLAG_MAP);
	if (!src_small || !paint_pattern(src_small)) {
		printf("creating the small source failed\n");
		++fail;
	} else {
		unsigned n = 0;

		for (i = 0; i < MANY; ++i) {
			many[i] = wld_create_buffer(context, SW, SH,
			                            WLD_FORMAT_ARGB8888,
			                            WLD_FLAG_MAP);
			if (!many[i])
				break;
			wld_set_target_buffer(renderer, many[i]);
			wld_copy_rectangle(renderer, src_small, 0, 0, 0, 0,
			                   SW, SH);
			++n;
		}
		ok = n == MANY;
		if (!ok)
			printf("many_buffers: created only %u\n", n);
		for (i = 0; i < n && ok; ++i)
			ok = check_pattern(many[i]);
		if (ok)
			++pass;
		else {
			printf("many_buffers (%u dst) failed at %u\n", n, i);
			++fail;
		}
	}

	/* 11. destroying buffers whose packets are still queued: first a
	 * pending target, then a pending source; the queue must keep
	 * working and the later copy must land in the target. */
	{
		struct wld_buffer *e, *d;

		e = wld_create_buffer(context, W, H, WLD_FORMAT_ARGB8888,
		                      WLD_FLAG_MAP);
		d = wld_create_buffer(context, W, H, WLD_FORMAT_ARGB8888,
		                      WLD_FLAG_MAP);
		if (!e || !d) {
			printf("creating the destroy-test buffers failed\n");
			++fail;
			if (e) wld_buffer_unreference(e);
			if (d) wld_buffer_unreference(d);
		} else {
			wld_set_target_buffer(renderer, e);
			wld_fill_rectangle(renderer, 0xff224466, 0, 0, W, H);
			wld_set_target_buffer(renderer, d);
			wld_copy_rectangle(renderer, e, 0, 0, 0, 0, 16, 8);
			wld_buffer_unreference(d); /* pending target (and e's
			                              fill is pending too) */
			wld_set_target_buffer(renderer, a);
			wld_copy_rectangle(renderer, e, 0, 0, 0, 0, 12, 6);
			wld_buffer_unreference(e); /* pending source */
			ok = false;
			if (wld_map(a)) {
				const uint32_t *row = (const uint32_t *)a->map;

				ok = row[0] == 0xff224466 &&
				     row[11] == 0xff224466;
				wld_unmap(a);
			}
			if (ok)
				++pass;
			else {
				printf("destroy_pending failed\n");
				++fail;
			}
		}
	}

	/* 12. scanout placement: WLD_DRM_FLAG_SCANOUT honours
	 * WLD_AMDGPU_SCANOUT (NULL/default: plain GTT; "vram": VRAM +
	 * CPU_ACCESS_REQUIRED; "uswc": GTT + CPU_GTT_USWC). Each must still
	 * fill through the engine and map on the CPU. */
	{
		static const char *const modes[] = { NULL, "vram", "uswc" };
		unsigned m;

		ok = true;
		for (m = 0; m < 3 && ok; ++m) {
			struct wld_buffer *s;
			uint32_t expc = 0xff000000u | (m * 0x101010u);
			const char *name = modes[m] ? modes[m] : "default";

			if (modes[m])
				setenv("WLD_AMDGPU_SCANOUT", modes[m], 1);
			else
				unsetenv("WLD_AMDGPU_SCANOUT");
			s = wld_create_buffer(context, 64, 64,
			                      WLD_FORMAT_XRGB8888,
			                      WLD_DRM_FLAG_SCANOUT);
			if (!s) {
				printf("scanout %s: create failed\n", name);
				ok = false;
				break;
			}
			wld_set_target_buffer(renderer, s);
			wld_fill_rectangle(renderer, expc, 0, 0, 64, 64);
			wld_flush(renderer);
			if (wld_map(s)) {
				const uint32_t *row = (const uint32_t *)s->map;

				if (row[0] != expc || row[63] != expc) {
					printf("scanout %s: got %08x\n", name,
					       row[0]);
					ok = false;
				}
				wld_unmap(s);
			} else {
				printf("scanout %s: map failed\n", name);
				ok = false;
			}
			wld_buffer_unreference(s);
		}
		unsetenv("WLD_AMDGPU_SCANOUT");
		if (ok)
			++pass;
		else {
			printf("scanout_placement failed\n");
			++fail;
		}
	}

	/* 13. shadow composition: with WLD_AMDGPU_SCANOUT=uswc (and vram)
	 * the scanout buffer renders into a cached GTT shadow and buffer_flush
	 * copies the damage to the scanout BO.  After every wld_flush the
	 * shadow and the real scanout memory (read through a PRIME import of
	 * the same BO) must match pixel for pixel, mixing fill, copy and CPU
	 * blend, with two alternating scanout buffers. */
	{
		static const char *const modes[] = { "uswc", "vram" };
		const uint32_t tw = 32, th = 16;
		unsigned m;

		ok = true;
		for (m = 0; m < 2 && ok; ++m) {
			struct wld_buffer *s[2] = { 0 }, *real[2] = { 0 };
			struct wld_buffer *pat = NULL;
			const char *name = modes[m];
			int f;

			setenv("WLD_AMDGPU_SCANOUT", name, 1);
			pat = wld_create_buffer(context, tw, th,
			                        WLD_FORMAT_ARGB8888,
			                        WLD_FLAG_MAP);
			if (!pat || !wld_map(pat)) {
				printf("shadow %s: pat failed\n", name);
				ok = false;
				break;
			}
			for (y = 0; y < th; ++y) {
				uint32_t *row = (uint32_t *)
				    ((uint8_t *)pat->map + (size_t)y * pat->pitch);
				for (x = 0; x < tw; ++x)
					row[x] = pixel(x, y);
			}
			wld_unmap(pat);

			for (f = 0; f < 2 && ok; ++f) {
				union wld_object object;
				int pfd;

				s[f] = wld_create_buffer(context, tw, th,
				                         WLD_FORMAT_ARGB8888,
				                         WLD_DRM_FLAG_SCANOUT);
				if (!s[f] ||
				    !wld_export(s[f], WLD_DRM_OBJECT_PRIME_FD,
				                &object)) {
					printf("shadow %s: create %d failed\n",
					       name, f);
					ok = false;
					break;
				}
				pfd = object.i;
				object.i = pfd;
				real[f] = wld_import_buffer(context,
				                            WLD_DRM_OBJECT_PRIME_FD,
				                            object, tw, th,
				                            WLD_FORMAT_ARGB8888,
				                            s[f]->pitch);
				close(pfd);
				if (!real[f]) {
					printf("shadow %s: import %d failed\n",
					       name, f);
					ok = false;
				}
			}
			if (!ok) {
				if (pat) wld_buffer_unreference(pat);
				for (f = 0; f < 2; ++f) {
					if (real[f]) wld_buffer_unreference(real[f]);
					if (s[f]) wld_buffer_unreference(s[f]);
				}
				break;
			}
			if (!paint_cpu(c, 0x80800000u)) {
				printf("shadow %s: paint c failed\n", name);
				ok = false;
			}
			pixman_region32_init_rect(&region, 0, 0, 8, 4);
			for (f = 0; f < 4 && ok; ++f) {
				struct wld_buffer *t = s[f & 1];
				struct wld_buffer *r = real[f & 1];
				uint32_t bg = 0xff101010u + (uint32_t)f;
				const uint8_t *sm, *rm;

				wld_set_target_buffer(renderer, t);
				wld_fill_rectangle(renderer, bg, 0, 0, tw, th);
				wld_copy_rectangle(renderer, pat, 4, 1, 0, 0, 12, 6);
				wld_blend_region(renderer, c, 12, 2, &region);
				wld_flush(renderer);

				if (!wld_map(t) || !wld_map(r)) {
					printf("shadow %s f%d: map failed\n",
					       name, f);
					ok = false;
					break;
				}
				sm = t->map;
				rm = r->map;
				for (y = 0; y < th && ok; ++y)
					if (memcmp(sm + (size_t)y * t->pitch,
					           rm + (size_t)y * r->pitch,
					           tw * 4) != 0) {
						printf("shadow %s f%d: row %u differs\n",
						       name, f, y);
						ok = false;
					}
				if (ok) {
					/* mix really happened: bg intact in a
					 * corner, copied pattern inside, blend
					 * changed the pattern under it */
					const uint32_t *p0 = (const uint32_t *)sm;
					const uint32_t *p1 = (const uint32_t *)
					    (sm + (size_t)1 * t->pitch);
					const uint32_t *p3 = (const uint32_t *)
					    (sm + (size_t)3 * t->pitch);
					uint32_t cpx = p1[5], bpx = p3[13];

					if (p0[0] != bg || cpx != pixel(1, 0) ||
					    bpx == pixel(9, 2) ||
					    bpx == bg) {
						printf("shadow %s f%d: content %08x %08x %08x\n",
						       name, f, p0[0], cpx, bpx);
						ok = false;
					}
				}
				wld_unmap(t);
				wld_unmap(r);
			}
			pixman_region32_fini(&region);
			for (f = 0; f < 2; ++f) {
				wld_buffer_unreference(real[f]);
				wld_buffer_unreference(s[f]);
			}
			wld_buffer_unreference(pat);
		}
		unsetenv("WLD_AMDGPU_SCANOUT");
		if (ok)
			++pass;
		else {
			printf("shadow_sync failed\n");
			++fail;
		}
	}

	printf("%u passed, %u failed\n", pass, fail);
	ret = fail ? 1 : 0;

out:
	if (big_dst) wld_buffer_unreference(big_dst);
	if (big_src) wld_buffer_unreference(big_src);
	if (src_small) wld_buffer_unreference(src_small);
	for (i = 0; i < MANY; ++i)
		if (many[i]) wld_buffer_unreference(many[i]);
	wld_destroy_renderer(renderer);
	if (c) wld_buffer_unreference(c);
	if (b) wld_buffer_unreference(b);
	if (a) wld_buffer_unreference(a);
	wld_destroy_context(context);
	close(fd);
	return ret;
}
