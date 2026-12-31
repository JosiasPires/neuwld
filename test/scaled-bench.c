/* wld: scaled-bench.c
 *
 * Isolated wld_blend_scaled() benchmark: target WIDTHxHEIGHT, source either
 * half size (upscale) or double size (downscale).  Run with
 * WLD_AMDGPU_COMPUTE=1 (GFX9 compute shader) and =0 (pixman CPU path);
 * prints per-repetition CPU time and time until the exported fence signals,
 * medians/min/mean/max, and a target checksum (ARGB full 32 bits, XRGB
 * masked with 0x00ffffff).
 *
 * Usage: scaled_bench WIDTH HEIGHT up|down argb|xrgb [reps]
 */

#include "../wld.h"
#include "../drm.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint64_t
ns(clockid_t id)
{
	struct timespec ts;

	clock_gettime(id, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int
cmp_u64(const void *a, const void *b)
{
	uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;

	return x < y ? -1 : x > y ? 1 : 0;
}

static void
stats(const char *name, uint64_t *v, int n)
{
	uint64_t *c = malloc((size_t)n * sizeof(*c));
	uint64_t sum = 0;

	memcpy(c, v, (size_t)n * sizeof(*c));
	qsort(c, (size_t)n, sizeof(*c), cmp_u64);
	for (int i = 0; i < n; ++i)
		sum += v[i];
	printf("%s_us median=%.1f min=%.1f mean=%.1f max=%.1f\n",
	       name, c[n / 2] / 1000.0, c[0] / 1000.0,
	       sum / (double)n / 1000.0, c[n - 1] / 1000.0);
	free(c);
}

int
main(int argc, char **argv)
{
	int w = argc > 1 ? atoi(argv[1]) : 256;
	int h = argc > 2 ? atoi(argv[2]) : 256;
	int down = argc > 3 && strcmp(argv[3], "down") == 0;
	int xrgb = argc > 4 && strcmp(argv[4], "xrgb") == 0;
	int reps = argc > 5 ? atoi(argv[5]) : 15;
	int warmup = 3;
	int sw = down ? w * 2 : (w > 1 ? w / 2 : 1);
	int sh = down ? h * 2 : (h > 1 ? h / 2 : 1);
	uint32_t dfmt = xrgb ? WLD_FORMAT_XRGB8888 : WLD_FORMAT_ARGB8888;
	const char *path = "/dev/dri/renderD128";
	struct wld_context *context;
	struct wld_renderer *renderer;
	struct wld_buffer *src, *dst;
	struct wld_rect dr = { 0, 0, (uint32_t)w, (uint32_t)h };
	struct wld_frect sr = { 0.0, 0.0, (double)sw, (double)sh };
	uint64_t *cpu = calloc((size_t)reps, sizeof(*cpu));
	uint64_t *wall = calloc((size_t)reps, sizeof(*wall));
	uint64_t hash = 1469598103934665603ull;
	int fd, ret = 1;

	setvbuf(stdout, NULL, _IONBF, 0);
	if (w <= 0 || h <= 0 || reps <= 0)
		return 2;
	fd = open(path, O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		printf("skip: %s\n", strerror(errno));
		return 77;
	}
	setenv("WLD_DRM_DRIVER", "amdgpu", 1);
	context = wld_drm_create_context(fd);
	if (!context || wld_drm_is_dumb(context)) {
		printf("skip: no amdgpu context\n");
		close(fd);
		return 77;
	}
	renderer = wld_create_renderer(context);
	src = wld_create_buffer(context, (uint32_t)sw, (uint32_t)sh,
	                        WLD_FORMAT_ARGB8888, WLD_FLAG_MAP);
	dst = wld_create_buffer(context, (uint32_t)w, (uint32_t)h, dfmt,
	                        WLD_FLAG_MAP);
	if (!renderer || !src || !dst) {
		printf("create failed\n");
		goto out;
	}
	if (!wld_map(src) || !wld_map(dst))
		goto out;
	for (int y = 0; y < sh; ++y) {
		uint32_t *r = (uint32_t *)((uint8_t *)src->map +
		                           (size_t)y * src->pitch);
		for (int x = 0; x < sw; ++x)
			r[x] = 0x80000000u | ((uint32_t)(x * 7) & 0x7f) << 16 |
			       ((uint32_t)(y * 3) & 0x7f) << 8 |
			       ((uint32_t)(x + y) & 0x7f);
	}
	for (int y = 0; y < h; ++y) {
		uint32_t *r = (uint32_t *)((uint8_t *)dst->map +
		                           (size_t)y * dst->pitch);
		for (int x = 0; x < w; ++x)
			r[x] = 0xff000000u | ((uint32_t)(y * 5) & 0xff) << 16 |
			       ((uint32_t)(x * 11) & 0xff) << 8 |
			       ((uint32_t)(x * 13 + y) & 0xff);
	}
	wld_unmap(src);
	wld_unmap(dst);
	wld_set_target_buffer(renderer, dst);

	for (int i = 0; i < warmup + reps; ++i) {
		uint64_t c0, w0, c1, w1;
		int fence;

		c0 = ns(CLOCK_PROCESS_CPUTIME_ID);
		w0 = ns(CLOCK_MONOTONIC);
		wld_blend_scaled(renderer, src, &dr, &sr);
		fence = wld_export_fence(renderer);
		if (fence >= 0) {
			struct pollfd pfd = { .fd = fence, .events = POLLIN };
			int pr;

			do {
				pr = poll(&pfd, 1, 2000);
			} while (pr < 0 && errno == EINTR);
			if (pr <= 0) {
				printf("FAIL: fence timeout\n");
				close(fence);
				goto out;
			}
			close(fence);
		}
		c1 = ns(CLOCK_PROCESS_CPUTIME_ID);
		w1 = ns(CLOCK_MONOTONIC);
		if (i >= warmup) {
			cpu[i - warmup] = c1 - c0;
			wall[i - warmup] = w1 - w0;
		}
	}
	if (!wld_map(dst))
		goto out;
	for (int y = 0; y < h; ++y) {
		const uint32_t *r = (const uint32_t *)((const uint8_t *)dst->map +
		                                       (size_t)y * dst->pitch);
		for (int x = 0; x < w; ++x) {
			uint32_t p = r[x];

			if (xrgb)
				p &= 0x00ffffffu;
			hash = (hash ^ p) * 1099511628211ull;
		}
	}
	wld_unmap(dst);
	printf("scaled_bench %dx%d %s %s compute=%s reps=%d checksum=%016llx\n",
	       w, h, down ? "down" : "up", xrgb ? "xrgb" : "argb",
	       getenv("WLD_AMDGPU_COMPUTE") ? getenv("WLD_AMDGPU_COMPUTE") : "0",
	       reps, (unsigned long long)hash);
	stats("cpu", cpu, reps);
	stats("fence", wall, reps);
	ret = 0;
out:
	if (dst) wld_buffer_unreference(dst);
	if (src) wld_buffer_unreference(src);
	wld_destroy_renderer(renderer);
	wld_destroy_context(context);
	close(fd);
	free(cpu);
	free(wall);
	return ret;
}
