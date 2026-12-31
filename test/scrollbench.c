/* Compare overlapping scroll: current memmove path vs SDMA via scratch. */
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

#define W 1280
#define H 800
#define N 200

static double
now(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec / 1e9;
}

static double
cpu(void)
{
	struct timespec t;

	clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
	return t.tv_sec + t.tv_nsec / 1e9;
}

static void
wait_fence(struct wld_renderer *r)
{
	int f = wld_export_fence(r);

	if (f >= 0) {
		struct pollfd p = { .fd = f, .events = POLLIN };

		poll(&p, 1, 2000);
		close(f);
	}
}

int
main(void)
{
	int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	struct wld_context *ctx;
	struct wld_renderer *r;
	struct wld_buffer *buf, *scratch;
	double w0, w1, c0, c1;

	setenv("WLD_DRM_DRIVER", "amdgpu", 1);
	ctx = wld_drm_create_context(fd);
	if (!ctx) {
		printf("skip: no context\n");
		return 77;
	}
	r = wld_create_renderer(ctx);
	buf = wld_create_buffer(ctx, W, H, WLD_FORMAT_ARGB8888, WLD_FLAG_MAP);
	scratch = wld_create_buffer(ctx, W, H, WLD_FORMAT_ARGB8888, WLD_FLAG_MAP);
	if (!buf || !scratch || !wld_map(buf)) {
		printf("skip: buffers\n");
		return 77;
	}
	for (size_t i = 0; i < (size_t)buf->pitch * H / 4; ++i)
		((uint32_t *)buf->map)[i] = 0xff000000u | (uint32_t)i;
	wld_unmap(buf);

	/* A: current overlapping path (sync flush + memmove). */
	w0 = now();
	c0 = cpu();
	for (int i = 0; i < N; ++i) {
		wld_set_target_buffer(r, buf);
		wld_copy_rectangle(r, buf, 0, 0, 0, 20, W, H - 20);
		wld_flush(r);
		wait_fence(r);
	}
	w1 = now();
	c1 = cpu();
	printf("A memmove: wall %.3f ms/op  cpu %.3f ms/op\n",
	       (w1 - w0) * 1e3 / N, (c1 - c0) * 1e3 / N);

	/* B: SDMA via scratch, two copies, one drain NOP, async fence. */
	w0 = now();
	c0 = cpu();
	for (int i = 0; i < N; ++i) {
		wld_set_target_buffer(r, scratch);
		wld_copy_rectangle(r, buf, 0, 0, 0, 20, W, H - 20);
		wld_flush(r);
		wld_set_target_buffer(r, buf);
		wld_copy_rectangle(r, scratch, 0, 0, 0, 0, W, H - 20);
		wld_flush(r);
		wait_fence(r);
	}
	w1 = now();
	c1 = cpu();
	printf("B sdma:    wall %.3f ms/op  cpu %.3f ms/op\n",
	       (w1 - w0) * 1e3 / N, (c1 - c0) * 1e3 / N);

	/* C: same SDMA but without waiting for the fence per op (queued). */
	w0 = now();
	c0 = cpu();
	for (int i = 0; i < N; ++i) {
		wld_set_target_buffer(r, scratch);
		wld_copy_rectangle(r, buf, 0, 0, 0, 20, W, H - 20);
		wld_flush(r);
		wld_set_target_buffer(r, buf);
		wld_copy_rectangle(r, scratch, 0, 0, 0, 0, W, H - 20);
		wld_flush(r);
	}
	wait_fence(r);
	w1 = now();
	c1 = cpu();
	printf("C sdma-no-wait: wall %.3f ms/op  cpu %.3f ms/op\n",
	       (w1 - w0) * 1e3 / N, (c1 - c0) * 1e3 / N);
	return 0;
}
