/* wld: amdgpu_dmabuf_test.c
 *
 * Phase 3 check of the amdgpu backend through the public wld API: the
 * linear modifier advertisement, buffer export (handle, layout, modifier,
 * PRIME fd), PRIME/dma-buf import (with and without an offset), rejection
 * of non-linear modifiers, KMS framebuffer creation from the exported
 * layout, and the fence contract.  Needs an AMD GPU with SDMA 4.x; exits 77
 * (a meson skip) when there is no amdgpu context.
 */

#include "../wld.h"
#include "../drm.h"

#include <drm_fourcc.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#define W 64
#define H 32

static bool
fill_cpu(struct wld_buffer *buffer, uint32_t color)
{
	uint32_t x, y;

	if (!wld_map(buffer))
		return false;
	for (y = 0; y < buffer->height; ++y) {
		uint32_t *row = (uint32_t *)
		    ((uint8_t *)buffer->map + (size_t)y * buffer->pitch);
		for (x = 0; x < buffer->width; ++x)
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
	struct wld_buffer *a, *imported = NULL, *offs;
	struct wld_dmabuf_attributes attributes;
	struct wld_drm_layout *layout = NULL;
	union wld_object object;
	uint64_t modifiers[4];
	int fd_kms = -1, fd, pipefd[2], ret = 1;
	uint32_t handle = 0, passes = 0, fails = 0;
	int prime_fd;

	setvbuf(stdout, NULL, _IONBF, 0);
	/* amdgpu_device_initialize works on the render node without DRM
	 * master; the compositor holds the card node as master. */
	fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		printf("skip: %s\n", strerror(errno));
		return 77;
	}
	for (int i = 0; i < 10 && fd_kms < 0; ++i) {
		char path[32];

		snprintf(path, sizeof path, "/dev/dri/card%d", i);
		fd_kms = open(path, O_RDWR | O_CLOEXEC);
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
	if (!renderer || !a) {
		printf("creating renderer/buffer failed\n");
		goto out;
	}
	printf("fd renderD128, pitch %u, KMS node %s\n", a->pitch,
	       fd_kms >= 0 ? "open" : "unavailable");

	/* 1. Only the linear modifier is advertised, for both formats. */
	{
		int n = wld_drm_query_modifiers(context, WLD_FORMAT_ARGB8888,
		                                modifiers, 4);
		int m = wld_drm_query_modifiers(context, WLD_FORMAT_XRGB8888,
		                                modifiers + 1, 4);
		int o = wld_drm_query_modifiers(context, DRM_FORMAT_NV12,
		                                modifiers, 4);

		printf("query_modifiers: xrgb %d, nv12 %d\n", n, o);
		if (n == 1 && m == 1 && modifiers[0] == DRM_FORMAT_MOD_LINEAR &&
		    modifiers[1] == DRM_FORMAT_MOD_LINEAR && o == 0)
			++passes;
		else
			++fails;
	}

	/* 2. Export: handle, modifier, layout and a PRIME fd. */
	if (wld_export(a, WLD_DRM_OBJECT_HANDLE, &object) &&
	    (handle = object.u32) != 0)
		++passes;
	else {
		printf("export HANDLE failed\n");
		++fails;
	}
	if (wld_export(a, WLD_DRM_OBJECT_MODIFIER, &object) &&
	    object.u64 == DRM_FORMAT_MOD_LINEAR)
		++passes;
	else {
		printf("export MODIFIER wrong\n");
		++fails;
	}
	if (wld_export(a, WLD_DRM_OBJECT_LAYOUT, &object)) {
		layout = object.ptr;
		if (layout->num_planes == 1 &&
		    layout->handles[0] == handle &&
		    layout->pitches[0] == a->pitch &&
		    layout->offsets[0] == 0 &&
		    layout->modifiers[0] == DRM_FORMAT_MOD_LINEAR)
			++passes;
		else {
			printf("export LAYOUT wrong: planes %u handle %u "
			       "pitch %u offset %u modifier %#llx\n",
			       layout->num_planes, layout->handles[0],
			       layout->pitches[0], layout->offsets[0],
			       (unsigned long long)layout->modifiers[0]);
			++fails;
		}
	} else {
		printf("export LAYOUT failed\n");
		++fails;
	}

	/* 3. PRIME fd round trip: import and draw through the imported BO;
	 * the engine's writes into our mapping must show up in the source. */
	if (!wld_export(a, WLD_DRM_OBJECT_PRIME_FD, &object)) {
		printf("export PRIME_FD failed\n");
		goto out;
	}
	prime_fd = object.i;
	object.i = prime_fd;
	imported = wld_import_buffer(context, WLD_DRM_OBJECT_PRIME_FD, object,
	                             W, H, WLD_FORMAT_ARGB8888, a->pitch);
	close(prime_fd);
	if (!imported) {
		printf("PRIME import failed\n");
		++fails;
	} else {
		bool ok = false;

		wld_set_target_buffer(renderer, imported);
		wld_fill_rectangle(renderer, 0xff112233, 0, 0, W, H);
		wld_flush(renderer);
		if (wld_map(a)) {
			ok = ((uint32_t *)a->map)[0] == 0xff112233 &&
			     ((uint32_t *)((uint8_t *)a->map +
			                   (size_t)(H - 1) * a->pitch))[W - 1]
			         == 0xff112233;
			wld_unmap(a);
		}
		if (ok)
			++passes;
		else {
			printf("PRIME import: engine writes not visible\n");
			++fails;
		}
	}

	/* 4. dma-buf import with the linear modifier and an offset: fills
	 * through it land at that offset inside the exported buffer. */
	if (fill_cpu(a, 0xff000000) &&
	    wld_export(a, WLD_DRM_OBJECT_PRIME_FD, &object)) {
		uint32_t off = 256;

		prime_fd = object.i;
		attributes.fd = prime_fd;
		attributes.offset = off;
		attributes.pitch = a->pitch;
		attributes.modifier = DRM_FORMAT_MOD_LINEAR;
		object.ptr = &attributes;
		offs = wld_import_buffer(context, WLD_DRM_OBJECT_DMABUF, object,
		                         W, H - 1, WLD_FORMAT_ARGB8888,
		                         a->pitch);
		close(prime_fd);
		if (!offs) {
			printf("DMABUF import with offset failed\n");
			++fails;
		} else {
			wld_set_target_buffer(renderer, offs);
			wld_fill_rectangle(renderer, 0xff445566, 0, 0, W,
			                   H - 1);
			wld_flush(renderer);
			if (wld_map(a)) {
				uint32_t *row0 = (uint32_t *)a->map;
				uint32_t *row1 = (uint32_t *)
				    ((uint8_t *)a->map + a->pitch);
				uint32_t v0 = row0[0], v1 = row1[0];
				bool ok = v0 == 0xff000000 &&
				          v1 == 0xff445566;

				wld_unmap(a);
				if (ok)
					++passes;
				else {
					printf("DMABUF offset: got %08x %08x\n",
					       v0, v1);
					++fails;
				}
			} else {
				printf("map a after offset fill failed\n");
				++fails;
			}
			wld_buffer_unreference(offs);
		}
	} else {
		printf("preparing offset test failed\n");
		++fails;
	}

	/* 5. A non-linear modifier is refused. */
	if (wld_export(a, WLD_DRM_OBJECT_PRIME_FD, &object)) {
		prime_fd = object.i;
		attributes.fd = prime_fd;
		attributes.offset = 0;
		attributes.pitch = a->pitch;
		attributes.modifier = 0x123456789abcdefull;
		object.ptr = &attributes;
		if (wld_import_buffer(context, WLD_DRM_OBJECT_DMABUF, object,
		                      W, H, WLD_FORMAT_ARGB8888, a->pitch))
			++fails;
		else
			++passes;
		close(prime_fd);
	} else {
		++fails;
	}

	/* 6. KMS accepts the exported buffer as a framebuffer (no modeset).
	 * GEM handles are per DRM file, so the card node imports the PRIME
	 * fd first, then AddFB2 with the layout's pitch. */
	if (fd_kms >= 0) {
		uint32_t fb_id = 0, gem = 0;
		uint32_t fb_handles[4] = { 0 }, fb_pitches[4] = { 0 };
		uint32_t fb_offsets[4] = { 0 };

		if (!wld_export(a, WLD_DRM_OBJECT_PRIME_FD, &object)) {
			printf("PRIME export for the KMS check failed\n");
			++fails;
		} else {
			prime_fd = object.i;
			if (drmPrimeFDToHandle(fd_kms, prime_fd, &gem) != 0) {
				printf("PRIME import on the card node failed: "
				       "%s\n", strerror(errno));
				++fails;
			} else {
				fb_handles[0] = gem;
				fb_pitches[0] = a->pitch;
				if (drmModeAddFB2(fd_kms, W, H,
				                  DRM_FORMAT_ARGB8888,
				                  fb_handles, fb_pitches,
				                  fb_offsets, &fb_id, 0) == 0) {
					++passes;
					drmModeRmFB(fd_kms, fb_id);
				} else {
					printf("KMS AddFB2 failed: %s\n",
					       strerror(errno));
					++fails;
				}
				drmCloseBufferHandle(fd_kms, gem);
			}
			close(prime_fd);
		}
	} else {
		printf("(no card node; skipping the KMS framebuffer check)\n");
	}

	/* 7. Fences: support probe; a descriptor that only reads ready once
	 * signalled; export reports completion (-1) after the flush wait. */
	if (pipe(pipefd) != 0) {
		printf("pipe failed\n");
		++fails;
	} else {
		bool probe = wld_wait_fence(renderer, -1);
		bool pending = wld_wait_fence(renderer, pipefd[0]);
		char byte = 'x';
		bool ready;

		if (write(pipefd[1], &byte, 1) != 1)
			printf("pipe write failed\n");
		ready = wld_wait_fence(renderer, pipefd[0]);
		close(pipefd[0]);
		close(pipefd[1]);
		if (probe && !pending && ready)
			++passes;
		else {
			printf("fences: probe %d pending %d ready %d\n",
			       probe, pending, ready);
			++fails;
		}
	}
	/* export_fence submits the queued work and returns a real sync_file
	 * that signals when it is done; with nothing pending it returns -1. */
	wld_set_target_buffer(renderer, a);
	wld_fill_rectangle(renderer, 0xff000000, 0, 0, 1, 1);
	{
		int fence = wld_export_fence(renderer);

		if (fence >= 0) {
			struct pollfd pfd = { .fd = fence, .events = POLLIN };
			int ready = poll(&pfd, 1, 2000);

			if (ready > 0 && (pfd.revents & POLLIN)) {
				++passes;
				if (wld_export_fence(renderer) == -1)
					++passes;
				else {
					printf("export_fence with no work not -1\n");
					++fails;
				}
			} else {
				printf("export_fence sync_file not readable\n");
				++fails;
			}
			close(fence);
		} else {
			printf("export_fence returned %d\n", fence);
			++fails;
		}
	}

	/* 8. An imported buffer maps on the CPU: our own dma-bufs are GTT
	 * and cached, so the two mappings show the same bytes. */
	if (imported) {
		if (wld_map(a) && wld_map(imported)) {
			if (((uint32_t *)imported->map)[0] ==
			    ((uint32_t *)a->map)[0])
				++passes;
			else {
				printf("imported map differs from source\n");
				++fails;
			}
			wld_unmap(imported);
			wld_unmap(a);
		} else {
			printf("mapping the imported buffer failed\n");
			++fails;
		}
	}

	printf("%u passed, %u failed\n", passes, fails);
	ret = fails ? 1 : 0;

out:
	wld_destroy_renderer(renderer);
	if (imported) wld_buffer_unreference(imported);
	if (a) wld_buffer_unreference(a);
	wld_destroy_context(context);
	close(fd);
	return ret;
}
