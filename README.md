neuwld
===
neuwld is the drawing library used by
[charaWC](https://github.com/paddle1407/charawc) and
[neuswc](https://github.com/paddle1407/neuswc). It is a fork of Michael
Forney's [wld](https://github.com/michaelforney/wld), with Pixman software
rendering and DRM backends for GBM/EGL/GLES, Intel, Nouveau and dumb buffers.

Installing
==========
Use Meson 1.8 or newer, Ninja, a C23 compiler and pkg-config. Fontconfig,
FreeType and Pixman are required; Wayland, libdrm and the GPU libraries are
selected by the build options.

```Bash
meson setup build
ninja -C build
meson install -C build
```

For a CPU-only build, configure with `-Ddrm=disabled -Dwayland=disabled`.
GBM can drive PCI and platform GPUs; the legacy Intel and Nouveau backends
require PCI identification. `WLD_DRM_DRIVER=gbm` restricts driver selection,
`WLD_DRM_NO_GBM=1` disables GBM, and `WLD_DRM_DUMB=1` forces software DRM.

The DRM dispatch regression check is registered with Meson. Building compiles
the check without executing it; run it explicitly with
`meson test -C build --print-errorlogs`. It uses mocked devices and does not
open a GPU or start a compositor.

The amdgpu DRM backend (included by `-Ddrivers=auto`, or explicitly
`-Ddrivers=amdgpu`) also has a GFX9 compute path for blending and scaled
blending. It is enabled by default
only on Renoir/gfx90c (family RV, external rev 0x91, compute ring 9.0), where
`blend_region` and `blend_scaled` areas of at least 128x128 pixels run as PM4
`DISPATCH_DIRECT` compute shaders (`shaders/blend_region.comp.s` and
`shaders/blend_scaled.comp.s`); smaller areas and every unsupported case fall
back to pixman. `WLD_AMDGPU_COMPUTE=0` disables the compute path and other
GPUs never use it. `WLD_AMDGPU_MIN_PIXELS` and
`WLD_AMDGPU_SCALED_MIN_PIXELS` override the thresholds for development, and
`WLD_AMDGPU_STATS=1` prints blend/scaled GPU/CPU counters at context destroy.
The isolated checks are `compute_test`, `blend_test`, `compute_blend_test`,
`scaled_test`, `amdgpu_backend_test` and `amdgpu_dmabuf_test`; they need
`/dev/dri/renderD128` and exit 77 when no amdgpu SDMA 4.x context exists.
Suspend/resume and VT switching were exercised with the compute path on
(s2idle and deep, translucent client pixels checked before and after).
