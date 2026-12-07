# Mesa for the GPD XD+

Mesa's PowerVR Vulkan driver (`imagination`) and Zink for the GPD XD+ (MT8176, PowerVR Rogue GX6250), as shipped by the [GPD XD+ LineageOS port](https://github.com/gpd-xdplus/gpd-xdplus-customrom): Vulkan 1.3, and OpenGL ES 3.2 through Zink, on the upstream `powervr` kernel driver.

**The code is on the [`xdplus-main`](../../tree/xdplus-main) branch:** upstream Mesa `main` plus this port's patch series (about 550 commits, mostly in `src/imagination`). This `main` branch holds only this page. The branch is rebased onto upstream from time to time, so expect force-pushes; the series is the unit to follow, not the hashes.

```sh
git clone -b xdplus-main https://github.com/gpd-xdplus/mesa.git
```

## Building for Android

Cross-compiled with the Android NDK (`aarch64` and `arm`), outside the Android tree. The options that matter:

```
-Dplatforms=android -Dplatform-sdk-version=<sdk> -Dandroid-stub=true
-Dvulkan-drivers=imagination -Dimagination-uscgen-devices=gx6250
-Dgallium-drivers=zink,softpipe -Degl=enabled -Dgles2=enabled -Dgbm=enabled
-Dllvm=disabled -Dmesa-clc=system -Dprecomp-compiler=system
```

`mesa-clc` and the precompiled-shader compiler come from a host build of the same tree (`-Dtools=imagination -Dmesa-clc=enabled -Dinstall-mesa-clc=true -Dprecomp-compiler=enabled -Dinstall-precomp-compiler=true`).

## Licence

Mesa's own licensing applies to the tree: mostly MIT, per file, summarised in `docs/license.rst` on `xdplus-main`. The files this port adds are MIT and carry SPDX identifiers; `LICENSE` here is that MIT text.
