# Browser compatibility evidence

The compatibility run uses the repository's pinned Playwright `1.63.0` and the separate
`playwright.compat.config.ts`. It writes traces and results to `test-results/compatibility` and
does not change the primary Chromium configuration.

## Recorded runs

- Firefox `155.0` (Playwright browser revision `1543`): 4/4 tests passed on 19 September 2026 over local HTTPS.
  The run covered local metadata and signed C2PA checks, keyboard file selection and image
  preview at 320px, fingerprint comparison, report exports, and the absence of provider or
  external image requests. The fourth test uses mocked provider transport to check consent,
  original bytes at the fetch boundary, and consent reset for a new image.
- WebKit `26.6` (Playwright browser revision `2359`): the same 4/4 tests passed on 19 September
  2026 over local HTTPS, using the isolated runtime below.

The original HTTP attempt failed. One test-harness issue blocked same-origin Blob URLs and
prevented File reads; allowing those URLs fixed metadata and previews without changing the app's
original File input. C2PA still timed out over HTTP, including with a 30-second diagnostic timeout.
Over HTTPS the app selects the SDK's hosted worker and signed verification completes. The exact
cause of the SDK's inline worker startup failure in this WPE runtime remains unproven. Use an HTTPS
local endpoint for the WebKit suite; the plain HTTP default is sufficient for Firefox only.

This WebKit runtime exposes an empty `postDataBuffer()` for the intercepted File upload. Its test
checks the exact Blob bytes passed to `fetch`, consent, request headers and request count, but does
not establish the bytes received by a server. Chromium and Firefox additionally assert intercepted
request-body equality. All provider responses are mocks and do not establish live detector coverage.

## Isolated WebKit runtime attempt

The host is Ubuntu `24.04.5 LTS` on `x86_64`. The WebKit bundle's WPE launcher replaces
`LD_LIBRARY_PATH`, so exporting a path around the Playwright command is insufficient. An isolated
workaround was verified on 19 September 2026:

1. Download the missing Noble `amd64` packages with `apt-get download` into a task-specific
   directory. The packages used were `libgtk-4-1`, `libgraphene-1.0-0`, `libevent-2.1-7t64`,
   `libopus0`, `libgstreamer-plugins-base1.0-0`, `libgstreamer-gl1.0-0`,
   `libgstreamer-plugins-bad1.0-0`, `libflite1`, `libwebpdemux2`, `libavif16`, `libharfbuzz-icu0`,
   `libwebpmux3`, `libmanette-0.2-0`, `libenchant-2-2`, `libhyphen0`, `libsecret-1-0`,
   `libx264-164`, `libcairo-script-interpreter2`, `liborc-0.4-0t64`, `libdav1d7`, `libgav1-1`,
   `librav1e0`, `libsvtav1enc1d1`, `libyuv0`, `libabsl20220623t64` and `glib-networking`.
2. Extract each `.deb` with `dpkg-deb -x` into the same temporary root. Nothing is installed into
   the host filesystem.
3. Copy the downloaded Playwright `webkit-2359` directory into that temporary directory and edit
   only the copied `minibrowser-wpe/MiniBrowser` wrapper so its `LD_LIBRARY_PATH` appends the
   extracted `usr/lib/x86_64-linux-gnu` and `lib/x86_64-linux-gnu` directories.
4. Set `PLAYWRIGHT_BROWSERS_PATH` to the temporary directory, set `WEBKIT_LOCAL_LIBS` to those two
   extracted library directories, and set `PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1`. A direct
   Playwright API launch then completed (`WebKit 26.6`, `about:blank` loaded). Set
   `GIO_EXTRA_MODULES` to the extracted `usr/lib/x86_64-linux-gnu/gio/modules` for TLS support.

The copied browser is about 294 MB and the extracted packages remain outside the repository. This
is a reversible launch workaround, not a supported system setup. No host packages were installed.

The recorded commands used a temporary HTTPS proxy at `https://127.0.0.1:4175` forwarding to
the development server at `http://127.0.0.1:4173`. It was bound to loopback, used a one-day
self-signed certificate generated with OpenSSL, and blocked `/api/check` at the proxy. Browser
routes fulfilled the consent test's mocked upload before it reached that proxy. The proxy and its
certificate were removed after the run. Start an equivalent local HTTPS endpoint before using
these commands; `COMPAT_BASE_URL` selects an existing endpoint, it does not create one. The config
ignores certificate errors only for local HTTPS URLs on `127.0.0.1` or `localhost` with a port.

The recorded Firefox command:

```sh
COMPAT_BASE_URL=https://127.0.0.1:4175 pnpm exec playwright test --config playwright.compat.config.ts --project=firefox
```

The recorded isolated WebKit command used the copied browser and extracted packages described
above:

```sh
WEBKIT_LIB_TMP=/tmp/image-provenance-webkit-libs-20260918
RUNTIME_DIR="$WEBKIT_LIB_TMP/runtime"
export PLAYWRIGHT_BROWSERS_PATH="$RUNTIME_DIR"
export PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1
export WEBKIT_LOCAL_LIBS="$WEBKIT_LIB_TMP/root/usr/lib/x86_64-linux-gnu:$WEBKIT_LIB_TMP/root/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$RUNTIME_DIR/webkit-2359/minibrowser-wpe/lib:$RUNTIME_DIR/webkit-2359/minibrowser-wpe/sys/lib:$WEBKIT_LOCAL_LIBS"
export GIO_EXTRA_MODULES="$WEBKIT_LIB_TMP/root/usr/lib/x86_64-linux-gnu/gio/modules"
COMPAT_BASE_URL=https://127.0.0.1:4175 pnpm exec playwright test --config playwright.compat.config.ts --project=webkit
```

The local-only tests record and block non-local requests and abort `/api/check`. The consent test
intercepts `/api/check` and supplies a labelled mock response. No image bytes go to a provider.
These results are evidence for the recorded browser revisions and tested paths only.
Safari, iOS, Android and mobile device coverage were not run and are not implied by this file; the
320px test uses a desktop browser viewport.
