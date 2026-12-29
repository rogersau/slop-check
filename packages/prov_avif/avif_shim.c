/*
 * Hardened C11 shim bridging Blood's `prov_avif` to runtime-loaded `libheif.so.1`
 * (with dynamic `libheif-aomdec.so` AV1 plugin loaded via `heif_init(NULL)`).
 *
 * - Exports strictly `blood_avif_is_available`, `blood_avif_probe_dims`,
 *   and `blood_avif_decode_rgba`.
 * - Thread-safe lazy initialization via `pthread_once`; gracefully reports
 *   unavailable if `libheif.so.1` or its AV1 decoder plugin is absent.
 * - Enforces hard ceiling `<= 16384` per side (`heif_context_set_maximum_image_size_limit`),
 *   caller `max_side` and `max_pixels`, and overflow-safe `w * h * 4` bounds
 *   BEFORE decoding or writing RGBA8 output.
 * - Guarantees release of `heif_image`, `heif_image_handle`, and `heif_context`
 *   on every return/error path.
 */
#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int code;
    int subcode;
    const char *message;
} blood_heif_error;

typedef blood_heif_error (*fn_heif_init)(void *);
typedef void (*fn_heif_deinit)(void);
typedef int (*fn_heif_have_decoder)(int);
typedef void *(*fn_heif_context_alloc)(void);
typedef void (*fn_heif_context_free)(void *);
typedef void (*fn_heif_set_max_dim)(void *, int);
typedef void (*fn_heif_set_max_threads)(void *, int);
typedef blood_heif_error (*fn_heif_read_mem)(void *, const void *, size_t, void *);
typedef blood_heif_error (*fn_heif_get_primary)(void *, void **);
typedef int (*fn_heif_handle_dim)(const void *);
typedef blood_heif_error (*fn_heif_decode)(const void *, void **, int, int, void *);
typedef int (*fn_heif_img_dim)(const void *, int);
typedef const uint8_t *(*fn_heif_get_plane)(const void *, int, int *);
typedef void (*fn_heif_release)(const void *);

/* libheif C enum values (stable ABI across libheif 1.x) */
#define BLOOD_HEIF_COMPRESSION_AV1 4
#define BLOOD_HEIF_COLORSPACE_RGB 1
#define BLOOD_HEIF_CHROMA_INTERLEAVED_RGBA 11
#define BLOOD_HEIF_CHANNEL_INTERLEAVED 10

/* Product safety ceilings matching prov_types.MAX_SIDE and prov_types.MAX_PIXELS */
#define BLOOD_HEIF_HARD_MAX_SIDE 16384u
#define BLOOD_HEIF_HARD_MAX_PIXELS 40000000ULL
#define BLOOD_HEIF_MIN_CONTAINER_BYTES 16u

/* Distinct status/error codes returned to Blood */
#define BLOOD_AVIF_OK 0
#define BLOOD_AVIF_ERR_UNAVAILABLE_OR_ARGS -1
#define BLOOD_AVIF_ERR_ALLOC -2
#define BLOOD_AVIF_ERR_READ_CONTAINER -3
#define BLOOD_AVIF_ERR_NO_PRIMARY -4
#define BLOOD_AVIF_ERR_BAD_DIMS -5
#define BLOOD_AVIF_ERR_PIXELS_OR_BUF -6
#define BLOOD_AVIF_ERR_DECODE -7
#define BLOOD_AVIF_ERR_PLANE -8

#define BLOOD_LOAD_SYM(dst, name)          \
    do {                                   \
        void *sym_ = dlsym(g_heif_lib, (name)); \
        memcpy(&(dst), &sym_, sizeof(dst)); \
    } while (0)

static pthread_once_t g_heif_once = PTHREAD_ONCE_INIT;
static void *g_heif_lib = NULL;
static int g_heif_av1_ready = 0;

static fn_heif_context_alloc p_alloc = NULL;
static fn_heif_context_free p_free = NULL;
static fn_heif_set_max_dim p_set_limit = NULL;
static fn_heif_set_max_threads p_set_threads = NULL;
static fn_heif_read_mem p_read_mem = NULL;
static fn_heif_get_primary p_get_primary = NULL;
static fn_heif_handle_dim p_handle_w = NULL;
static fn_heif_handle_dim p_handle_h = NULL;
static fn_heif_decode p_decode = NULL;
static fn_heif_img_dim p_img_w = NULL;
static fn_heif_img_dim p_img_h = NULL;
static fn_heif_get_plane p_get_plane = NULL;
static fn_heif_release p_release_img = NULL;
static fn_heif_release p_release_hdl = NULL;

static void init_heif_once(void) {
    g_heif_lib = dlopen("libheif.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (g_heif_lib == NULL) {
        return;
    }

    fn_heif_init p_init = NULL;
    fn_heif_deinit p_deinit = NULL;
    fn_heif_have_decoder p_have = NULL;

    BLOOD_LOAD_SYM(p_init, "heif_init");
    BLOOD_LOAD_SYM(p_deinit, "heif_deinit");
    BLOOD_LOAD_SYM(p_have, "heif_have_decoder_for_format");
    BLOOD_LOAD_SYM(p_alloc, "heif_context_alloc");
    BLOOD_LOAD_SYM(p_free, "heif_context_free");
    BLOOD_LOAD_SYM(p_set_limit, "heif_context_set_maximum_image_size_limit");
    BLOOD_LOAD_SYM(p_set_threads, "heif_context_set_max_decoding_threads");
    BLOOD_LOAD_SYM(p_read_mem, "heif_context_read_from_memory_without_copy");
    BLOOD_LOAD_SYM(p_get_primary, "heif_context_get_primary_image_handle");
    BLOOD_LOAD_SYM(p_handle_w, "heif_image_handle_get_width");
    BLOOD_LOAD_SYM(p_handle_h, "heif_image_handle_get_height");
    BLOOD_LOAD_SYM(p_decode, "heif_decode_image");
    BLOOD_LOAD_SYM(p_img_w, "heif_image_get_width");
    BLOOD_LOAD_SYM(p_img_h, "heif_image_get_height");
    BLOOD_LOAD_SYM(p_get_plane, "heif_image_get_plane_readonly");
    BLOOD_LOAD_SYM(p_release_img, "heif_image_release");
    BLOOD_LOAD_SYM(p_release_hdl, "heif_image_handle_release");

    if (!p_init || !p_have || !p_alloc || !p_free || !p_set_limit ||
        !p_read_mem || !p_get_primary || !p_handle_w || !p_handle_h ||
        !p_decode || !p_img_w || !p_img_h || !p_get_plane ||
        !p_release_img || !p_release_hdl) {
        dlclose(g_heif_lib);
        g_heif_lib = NULL;
        return;
    }

    if (p_init(NULL).code != 0) {
        return;
    }

    if (p_have(BLOOD_HEIF_COMPRESSION_AV1) != 0) {
        g_heif_av1_ready = 1;
    } else if (p_deinit != NULL) {
        p_deinit();
    }
}

static uint32_t clamp_max_side(uint32_t requested) {
    return requested > BLOOD_HEIF_HARD_MAX_SIDE ? BLOOD_HEIF_HARD_MAX_SIDE : requested;
}

static uint64_t clamp_max_pixels(uint64_t requested) {
    return requested > BLOOD_HEIF_HARD_MAX_PIXELS ? BLOOD_HEIF_HARD_MAX_PIXELS : requested;
}

static int is_valid_side(int dim, uint32_t max_side) {
    return dim > 0 && (uint32_t)dim <= max_side;
}

static int compute_rgba_layout(
    uint32_t w,
    uint32_t h,
    uint64_t max_pixels,
    size_t *out_row_bytes,
    size_t *out_total_bytes
) {
    if (w == 0u || h == 0u || max_pixels == 0u) {
        return 0;
    }
    uint64_t uw = (uint64_t)w;
    uint64_t uh = (uint64_t)h;
    if (uw > UINT64_MAX / uh) {
        return 0;
    }
    uint64_t px = uw * uh;
    if (px == 0u || px > max_pixels) {
        return 0;
    }
    if (uw > (uint64_t)(SIZE_MAX / 4u) || uw > (uint64_t)(INT_MAX / 4)) {
        return 0;
    }
    if (px > (uint64_t)(SIZE_MAX / 4u)) {
        return 0;
    }
    size_t row = (size_t)uw * 4u;
    size_t total = (size_t)px * 4u;
    if (row == 0u || total / row != (size_t)uh) {
        return 0;
    }
    *out_row_bytes = row;
    *out_total_bytes = total;
    return 1;
}

int32_t blood_avif_is_available(void) {
    pthread_once(&g_heif_once, init_heif_once);
    return g_heif_av1_ready ? 1 : 0;
}

int32_t blood_avif_probe_dims(
    const uint8_t *in_ptr,
    size_t in_len,
    uint32_t max_side,
    uint32_t *out_w,
    uint32_t *out_h
) {
    if (out_w != NULL) {
        *out_w = 0u;
    }
    if (out_h != NULL) {
        *out_h = 0u;
    }

    pthread_once(&g_heif_once, init_heif_once);
    if (!g_heif_av1_ready || in_ptr == NULL || in_len < BLOOD_HEIF_MIN_CONTAINER_BYTES ||
        out_w == NULL || out_h == NULL || max_side == 0u) {
        return BLOOD_AVIF_ERR_UNAVAILABLE_OR_ARGS;
    }

    uint32_t eff_side = clamp_max_side(max_side);
    int32_t rc = BLOOD_AVIF_OK;
    void *ctx = NULL;
    void *hdl = NULL;

    ctx = p_alloc();
    if (ctx == NULL) {
        rc = BLOOD_AVIF_ERR_ALLOC;
        goto cleanup;
    }
    p_set_limit(ctx, (int)eff_side);
    if (p_set_threads != NULL) {
        p_set_threads(ctx, 1);
    }

    blood_heif_error err = p_read_mem(ctx, in_ptr, in_len, NULL);
    if (err.code != 0) {
        rc = BLOOD_AVIF_ERR_READ_CONTAINER;
        goto cleanup;
    }

    err = p_get_primary(ctx, &hdl);
    if (err.code != 0 || hdl == NULL) {
        rc = BLOOD_AVIF_ERR_NO_PRIMARY;
        goto cleanup;
    }

    int w = p_handle_w(hdl);
    int h = p_handle_h(hdl);
    if (!is_valid_side(w, eff_side) || !is_valid_side(h, eff_side)) {
        rc = BLOOD_AVIF_ERR_BAD_DIMS;
        goto cleanup;
    }

    *out_w = (uint32_t)w;
    *out_h = (uint32_t)h;

cleanup:
    if (hdl != NULL) {
        p_release_hdl(hdl);
    }
    if (ctx != NULL) {
        p_free(ctx);
    }
    return rc;
}

int32_t blood_avif_decode_rgba(
    const uint8_t *in_ptr,
    size_t in_len,
    uint64_t max_pixels,
    uint32_t max_side,
    uint8_t *out_ptr,
    size_t out_len,
    uint32_t *out_w,
    uint32_t *out_h
) {
    if (out_w != NULL) {
        *out_w = 0u;
    }
    if (out_h != NULL) {
        *out_h = 0u;
    }

    pthread_once(&g_heif_once, init_heif_once);
    if (!g_heif_av1_ready || in_ptr == NULL || in_len < BLOOD_HEIF_MIN_CONTAINER_BYTES ||
        out_ptr == NULL || out_w == NULL || out_h == NULL ||
        max_pixels == 0u || max_side == 0u) {
        return BLOOD_AVIF_ERR_UNAVAILABLE_OR_ARGS;
    }

    uint32_t eff_side = clamp_max_side(max_side);
    uint64_t eff_pixels = clamp_max_pixels(max_pixels);
    int32_t rc = BLOOD_AVIF_OK;
    void *ctx = NULL;
    void *hdl = NULL;
    void *img = NULL;

    ctx = p_alloc();
    if (ctx == NULL) {
        rc = BLOOD_AVIF_ERR_ALLOC;
        goto cleanup;
    }
    p_set_limit(ctx, (int)eff_side);
    if (p_set_threads != NULL) {
        p_set_threads(ctx, 2);
    }

    blood_heif_error err = p_read_mem(ctx, in_ptr, in_len, NULL);
    if (err.code != 0) {
        rc = BLOOD_AVIF_ERR_READ_CONTAINER;
        goto cleanup;
    }

    err = p_get_primary(ctx, &hdl);
    if (err.code != 0 || hdl == NULL) {
        rc = BLOOD_AVIF_ERR_NO_PRIMARY;
        goto cleanup;
    }

    int w = p_handle_w(hdl);
    int h = p_handle_h(hdl);
    if (!is_valid_side(w, eff_side) || !is_valid_side(h, eff_side)) {
        rc = BLOOD_AVIF_ERR_BAD_DIMS;
        goto cleanup;
    }

    size_t row_bytes = 0u;
    size_t total_bytes = 0u;
    if (!compute_rgba_layout((uint32_t)w, (uint32_t)h, eff_pixels, &row_bytes, &total_bytes) ||
        out_len < total_bytes) {
        rc = BLOOD_AVIF_ERR_PIXELS_OR_BUF;
        goto cleanup;
    }

    err = p_decode(hdl, &img, BLOOD_HEIF_COLORSPACE_RGB, BLOOD_HEIF_CHROMA_INTERLEAVED_RGBA, NULL);
    if (err.code != 0 || img == NULL) {
        rc = BLOOD_AVIF_ERR_DECODE;
        goto cleanup;
    }

    int dw = p_img_w(img, BLOOD_HEIF_CHANNEL_INTERLEAVED);
    int dh = p_img_h(img, BLOOD_HEIF_CHANNEL_INTERLEAVED);
    int stride = 0;
    const uint8_t *plane = p_get_plane(img, BLOOD_HEIF_CHANNEL_INTERLEAVED, &stride);
    if (plane == NULL || dw != w || dh != h || stride < 0 ||
        (size_t)stride < row_bytes || (size_t)stride > SIZE_MAX / (size_t)h) {
        rc = BLOOD_AVIF_ERR_PLANE;
        goto cleanup;
    }

    for (int y = 0; y < h; y++) {
        memcpy(
            out_ptr + (size_t)y * row_bytes,
            plane + (size_t)y * (size_t)stride,
            row_bytes
        );
    }

    *out_w = (uint32_t)w;
    *out_h = (uint32_t)h;

cleanup:
    if (img != NULL) {
        p_release_img(img);
    }
    if (hdl != NULL) {
        p_release_hdl(hdl);
    }
    if (ctx != NULL) {
        p_free(ctx);
    }
    return rc;
}
