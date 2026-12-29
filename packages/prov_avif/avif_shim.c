/*
 * Minimal C11 shim bridging Blood's `prov_avif` to runtime-loaded `libheif.so.1`
 * (with dynamic `libheif-aomdec.so` AV1 plugin).
 *
 * - Exports strictly `blood_avif_is_available`, `blood_avif_probe_dims`,
 *   and `blood_avif_decode_rgba`.
 * - Never fails link or process startup if `libheif.so.1` is absent on the host.
 * - Enforces caller-supplied `max_dim` before decoding to prevent pixel bombs.
 */
#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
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
typedef int (*fn_heif_have_decoder)(int);
typedef void *(*fn_heif_context_alloc)(void);
typedef void (*fn_heif_context_free)(void *);
typedef void (*fn_heif_set_max_dim)(void *, int);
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

static pthread_once_t g_heif_once = PTHREAD_ONCE_INIT;
static void *g_heif_lib = NULL;
static int g_heif_av1_ready = 0;

static fn_heif_context_alloc p_alloc = NULL;
static fn_heif_context_free p_free = NULL;
static fn_heif_set_max_dim p_set_limit = NULL;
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

    fn_heif_init p_init = (fn_heif_init)dlsym(g_heif_lib, "heif_init");
    fn_heif_have_decoder p_have = (fn_heif_have_decoder)dlsym(g_heif_lib, "heif_have_decoder_for_format");
    p_alloc = (fn_heif_context_alloc)dlsym(g_heif_lib, "heif_context_alloc");
    p_free = (fn_heif_context_free)dlsym(g_heif_lib, "heif_context_free");
    p_set_limit = (fn_heif_set_max_dim)dlsym(g_heif_lib, "heif_context_set_maximum_image_size_limit");
    p_read_mem = (fn_heif_read_mem)dlsym(g_heif_lib, "heif_context_read_from_memory_without_copy");
    p_get_primary = (fn_heif_get_primary)dlsym(g_heif_lib, "heif_context_get_primary_image_handle");
    p_handle_w = (fn_heif_handle_dim)dlsym(g_heif_lib, "heif_image_handle_get_width");
    p_handle_h = (fn_heif_handle_dim)dlsym(g_heif_lib, "heif_image_handle_get_height");
    p_decode = (fn_heif_decode)dlsym(g_heif_lib, "heif_decode_image");
    p_img_w = (fn_heif_img_dim)dlsym(g_heif_lib, "heif_image_get_width");
    p_img_h = (fn_heif_img_dim)dlsym(g_heif_lib, "heif_image_get_height");
    p_get_plane = (fn_heif_get_plane)dlsym(g_heif_lib, "heif_image_get_plane_readonly");
    p_release_img = (fn_heif_release)dlsym(g_heif_lib, "heif_image_release");
    p_release_hdl = (fn_heif_release)dlsym(g_heif_lib, "heif_image_handle_release");

    if (!p_init || !p_have || !p_alloc || !p_free || !p_read_mem || !p_get_primary ||
        !p_handle_w || !p_handle_h || !p_decode || !p_img_w || !p_img_h ||
        !p_get_plane || !p_release_img || !p_release_hdl) {
        return;
    }

    if (p_init(NULL).code != 0) {
        return;
    }

    if (p_have(BLOOD_HEIF_COMPRESSION_AV1) != 0) {
        g_heif_av1_ready = 1;
    }
}

int32_t blood_avif_is_available(void) {
    pthread_once(&g_heif_once, init_heif_once);
    return g_heif_av1_ready ? 1 : 0;
}

int32_t blood_avif_probe_dims(
    const uint8_t *in_ptr,
    size_t in_len,
    uint32_t max_dim,
    uint32_t *out_w,
    uint32_t *out_h
) {
    pthread_once(&g_heif_once, init_heif_once);
    if (!g_heif_av1_ready || in_ptr == NULL || in_len == 0 || out_w == NULL || out_h == NULL) {
        return -1;
    }

    void *ctx = p_alloc();
    if (ctx == NULL) {
        return -2;
    }
    if (p_set_limit != NULL && max_dim > 0 && max_dim <= 65535u) {
        p_set_limit(ctx, (int)max_dim);
    }

    blood_heif_error err = p_read_mem(ctx, in_ptr, in_len, NULL);
    if (err.code != 0) {
        p_free(ctx);
        return -3;
    }

    void *hdl = NULL;
    err = p_get_primary(ctx, &hdl);
    if (err.code != 0 || hdl == NULL) {
        p_free(ctx);
        return -4;
    }

    int w = p_handle_w(hdl);
    int h = p_handle_h(hdl);
    p_release_hdl(hdl);
    p_free(ctx);

    if (w <= 0 || h <= 0 || (max_dim > 0 && ((uint32_t)w > max_dim || (uint32_t)h > max_dim))) {
        return -5;
    }

    *out_w = (uint32_t)w;
    *out_h = (uint32_t)h;
    return 0;
}

int32_t blood_avif_decode_rgba(
    const uint8_t *in_ptr,
    size_t in_len,
    uint32_t max_dim,
    uint8_t *out_ptr,
    size_t out_len,
    uint32_t *out_w,
    uint32_t *out_h
) {
    pthread_once(&g_heif_once, init_heif_once);
    if (!g_heif_av1_ready || in_ptr == NULL || in_len == 0 ||
        out_ptr == NULL || out_w == NULL || out_h == NULL) {
        return -1;
    }

    void *ctx = p_alloc();
    if (ctx == NULL) {
        return -2;
    }
    if (p_set_limit != NULL && max_dim > 0 && max_dim <= 65535u) {
        p_set_limit(ctx, (int)max_dim);
    }

    blood_heif_error err = p_read_mem(ctx, in_ptr, in_len, NULL);
    if (err.code != 0) {
        p_free(ctx);
        return -3;
    }

    void *hdl = NULL;
    err = p_get_primary(ctx, &hdl);
    if (err.code != 0 || hdl == NULL) {
        p_free(ctx);
        return -4;
    }

    int w = p_handle_w(hdl);
    int h = p_handle_h(hdl);
    if (w <= 0 || h <= 0 || (max_dim > 0 && ((uint32_t)w > max_dim || (uint32_t)h > max_dim))) {
        p_release_hdl(hdl);
        p_free(ctx);
        return -5;
    }

    size_t row_bytes = (size_t)w * 4u;
    size_t total_bytes = row_bytes * (size_t)h;
    if (total_bytes / 4u / (size_t)w != (size_t)h || out_len < total_bytes) {
        p_release_hdl(hdl);
        p_free(ctx);
        return -6;
    }

    void *img = NULL;
    err = p_decode(hdl, &img, BLOOD_HEIF_COLORSPACE_RGB, BLOOD_HEIF_CHROMA_INTERLEAVED_RGBA, NULL);
    if (err.code != 0 || img == NULL) {
        p_release_hdl(hdl);
        p_free(ctx);
        return -7;
    }

    int dw = p_img_w(img, BLOOD_HEIF_CHANNEL_INTERLEAVED);
    int dh = p_img_h(img, BLOOD_HEIF_CHANNEL_INTERLEAVED);
    int stride = 0;
    const uint8_t *plane = p_get_plane(img, BLOOD_HEIF_CHANNEL_INTERLEAVED, &stride);
    if (plane == NULL || dw != w || dh != h || stride < (int)row_bytes) {
        p_release_img(img);
        p_release_hdl(hdl);
        p_free(ctx);
        return -8;
    }

    for (int y = 0; y < h; y++) {
        memcpy(out_ptr + (size_t)y * row_bytes, plane + (size_t)y * (size_t)stride, row_bytes);
    }

    p_release_img(img);
    p_release_hdl(hdl);
    p_free(ctx);

    *out_w = (uint32_t)w;
    *out_h = (uint32_t)h;
    return 0;
}
