/* Freestanding C11 runtime support for `prov_wasm`.
 *
 * Targets:
 *   1. `wasm32-unknown-unknown --emit cdylib`:
 *        - Zero `#include`s, ZERO host imports (`imports: []`).
 *        - Uses Blood's own `blood_alloc` / `blood_free` runtime symbols.
 *        - WASI I/O helpers compile to pure no-op stubs (no WASI imports emitted).
 *   2. `wasm32-wasip1`:
 *        - Zero `#include`s (avoids host libc header mismatches during cross-compile).
 *        - Uses standard `wasi_snapshot_preview1` imports for CLI argv & preopen file I/O.
 *   3. Native host (`blood test`):
 *        - Uses standard libc `malloc`/`free` and `stdio.h` file I/O so native unit tests
 *          can exercise every `@export` C-ABI function and WASI CLI command end-to-end.
 */

typedef __UINT8_TYPE__ pw_u8;
typedef __UINT16_TYPE__ pw_u16;
typedef __UINT32_TYPE__ pw_u32;
typedef __INT32_TYPE__ pw_i32;
typedef __UINT64_TYPE__ pw_u64;
typedef __INT64_TYPE__ pw_i64;
typedef __SIZE_TYPE__ pw_usize;

#define PW_MAX_IO_BYTES (32U * 1024U * 1024U)
#define PW_ERR_CAP 1024U

#if defined(__wasm__) && !defined(__wasi__)
extern void *blood_alloc(pw_usize size, pw_usize align);
extern void blood_free(void *ptr, pw_usize size);

static void *pw_raw_alloc(pw_usize size) {
    return blood_alloc(size, 16);
}

static void pw_raw_free(void *ptr, pw_usize size) {
    blood_free(ptr, size);
}
#elif defined(__wasi__)
static void *pw_raw_alloc(pw_usize size) {
    (void)size;
    return 0;
}

static void pw_raw_free(void *ptr, pw_usize size) {
    (void)ptr;
    (void)size;
}
#else
#include <stdio.h>
#include <stdlib.h>

static void *pw_raw_alloc(pw_usize size) {
    return malloc(size);
}

static void pw_raw_free(void *ptr, pw_usize size) {
    (void)size;
    free(ptr);
}
#endif

static pw_u8 g_err_buf[PW_ERR_CAP];
static pw_u32 g_err_len = 0;
static pw_u32 g_clock_epoch = 0;

/* Bounded stateful SLOP model handle cache (eliminates per-scan 23.7 MB JS->Wasm copies
 * and repeated SHA-256 verification). Works identically in wasm32-unknown-unknown and native. */
#define PW_SLOP_MAX_SLOTS 4U
#define PW_SLOP_MAX_BYTES (128U * 1024U * 1024U)

typedef struct {
    pw_u32 handle;
    pw_u8 *bytes;
    pw_usize len;
    pw_u8 sha256[64];
    pw_u32 sha_len;
} pw_slop_slot_t;

static pw_slop_slot_t g_slop_slots[PW_SLOP_MAX_SLOTS];
static pw_u32 g_slop_next_handle = 1U;
static pw_u32 g_slop_evict_cursor = 0U;

static int pw_slop_memeq(const pw_u8 *a, const pw_u8 *b, pw_usize n) {
    for (pw_usize i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return 0;
        }
    }
    return 1;
}

pw_u32 pw_slop_store(const pw_u8 *bytes, pw_usize len, const pw_u8 *sha, pw_usize sha_len) {
    if (bytes == 0 || len == 0 || len > PW_SLOP_MAX_BYTES || sha == 0 || sha_len != 64U) {
        return 0U;
    }
    /* Idempotent reuse if an identical SHA-256 + length is already loaded */
    for (pw_u32 i = 0; i < PW_SLOP_MAX_SLOTS; i++) {
        if (g_slop_slots[i].handle != 0U
            && g_slop_slots[i].len == len
            && g_slop_slots[i].sha_len == 64U
            && pw_slop_memeq(g_slop_slots[i].sha256, sha, 64U)) {
            return g_slop_slots[i].handle;
        }
    }
    /* Find an empty slot, or evict oldest slot round-robin */
    pw_u32 slot_idx = PW_SLOP_MAX_SLOTS;
    for (pw_u32 i = 0; i < PW_SLOP_MAX_SLOTS; i++) {
        if (g_slop_slots[i].handle == 0U) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx == PW_SLOP_MAX_SLOTS) {
        slot_idx = g_slop_evict_cursor % PW_SLOP_MAX_SLOTS;
        g_slop_evict_cursor++;
        if (g_slop_slots[slot_idx].bytes != 0) {
            pw_raw_free(g_slop_slots[slot_idx].bytes, g_slop_slots[slot_idx].len);
            g_slop_slots[slot_idx].bytes = 0;
            g_slop_slots[slot_idx].len = 0;
            g_slop_slots[slot_idx].handle = 0U;
            g_slop_slots[slot_idx].sha_len = 0U;
        }
    }
    pw_u8 *copy = (pw_u8 *)pw_raw_alloc(len);
    if (copy == 0) {
        return 0U;
    }
    for (pw_usize i = 0; i < len; i++) {
        copy[i] = bytes[i];
    }
    pw_u32 handle = g_slop_next_handle++;
    if (handle == 0U) {
        handle = g_slop_next_handle++;
    }
    g_slop_slots[slot_idx].handle = handle;
    g_slop_slots[slot_idx].bytes = copy;
    g_slop_slots[slot_idx].len = len;
    for (pw_u32 i = 0; i < 64U; i++) {
        g_slop_slots[slot_idx].sha256[i] = sha[i];
    }
    g_slop_slots[slot_idx].sha_len = 64U;
    return handle;
}

pw_u32 pw_slop_len(pw_u32 handle) {
    if (handle == 0U) {
        return 0U;
    }
    for (pw_u32 i = 0; i < PW_SLOP_MAX_SLOTS; i++) {
        if (g_slop_slots[i].handle == handle) {
            return (pw_u32)g_slop_slots[i].len;
        }
    }
    return 0U;
}

pw_u32 pw_slop_read(pw_u32 handle, pw_u8 *out, pw_usize cap) {
    if (handle == 0U || out == 0) {
        return 0U;
    }
    for (pw_u32 i = 0; i < PW_SLOP_MAX_SLOTS; i++) {
        if (g_slop_slots[i].handle == handle) {
            pw_usize n = g_slop_slots[i].len;
            if (cap < n) {
                return 0U;
            }
            const pw_u8 *src = g_slop_slots[i].bytes;
            for (pw_usize j = 0; j < n; j++) {
                out[j] = src[j];
            }
            return (pw_u32)n;
        }
    }
    return 0U;
}

pw_u32 pw_slop_sha(pw_u32 handle, pw_u8 *out, pw_usize cap) {
    if (handle == 0U || out == 0 || cap < 64U) {
        return 0U;
    }
    for (pw_u32 i = 0; i < PW_SLOP_MAX_SLOTS; i++) {
        if (g_slop_slots[i].handle == handle && g_slop_slots[i].sha_len == 64U) {
            for (pw_u32 j = 0; j < 64U; j++) {
                out[j] = g_slop_slots[i].sha256[j];
            }
            return 64U;
        }
    }
    return 0U;
}

pw_u32 pw_slop_release(pw_u32 handle) {
    if (handle == 0U) {
        return 0U;
    }
    for (pw_u32 i = 0; i < PW_SLOP_MAX_SLOTS; i++) {
        if (g_slop_slots[i].handle == handle) {
            if (g_slop_slots[i].bytes != 0) {
                pw_raw_free(g_slop_slots[i].bytes, g_slop_slots[i].len);
            }
            g_slop_slots[i].handle = 0U;
            g_slop_slots[i].bytes = 0;
            g_slop_slots[i].len = 0;
            g_slop_slots[i].sha_len = 0U;
            return 1U;
        }
    }
    return 0U;
}

void pw_clock_set(pw_u32 epoch_secs) {
    g_clock_epoch = epoch_secs;
}

pw_u32 pw_clock_get(void) {
    return g_clock_epoch;
}

pw_u8 *pw_buf_alloc(pw_usize len) {
    if (len == 0 || len > 0x7FFFFFFFU) {
        return 0;
    }
    return (pw_u8 *)pw_raw_alloc(len);
}

pw_u8 *pw_buf_alloc_copy(const pw_u8 *src, pw_usize len) {
    if (src == 0 || len == 0 || len > 0x7FFFFFFFU) {
        return 0;
    }
    pw_u8 *dst = (pw_u8 *)pw_raw_alloc(len);
    if (dst == 0) {
        return 0;
    }
    for (pw_usize i = 0; i < len; i++) {
        dst[i] = src[i];
    }
    return dst;
}

void pw_buf_free(pw_u8 *ptr, pw_usize len) {
    if (ptr == 0 || ptr == g_err_buf) {
        return;
    }
    pw_raw_free(ptr, len);
}

void pw_err_set(const pw_u8 *ptr, pw_usize len) {
    if (ptr == 0 || len == 0) {
        g_err_len = 0;
        return;
    }
    if (len > PW_ERR_CAP) {
        len = PW_ERR_CAP;
    }
    for (pw_usize i = 0; i < len; i++) {
        g_err_buf[i] = ptr[i];
    }
    g_err_len = (pw_u32)len;
}

pw_u32 pw_err_get(pw_u8 *out, pw_usize cap) {
    pw_u32 n = g_err_len;
    if (out == 0 || cap == 0) {
        return n;
    }
    if ((pw_usize)n > cap) {
        n = (pw_u32)cap;
    }
    for (pw_u32 i = 0; i < n; i++) {
        out[i] = g_err_buf[i];
    }
    return n;
}

#if defined(__wasi__)

typedef struct {
    pw_u32 buf;
    pw_u32 buf_len;
} pw_wasi_iovec_t;

typedef struct {
    pw_u8 tag;
    pw_u8 _pad[3];
    pw_u32 name_len;
} pw_wasi_prestat_t;

__attribute__((import_module("wasi_snapshot_preview1"), import_name("args_sizes_get")))
extern pw_u16 pw_imp_args_sizes_get(pw_u32 *argc, pw_u32 *argv_buf_size);

__attribute__((import_module("wasi_snapshot_preview1"), import_name("args_get")))
extern pw_u16 pw_imp_args_get(pw_u32 *argv, pw_u8 *argv_buf);

__attribute__((import_module("wasi_snapshot_preview1"), import_name("fd_prestat_get")))
extern pw_u16 pw_imp_fd_prestat_get(pw_u32 fd, pw_wasi_prestat_t *buf);

__attribute__((import_module("wasi_snapshot_preview1"), import_name("fd_prestat_dir_name")))
extern pw_u16 pw_imp_fd_prestat_dir_name(pw_u32 fd, pw_u8 *path, pw_u32 path_len);

__attribute__((import_module("wasi_snapshot_preview1"), import_name("path_open")))
extern pw_u16 pw_imp_path_open(
    pw_u32 dirfd,
    pw_u32 dirflags,
    const pw_u8 *path,
    pw_u32 path_len,
    pw_u16 oflags,
    pw_u64 fs_rights_base,
    pw_u64 fs_rights_inheriting,
    pw_u16 fdflags,
    pw_u32 *opened_fd
);

__attribute__((import_module("wasi_snapshot_preview1"), import_name("fd_read")))
extern pw_u16 pw_imp_fd_read(pw_u32 fd, const pw_wasi_iovec_t *iovs, pw_u32 iovs_len, pw_u32 *nread);

__attribute__((import_module("wasi_snapshot_preview1"), import_name("fd_write")))
extern pw_u16 pw_imp_fd_write(pw_u32 fd, const pw_wasi_iovec_t *iovs, pw_u32 iovs_len, pw_u32 *nwritten);

__attribute__((import_module("wasi_snapshot_preview1"), import_name("fd_close")))
extern pw_u16 pw_imp_fd_close(pw_u32 fd);

static pw_u32 g_wasi_argv_ptrs[256];
static pw_u8 g_wasi_argv_buf[32768];
static pw_u32 g_wasi_argc = 0;
static int g_wasi_args_loaded = 0;

static void pw_wasi_ensure_args(void) {
    if (g_wasi_args_loaded) {
        return;
    }
    g_wasi_args_loaded = 1;
    pw_u32 argc = 0;
    pw_u32 buf_sz = 0;
    if (pw_imp_args_sizes_get(&argc, &buf_sz) != 0) {
        return;
    }
    if (argc > 256U || buf_sz > sizeof(g_wasi_argv_buf)) {
        return;
    }
    if (pw_imp_args_get(g_wasi_argv_ptrs, g_wasi_argv_buf) != 0) {
        return;
    }
    g_wasi_argc = argc;
}

pw_u32 pw_wasi_argc(void) {
    pw_wasi_ensure_args();
    return g_wasi_argc;
}

pw_i32 pw_wasi_arg(pw_u32 idx, pw_u8 *out, pw_usize cap) {
    pw_wasi_ensure_args();
    if (idx >= g_wasi_argc) {
        return -1;
    }
    const pw_u8 *s = (const pw_u8 *)(pw_usize)g_wasi_argv_ptrs[idx];
    pw_usize len = 0;
    while (s[len] != 0) {
        len++;
    }
    if (out != 0 && cap > 0) {
        pw_usize n = len < cap ? len : cap;
        for (pw_usize i = 0; i < n; i++) {
            out[i] = s[i];
        }
    }
    return (pw_i32)len;
}

static int pw_bytes_eq(const pw_u8 *a, const pw_u8 *b, pw_usize n) {
    for (pw_usize i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return 0;
        }
    }
    return 1;
}

static int pw_wasi_resolve_preopen(
    const pw_u8 *path,
    pw_usize path_len,
    pw_u32 *out_dirfd,
    const pw_u8 **out_rel,
    pw_usize *out_rel_len
) {
    if (path == 0 || path_len == 0) {
        return -1;
    }
    /* Strip leading "./" from relative paths */
    while (path_len >= 2 && path[0] == '.' && path[1] == '/') {
        path += 2;
        path_len -= 2;
    }
    if (path_len == 0) {
        return -1;
    }

    int is_abs = (path[0] == '/');
    pw_u32 best_fd = 0;
    pw_usize best_skip = 0;
    pw_usize best_score = 0;
    int found = 0;

    for (pw_u32 fd = 3; fd < 128; fd++) {
        pw_wasi_prestat_t ps;
        if (pw_imp_fd_prestat_get(fd, &ps) != 0) {
            break;
        }
        if (ps.tag != 0) {
            continue;
        }
        pw_u8 dname[1024];
        if (ps.name_len >= sizeof(dname)) {
            continue;
        }
        if (pw_imp_fd_prestat_dir_name(fd, dname, ps.name_len) != 0) {
            continue;
        }
        pw_usize dlen = ps.name_len;
        while (dlen > 0 && dname[dlen - 1] == 0) {
            dlen--;
        }
        while (dlen > 1 && dname[dlen - 1] == '/') {
            dlen--;
        }

        if (!is_abs) {
            /* Exact relative prefix match (e.g., preopen "public" + "public/examples/...") */
            if (dlen > 0 && !(dlen == 1 && dname[0] == '.') && !(dlen == 1 && dname[0] == '/')) {
                if (path_len > dlen && path[dlen] == '/' && pw_bytes_eq(path, dname, dlen)) {
                    pw_usize score = dlen + 2;
                    if (!found || score > best_score) {
                        best_fd = fd;
                        best_skip = dlen + 1;
                        best_score = score;
                        found = 1;
                    }
                    continue;
                }
            }
            /* Preopen "." matches any relative path */
            if (dlen == 1 && dname[0] == '.') {
                if (!found || best_score < 2) {
                    best_fd = fd;
                    best_skip = 0;
                    best_score = 2;
                    found = 1;
                }
                continue;
            }
            /* Fallback: first preopen if caller passed bare relative path under preopen root */
            if (!found) {
                best_fd = fd;
                best_skip = 0;
                best_score = 1;
                found = 1;
            }
        } else {
            /* Absolute path matching "/" or "/prefix/..." */
            if (dlen == 1 && dname[0] == '/') {
                if (!found || best_score < 1) {
                    best_fd = fd;
                    best_skip = 1;
                    best_score = 1;
                    found = 1;
                }
            } else if (path_len > dlen && path[dlen] == '/' && pw_bytes_eq(path, dname, dlen)) {
                pw_usize score = dlen + 1;
                if (!found || score > best_score) {
                    best_fd = fd;
                    best_skip = dlen + 1;
                    best_score = score;
                    found = 1;
                }
            }
        }
    }

    if (!found) {
        return -1;
    }
    const pw_u8 *rel = path + best_skip;
    pw_usize rel_len = path_len - best_skip;
    while (rel_len > 0 && rel[0] == '/') {
        rel++;
        rel_len--;
    }
    if (rel_len == 0) {
        return -1;
    }
    *out_dirfd = best_fd;
    *out_rel = rel;
    *out_rel_len = rel_len;
    return 0;
}

pw_i64 pw_wasi_read_file_size(const pw_u8 *path, pw_usize path_len) {
    pw_u32 dirfd = 0;
    const pw_u8 *rel = 0;
    pw_usize rel_len = 0;
    if (pw_wasi_resolve_preopen(path, path_len, &dirfd, &rel, &rel_len) != 0) {
        return -1;
    }
    pw_u32 fd = 0;
    pw_u64 rights = (1ULL << 1);
    if (pw_imp_path_open(dirfd, 1, rel, (pw_u32)rel_len, 0, rights, 0, 0, &fd) != 0) {
        return -2;
    }
    pw_u8 chunk[8192];
    pw_i64 total = 0;
    for (;;) {
        pw_wasi_iovec_t iov;
        iov.buf = (pw_u32)(pw_usize)chunk;
        iov.buf_len = sizeof(chunk);
        pw_u32 nread = 0;
        if (pw_imp_fd_read(fd, &iov, 1, &nread) != 0) {
            pw_imp_fd_close(fd);
            return -3;
        }
        if (nread == 0) {
            break;
        }
        total += (pw_i64)nread;
        if (total > (pw_i64)PW_MAX_IO_BYTES) {
            pw_imp_fd_close(fd);
            return -4;
        }
    }
    pw_imp_fd_close(fd);
    return total;
}

pw_i64 pw_wasi_read_file(const pw_u8 *path, pw_usize path_len, pw_u8 *out, pw_usize cap) {
    pw_u32 dirfd = 0;
    const pw_u8 *rel = 0;
    pw_usize rel_len = 0;
    if (pw_wasi_resolve_preopen(path, path_len, &dirfd, &rel, &rel_len) != 0) {
        return -1;
    }
    pw_u32 fd = 0;
    pw_u64 rights = (1ULL << 1);
    if (pw_imp_path_open(dirfd, 1, rel, (pw_u32)rel_len, 0, rights, 0, 0, &fd) != 0) {
        return -2;
    }
    pw_usize pos = 0;
    while (pos < cap) {
        pw_wasi_iovec_t iov;
        iov.buf = (pw_u32)(pw_usize)(out + pos);
        iov.buf_len = (pw_u32)(cap - pos);
        pw_u32 nread = 0;
        if (pw_imp_fd_read(fd, &iov, 1, &nread) != 0) {
            pw_imp_fd_close(fd);
            return -3;
        }
        if (nread == 0) {
            break;
        }
        pos += (pw_usize)nread;
    }
    pw_imp_fd_close(fd);
    return (pw_i64)pos;
}

pw_i32 pw_wasi_write_file(const pw_u8 *path, pw_usize path_len, const pw_u8 *data, pw_usize data_len) {
    pw_u32 dirfd = 0;
    const pw_u8 *rel = 0;
    pw_usize rel_len = 0;
    if (pw_wasi_resolve_preopen(path, path_len, &dirfd, &rel, &rel_len) != 0) {
        return -1;
    }
    pw_u32 fd = 0;
    /* oflags: O_CREAT(1) | O_TRUNC(8) = 9; rights: FD_WRITE(1<<6) | FD_FILESTAT_SET_SIZE(1<<22) */
    pw_u64 rights = (1ULL << 6) | (1ULL << 22);
    if (pw_imp_path_open(dirfd, 1, rel, (pw_u32)rel_len, 9, rights, 0, 0, &fd) != 0) {
        return -2;
    }
    pw_usize pos = 0;
    while (pos < data_len) {
        pw_wasi_iovec_t iov;
        iov.buf = (pw_u32)(pw_usize)(data + pos);
        iov.buf_len = (pw_u32)(data_len - pos);
        pw_u32 nw = 0;
        if (pw_imp_fd_write(fd, &iov, 1, &nw) != 0) {
            pw_imp_fd_close(fd);
            return -3;
        }
        if (nw == 0) {
            pw_imp_fd_close(fd);
            return -4;
        }
        pos += (pw_usize)nw;
    }
    pw_imp_fd_close(fd);
    return 0;
}

#elif defined(__wasm__)

/* Zero-import stubs for freestanding `wasm32-unknown-unknown --emit cdylib` builds. */
pw_u32 pw_wasi_argc(void) { return 0; }
pw_i32 pw_wasi_arg(pw_u32 idx, pw_u8 *out, pw_usize cap) { (void)idx; (void)out; (void)cap; return -1; }
pw_i64 pw_wasi_read_file_size(const pw_u8 *path, pw_usize path_len) { (void)path; (void)path_len; return -1; }
pw_i64 pw_wasi_read_file(const pw_u8 *path, pw_usize path_len, pw_u8 *out, pw_usize cap) { (void)path; (void)path_len; (void)out; (void)cap; return -1; }
pw_i32 pw_wasi_write_file(const pw_u8 *path, pw_usize path_len, const pw_u8 *data, pw_usize data_len) { (void)path; (void)path_len; (void)data; (void)data_len; return -1; }

#else

/* Native host implementation used by `blood test` to exercise the WASI CLI runner on real files. */
static int pw_copy_cpath(const pw_u8 *path, pw_usize len, char *buf, pw_usize cap) {
    if (path == 0 || len == 0 || len >= cap) {
        return -1;
    }
    for (pw_usize i = 0; i < len; i++) {
        if (path[i] == 0) {
            return -1;
        }
        buf[i] = (char)path[i];
    }
    buf[len] = '\0';
    return 0;
}

pw_u32 pw_wasi_argc(void) { return 0; }
pw_i32 pw_wasi_arg(pw_u32 idx, pw_u8 *out, pw_usize cap) { (void)idx; (void)out; (void)cap; return -1; }

pw_i64 pw_wasi_read_file_size(const pw_u8 *path, pw_usize path_len) {
    char cpath[4096];
    if (pw_copy_cpath(path, path_len, cpath, sizeof(cpath)) != 0) {
        return -1;
    }
    FILE *f = fopen(cpath, "rb");
    if (f == 0) {
        return -2;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -3;
    }
    long sz = ftell(f);
    fclose(f);
    if (sz < 0 || (pw_u64)sz > (pw_u64)PW_MAX_IO_BYTES) {
        return -4;
    }
    return (pw_i64)sz;
}

pw_i64 pw_wasi_read_file(const pw_u8 *path, pw_usize path_len, pw_u8 *out, pw_usize cap) {
    char cpath[4096];
    if (pw_copy_cpath(path, path_len, cpath, sizeof(cpath)) != 0) {
        return -1;
    }
    FILE *f = fopen(cpath, "rb");
    if (f == 0) {
        return -2;
    }
    pw_usize nr = fread(out, 1, cap, f);
    int err = ferror(f);
    fclose(f);
    if (err != 0) {
        return -3;
    }
    return (pw_i64)nr;
}

pw_i32 pw_wasi_write_file(const pw_u8 *path, pw_usize path_len, const pw_u8 *data, pw_usize data_len) {
    char cpath[4096];
    if (pw_copy_cpath(path, path_len, cpath, sizeof(cpath)) != 0) {
        return -1;
    }
    FILE *f = fopen(cpath, "wb");
    if (f == 0) {
        return -2;
    }
    if (data_len > 0) {
        pw_usize nw = fwrite(data, 1, data_len, f);
        if (nw != data_len) {
            fclose(f);
            return -3;
        }
    }
    if (fclose(f) != 0) {
        return -4;
    }
    return 0;
}

#endif
