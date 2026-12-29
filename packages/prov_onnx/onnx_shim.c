/*
 * Hardened C11 shim bridging Blood's `prov_onnx` to a runtime-loaded ONNX
 * Runtime C API v30 library (`libonnxruntime.so`, 1.30.0).
 *
 * - Exports strictly `blood_onnx_*` symbols.
 * - Thread-safe mutex-protected `dlopen` loader; searches an explicit path when
 *   supplied, otherwise `$PROV_ONNX_LIB`, `libonnxruntime.so.1`,
 *   `libonnxruntime.so.1.30.0`, and `libonnxruntime.so`. Never uses `$ORIGIN`.
 * - Opaque `u64` session handles are stored in a mutex-protected table; sessions
 *   are created from an in-memory model byte array (`CreateSessionFromArray`)
 *   with single-threaded sequential CPU execution.
 * - Strictly rejects non-finite (NaN/Inf) input tensors and output logits.
 * - Vendored exact v1.30.0 MIT headers pin `OrtApi`/`OrtApiBase` offsets.
 */
#define _POSIX_C_SOURCE 200809L

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "third_party/onnxruntime_c_api.h"

#define BLOOD_ONNX_OK 0
#define BLOOD_ONNX_ERR_UNAVAILABLE (-1)
#define BLOOD_ONNX_ERR_INVALID_ARG (-2)
#define BLOOD_ONNX_ERR_OPERATION (-3)
#define BLOOD_ONNX_ERR_NONFINITE (-4)

#define BLOOD_ONNX_INPUT_FLOATS (1u * 3u * 384u * 384u)
#define BLOOD_ONNX_MAX_SESSIONS 32u
#define BLOOD_ONNX_MAX_NAME 256u
#define BLOOD_ONNX_MAX_DIMS 8u
#define BLOOD_ONNX_MAX_MODEL_BYTES (256u * 1024u * 1024u)
#define BLOOD_ONNX_ERROR_CAP 512u
#define BLOOD_ONNX_PATH_CAP 1024u

typedef struct {
    void *lib;
    const OrtApiBase *base;
    const OrtApi *api;
    OrtEnv *env;
    OrtMemoryInfo *cpu_mem;
    char version[64];
    int ready;
} blood_ort_state_t;

typedef struct {
    int active;
    uint64_t handle;
    OrtSession *session;
    char input_name[BLOOD_ONNX_MAX_NAME];
    char output_name[BLOOD_ONNX_MAX_NAME];
    uint32_t input_count;
    uint32_t output_count;
    uint32_t input_rank;
    int64_t input_shape[BLOOD_ONNX_MAX_DIMS];
    uint32_t output_rank;
    int64_t output_shape[BLOOD_ONNX_MAX_DIMS];
} blood_session_slot_t;

static pthread_mutex_t g_ort_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_err_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_slots_mu = PTHREAD_MUTEX_INITIALIZER;
static blood_ort_state_t g_ort;
static char g_last_error[BLOOD_ONNX_ERROR_CAP];
static blood_session_slot_t g_slots[BLOOD_ONNX_MAX_SESSIONS];
static uint64_t g_next_handle = 1u;

static void set_error_text(const char *msg) {
    if (msg == NULL) {
        msg = "";
    }
    pthread_mutex_lock(&g_err_mu);
    size_t n = strlen(msg);
    if (n >= BLOOD_ONNX_ERROR_CAP) {
        n = BLOOD_ONNX_ERROR_CAP - 1u;
    }
    memcpy(g_last_error, msg, n);
    g_last_error[n] = '\0';
    pthread_mutex_unlock(&g_err_mu);
}

static void clear_error_text(void) {
    set_error_text("");
}

static int check_status(const OrtApi *api, OrtStatus *status, const char *prefix) {
    if (status == NULL) {
        return 1;
    }
    const char *detail = NULL;
    if (api != NULL && api->GetErrorMessage != NULL) {
        detail = api->GetErrorMessage(status);
    }
    char buf[BLOOD_ONNX_ERROR_CAP];
    if (detail != NULL && detail[0] != '\0') {
        snprintf(buf, sizeof(buf), "%s: %s", prefix, detail);
    } else {
        snprintf(buf, sizeof(buf), "%s", prefix);
    }
    set_error_text(buf);
    if (api != NULL && api->ReleaseStatus != NULL) {
        api->ReleaseStatus(status);
    }
    return 0;
}

static int copy_slice_path(
    const uint8_t *src,
    size_t len,
    char *dst,
    size_t cap
) {
    if (dst == NULL || cap == 0u) {
        return 0;
    }
    if (len == 0u) {
        dst[0] = '\0';
        return 1;
    }
    if (src == NULL || len >= cap) {
        return 0;
    }
    if (memchr(src, '\0', len) != NULL) {
        return 0;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
    return 1;
}

static int load_candidate_locked(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return 0;
    }
    dlerror();
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (lib == NULL) {
        const char *dlerr = dlerror();
        char buf[BLOOD_ONNX_ERROR_CAP];
        snprintf(
            buf,
            sizeof(buf),
            "Unable to load ONNX Runtime library '%s': %s",
            path,
            dlerr != NULL ? dlerr : "unknown dlopen error"
        );
        set_error_text(buf);
        return 0;
    }

    typedef const OrtApiBase *(ORT_API_CALL *ort_get_api_base_fn)(void);
    ort_get_api_base_fn get_base = NULL;
    void *sym = dlsym(lib, "OrtGetApiBase");
    if (sym == NULL) {
        set_error_text("Loaded ONNX Runtime library does not export OrtGetApiBase.");
        dlclose(lib);
        return 0;
    }
    memcpy(&get_base, &sym, sizeof(get_base));
    const OrtApiBase *base = get_base();
    if (base == NULL || base->GetApi == NULL) {
        set_error_text("OrtGetApiBase returned an invalid OrtApiBase.");
        dlclose(lib);
        return 0;
    }
    const OrtApi *api = base->GetApi(ORT_API_VERSION);
    if (api == NULL) {
        char buf[BLOOD_ONNX_ERROR_CAP];
        snprintf(
            buf,
            sizeof(buf),
            "Loaded ONNX Runtime library does not support C API v%u (expected ONNX Runtime 1.30.0).",
            (unsigned)ORT_API_VERSION
        );
        set_error_text(buf);
        dlclose(lib);
        return 0;
    }

    const char *ver = base->GetVersionString != NULL ? base->GetVersionString() : "";
    if (ver == NULL) {
        ver = "";
    }

    OrtEnv *env = NULL;
    if (!check_status(
            api,
            api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "prov_onnx", &env),
            "CreateEnv failed"
        ) ||
        env == NULL) {
        if (env != NULL && api->ReleaseEnv != NULL) {
            api->ReleaseEnv(env);
        }
        dlclose(lib);
        return 0;
    }

    OrtMemoryInfo *cpu_mem = NULL;
    if (!check_status(
            api,
            api->CreateCpuMemoryInfo(
                OrtArenaAllocator,
                OrtMemTypeDefault,
                &cpu_mem
            ),
            "CreateCpuMemoryInfo failed"
        ) ||
        cpu_mem == NULL) {
        if (cpu_mem != NULL && api->ReleaseMemoryInfo != NULL) {
            api->ReleaseMemoryInfo(cpu_mem);
        }
        if (api->ReleaseEnv != NULL) {
            api->ReleaseEnv(env);
        }
        dlclose(lib);
        return 0;
    }

    g_ort.lib = lib;
    g_ort.base = base;
    g_ort.api = api;
    g_ort.env = env;
    g_ort.cpu_mem = cpu_mem;
    memset(g_ort.version, 0, sizeof(g_ort.version));
    snprintf(g_ort.version, sizeof(g_ort.version), "%s", ver);
    g_ort.ready = 1;
    return 1;
}

int32_t blood_onnx_init(const uint8_t *explicit_path, size_t explicit_len) {
    char path_buf[BLOOD_ONNX_PATH_CAP];
    if (explicit_len > 0u && !copy_slice_path(
            explicit_path,
            explicit_len,
            path_buf,
            sizeof(path_buf)
        )) {
        set_error_text("Explicit ONNX Runtime library path is invalid or too long.");
        return 0;
    }
    if (explicit_len == 0u) {
        path_buf[0] = '\0';
    }

    pthread_mutex_lock(&g_ort_mu);
    if (g_ort.ready) {
        pthread_mutex_unlock(&g_ort_mu);
        return 1;
    }

    int ok = 0;
    if (explicit_len > 0u) {
        ok = load_candidate_locked(path_buf);
    } else {
        const char *env_path = getenv("PROV_ONNX_LIB");
        if (env_path != NULL && env_path[0] != '\0') {
            ok = load_candidate_locked(env_path);
        }
        if (!ok) {
            ok = load_candidate_locked("libonnxruntime.so.1");
        }
        if (!ok) {
            ok = load_candidate_locked("libonnxruntime.so.1.30.0");
        }
        if (!ok) {
            ok = load_candidate_locked("libonnxruntime.so");
        }
    }
    pthread_mutex_unlock(&g_ort_mu);
    return ok ? 1 : 0;
}

int32_t blood_onnx_probe_library_path(const uint8_t *path, size_t path_len) {
    char path_buf[BLOOD_ONNX_PATH_CAP];
    if (path_len == 0u || !copy_slice_path(path, path_len, path_buf, sizeof(path_buf))) {
        set_error_text("ONNX Runtime library path is invalid or too long.");
        return 0;
    }
    dlerror();
    void *lib = dlopen(path_buf, RTLD_NOW | RTLD_LOCAL);
    if (lib == NULL) {
        const char *dlerr = dlerror();
        char buf[BLOOD_ONNX_ERROR_CAP];
        snprintf(
            buf,
            sizeof(buf),
            "Unable to load ONNX Runtime library '%s': %s",
            path_buf,
            dlerr != NULL ? dlerr : "unknown dlopen error"
        );
        set_error_text(buf);
        return 0;
    }
    typedef const OrtApiBase *(ORT_API_CALL *ort_get_api_base_fn)(void);
    ort_get_api_base_fn get_base = NULL;
    void *sym = dlsym(lib, "OrtGetApiBase");
    int ok = 0;
    if (sym != NULL) {
        memcpy(&get_base, &sym, sizeof(get_base));
        const OrtApiBase *base = get_base();
        if (base != NULL && base->GetApi != NULL &&
            base->GetApi(ORT_API_VERSION) != NULL) {
            ok = 1;
        }
    }
    dlclose(lib);
    if (!ok) {
        set_error_text("ONNX Runtime library is missing OrtGetApiBase or C API v30 support.");
    }
    return ok ? 1 : 0;
}

int32_t blood_onnx_is_available(void) {
    return blood_onnx_init(NULL, 0u);
}

int32_t blood_onnx_version_string(
    uint8_t *out,
    size_t out_cap,
    uint32_t *out_len
) {
    if (out == NULL || out_len == NULL || out_cap == 0u) {
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    *out_len = 0u;
    if (!blood_onnx_init(NULL, 0u)) {
        return BLOOD_ONNX_ERR_UNAVAILABLE;
    }
    char buf[64];
    pthread_mutex_lock(&g_ort_mu);
    memcpy(buf, g_ort.version, sizeof(buf));
    pthread_mutex_unlock(&g_ort_mu);
    buf[sizeof(buf) - 1u] = '\0';
    size_t n = strlen(buf);
    if (n > out_cap || n > (size_t)UINT32_MAX) {
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    memcpy(out, buf, n);
    *out_len = (uint32_t)n;
    return BLOOD_ONNX_OK;
}

int32_t blood_onnx_last_error(
    uint8_t *out,
    size_t out_cap,
    uint32_t *out_len
) {
    if (out == NULL || out_len == NULL || out_cap == 0u) {
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    pthread_mutex_lock(&g_err_mu);
    size_t n = strlen(g_last_error);
    if (n > out_cap) {
        n = out_cap;
    }
    if (n > 0u) {
        memcpy(out, g_last_error, n);
    }
    *out_len = (uint32_t)n;
    pthread_mutex_unlock(&g_err_mu);
    return BLOOD_ONNX_OK;
}

static int inspect_tensor_type_info(
    const OrtApi *api,
    const OrtTypeInfo *type_info,
    int64_t *dims_out,
    uint32_t *rank_out
) {
    if (type_info == NULL || dims_out == NULL || rank_out == NULL) {
        return 0;
    }
    const OrtTensorTypeAndShapeInfo *tinfo = NULL;
    if (!check_status(
            api,
            api->CastTypeInfoToTensorInfo(type_info, &tinfo),
            "CastTypeInfoToTensorInfo failed"
        )) {
        return 0;
    }
    if (tinfo == NULL) {
        set_error_text("Model type info is not a tensor.");
        return 0;
    }
    ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if (!check_status(
            api,
            api->GetTensorElementType(tinfo, &dtype),
            "GetTensorElementType failed"
        )) {
        return 0;
    }
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        set_error_text("Model tensor element type must be float32.");
        return 0;
    }
    size_t rank = 0u;
    if (!check_status(
            api,
            api->GetDimensionsCount(tinfo, &rank),
            "GetDimensionsCount failed"
        )) {
        return 0;
    }
    if (rank == 0u || rank > BLOOD_ONNX_MAX_DIMS) {
        set_error_text("Model tensor rank is unsupported.");
        return 0;
    }
    int64_t tmp[BLOOD_ONNX_MAX_DIMS];
    memset(tmp, 0, sizeof(tmp));
    if (!check_status(
            api,
            api->GetDimensions(tinfo, tmp, rank),
            "GetDimensions failed"
        )) {
        return 0;
    }
    for (size_t i = 0u; i < rank; i++) {
        dims_out[i] = tmp[i];
    }
    *rank_out = (uint32_t)rank;
    return 1;
}

static blood_session_slot_t *find_slot_locked(uint64_t handle) {
    if (handle == 0u) {
        return NULL;
    }
    for (size_t i = 0u; i < BLOOD_ONNX_MAX_SESSIONS; i++) {
        if (g_slots[i].active && g_slots[i].handle == handle) {
            return &g_slots[i];
        }
    }
    return NULL;
}

int32_t blood_onnx_create_session(
    const uint8_t *model_data,
    size_t model_len,
    uint64_t *out_handle
) {
    if (out_handle != NULL) {
        *out_handle = 0u;
    }
    if (out_handle == NULL || model_data == NULL || model_len == 0u ||
        model_len > BLOOD_ONNX_MAX_MODEL_BYTES) {
        set_error_text("Invalid or empty ONNX model byte buffer.");
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    if (!blood_onnx_init(NULL, 0u)) {
        return BLOOD_ONNX_ERR_UNAVAILABLE;
    }

    const OrtApi *api = NULL;
    const OrtEnv *env = NULL;
    const OrtMemoryInfo *cpu_mem = NULL;
    pthread_mutex_lock(&g_ort_mu);
    if (g_ort.ready) {
        api = g_ort.api;
        env = g_ort.env;
        cpu_mem = g_ort.cpu_mem;
    }
    pthread_mutex_unlock(&g_ort_mu);
    if (api == NULL || env == NULL || cpu_mem == NULL) {
        set_error_text("ONNX Runtime is unavailable.");
        return BLOOD_ONNX_ERR_UNAVAILABLE;
    }

    OrtSessionOptions *options = NULL;
    OrtSession *session = NULL;
    OrtTypeInfo *input_type = NULL;
    OrtTypeInfo *output_type = NULL;
    OrtAllocator *allocator = NULL;
    char *in_name_alloc = NULL;
    char *out_name_alloc = NULL;
    int32_t rc = BLOOD_ONNX_ERR_OPERATION;

    if (!check_status(
            api,
            api->CreateSessionOptions(&options),
            "CreateSessionOptions failed"
        )) {
        goto cleanup;
    }
    if (options == NULL) {
        set_error_text("CreateSessionOptions returned null options.");
        goto cleanup;
    }
    if (!check_status(
            api,
            api->SetIntraOpNumThreads(options, 1),
            "SetIntraOpNumThreads failed"
        )) {
        goto cleanup;
    }
    if (!check_status(
            api,
            api->SetInterOpNumThreads(options, 1),
            "SetInterOpNumThreads failed"
        )) {
        goto cleanup;
    }
    if (!check_status(
            api,
            api->SetSessionExecutionMode(options, ORT_SEQUENTIAL),
            "SetSessionExecutionMode failed"
        )) {
        goto cleanup;
    }
    if (!check_status(
            api,
            api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL),
            "SetSessionGraphOptimizationLevel failed"
        )) {
        goto cleanup;
    }
    if (!check_status(
            api,
            api->CreateSessionFromArray(env, model_data, model_len, options, &session),
            "CreateSessionFromArray failed"
        )) {
        goto cleanup;
    }
    if (session == NULL) {
        set_error_text("CreateSessionFromArray returned no session.");
        goto cleanup;
    }

    size_t input_count = 0u;
    size_t output_count = 0u;
    if (!check_status(
            api,
            api->SessionGetInputCount(session, &input_count),
            "SessionGetInputCount failed"
        )) {
        goto cleanup;
    }
    if (!check_status(
            api,
            api->SessionGetOutputCount(session, &output_count),
            "SessionGetOutputCount failed"
        )) {
        goto cleanup;
    }
    if (input_count != 1u || output_count != 1u) {
        set_error_text("Visual ONNX models must have exactly one input and one output.");
        goto cleanup;
    }

    uint32_t input_rank = 0u;
    int64_t input_dims[BLOOD_ONNX_MAX_DIMS];
    memset(input_dims, 0, sizeof(input_dims));
    if (!check_status(
            api,
            api->SessionGetInputTypeInfo(session, 0u, &input_type),
            "SessionGetInputTypeInfo failed"
        ) ||
        !inspect_tensor_type_info(api, input_type, input_dims, &input_rank)) {
        goto cleanup;
    }
    if (input_rank != 4u ||
        (input_dims[0] != 1 && input_dims[0] != -1) ||
        input_dims[1] != 3 ||
        input_dims[2] != 384 ||
        input_dims[3] != 384) {
        set_error_text("Unsupported visual model input shape; expected [1,3,384,384].");
        goto cleanup;
    }

    uint32_t output_rank = 0u;
    int64_t output_dims[BLOOD_ONNX_MAX_DIMS];
    memset(output_dims, 0, sizeof(output_dims));
    if (!check_status(
            api,
            api->SessionGetOutputTypeInfo(session, 0u, &output_type),
            "SessionGetOutputTypeInfo failed"
        ) ||
        !inspect_tensor_type_info(api, output_type, output_dims, &output_rank)) {
        goto cleanup;
    }
    if (output_rank < 1u || output_rank > 2u) {
        set_error_text("Unsupported visual model output rank; expected a single logit.");
        goto cleanup;
    }
    for (uint32_t i = 0u; i < output_rank; i++) {
        if (output_dims[i] > 1) {
            set_error_text("Visual model output must contain exactly one logit.");
            goto cleanup;
        }
    }

    if (!check_status(
            api,
            api->GetAllocatorWithDefaultOptions(&allocator),
            "GetAllocatorWithDefaultOptions failed"
        )) {
        goto cleanup;
    }
    if (allocator == NULL || allocator->Free == NULL) {
        set_error_text("ONNX Runtime default allocator is unavailable.");
        goto cleanup;
    }
    if (!check_status(
            api,
            api->SessionGetInputName(session, 0u, allocator, &in_name_alloc),
            "SessionGetInputName failed"
        )) {
        goto cleanup;
    }
    if (!check_status(
            api,
            api->SessionGetOutputName(session, 0u, allocator, &out_name_alloc),
            "SessionGetOutputName failed"
        )) {
        goto cleanup;
    }
    if (in_name_alloc == NULL || out_name_alloc == NULL ||
        strlen(in_name_alloc) == 0u || strlen(out_name_alloc) == 0u ||
        strlen(in_name_alloc) >= BLOOD_ONNX_MAX_NAME ||
        strlen(out_name_alloc) >= BLOOD_ONNX_MAX_NAME) {
        set_error_text("Model input/output names are missing or too long.");
        goto cleanup;
    }

    char in_name[BLOOD_ONNX_MAX_NAME];
    char out_name[BLOOD_ONNX_MAX_NAME];
    memcpy(in_name, in_name_alloc, strlen(in_name_alloc) + 1u);
    memcpy(out_name, out_name_alloc, strlen(out_name_alloc) + 1u);
    allocator->Free(allocator, in_name_alloc);
    in_name_alloc = NULL;
    allocator->Free(allocator, out_name_alloc);
    out_name_alloc = NULL;

    pthread_mutex_lock(&g_slots_mu);
    blood_session_slot_t *slot = NULL;
    for (size_t i = 0u; i < BLOOD_ONNX_MAX_SESSIONS; i++) {
        if (!g_slots[i].active) {
            slot = &g_slots[i];
            break;
        }
    }
    if (slot == NULL) {
        pthread_mutex_unlock(&g_slots_mu);
        set_error_text("Too many active ONNX Runtime sessions (maximum 32).");
        goto cleanup;
    }
    uint64_t handle = g_next_handle++;
    if (handle == 0u) {
        handle = g_next_handle++;
    }
    memset(slot, 0, sizeof(*slot));
    slot->active = 1;
    slot->handle = handle;
    slot->session = session;
    memcpy(slot->input_name, in_name, sizeof(in_name));
    memcpy(slot->output_name, out_name, sizeof(out_name));
    slot->input_count = (uint32_t)input_count;
    slot->output_count = (uint32_t)output_count;
    slot->input_rank = input_rank;
    for (uint32_t i = 0u; i < input_rank; i++) {
        slot->input_shape[i] = input_dims[i];
    }
    slot->output_rank = output_rank;
    for (uint32_t i = 0u; i < output_rank; i++) {
        slot->output_shape[i] = output_dims[i];
    }
    pthread_mutex_unlock(&g_slots_mu);

    *out_handle = handle;
    session = NULL;
    rc = BLOOD_ONNX_OK;
    clear_error_text();

cleanup:
    if (in_name_alloc != NULL && allocator != NULL && allocator->Free != NULL) {
        allocator->Free(allocator, in_name_alloc);
    }
    if (out_name_alloc != NULL && allocator != NULL && allocator->Free != NULL) {
        allocator->Free(allocator, out_name_alloc);
    }
    if (input_type != NULL && api->ReleaseTypeInfo != NULL) {
        api->ReleaseTypeInfo(input_type);
    }
    if (output_type != NULL && api->ReleaseTypeInfo != NULL) {
        api->ReleaseTypeInfo(output_type);
    }
    if (session != NULL && api->ReleaseSession != NULL) {
        api->ReleaseSession(session);
    }
    if (options != NULL && api->ReleaseSessionOptions != NULL) {
        api->ReleaseSessionOptions(options);
    }
    return rc;
}

int32_t blood_onnx_session_counts(
    uint64_t handle,
    uint32_t *out_input_count,
    uint32_t *out_output_count
) {
    if (out_input_count == NULL || out_output_count == NULL) {
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    *out_input_count = 0u;
    *out_output_count = 0u;
    pthread_mutex_lock(&g_slots_mu);
    blood_session_slot_t *slot = find_slot_locked(handle);
    if (slot == NULL) {
        pthread_mutex_unlock(&g_slots_mu);
        set_error_text("Invalid or released ONNX session handle.");
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    *out_input_count = slot->input_count;
    *out_output_count = slot->output_count;
    pthread_mutex_unlock(&g_slots_mu);
    return BLOOD_ONNX_OK;
}

static int32_t copy_named_string(
    uint64_t handle,
    int input_side,
    uint8_t *out,
    size_t out_cap,
    uint32_t *out_len
) {
    if (out == NULL || out_len == NULL || out_cap == 0u) {
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    *out_len = 0u;
    pthread_mutex_lock(&g_slots_mu);
    blood_session_slot_t *slot = find_slot_locked(handle);
    if (slot == NULL) {
        pthread_mutex_unlock(&g_slots_mu);
        set_error_text("Invalid or released ONNX session handle.");
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    const char *name = input_side ? slot->input_name : slot->output_name;
    size_t n = strlen(name);
    if (n > out_cap || n > (size_t)UINT32_MAX) {
        pthread_mutex_unlock(&g_slots_mu);
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    memcpy(out, name, n);
    *out_len = (uint32_t)n;
    pthread_mutex_unlock(&g_slots_mu);
    return BLOOD_ONNX_OK;
}

int32_t blood_onnx_session_input_name(
    uint64_t handle,
    uint8_t *out,
    size_t out_cap,
    uint32_t *out_len
) {
    return copy_named_string(handle, 1, out, out_cap, out_len);
}

int32_t blood_onnx_session_output_name(
    uint64_t handle,
    uint8_t *out,
    size_t out_cap,
    uint32_t *out_len
) {
    return copy_named_string(handle, 0, out, out_cap, out_len);
}

static int32_t copy_shape(
    uint64_t handle,
    int input_side,
    int64_t *out_dims,
    size_t out_cap,
    uint32_t *out_rank
) {
    if (out_dims == NULL || out_rank == NULL) {
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    *out_rank = 0u;
    pthread_mutex_lock(&g_slots_mu);
    blood_session_slot_t *slot = find_slot_locked(handle);
    if (slot == NULL) {
        pthread_mutex_unlock(&g_slots_mu);
        set_error_text("Invalid or released ONNX session handle.");
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    uint32_t rank = input_side ? slot->input_rank : slot->output_rank;
    if ((size_t)rank > out_cap) {
        pthread_mutex_unlock(&g_slots_mu);
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < rank; i++) {
        out_dims[i] = input_side ? slot->input_shape[i] : slot->output_shape[i];
    }
    *out_rank = rank;
    pthread_mutex_unlock(&g_slots_mu);
    return BLOOD_ONNX_OK;
}

int32_t blood_onnx_session_input_shape(
    uint64_t handle,
    int64_t *out_dims,
    size_t out_cap,
    uint32_t *out_rank
) {
    return copy_shape(handle, 1, out_dims, out_cap, out_rank);
}

int32_t blood_onnx_session_output_shape(
    uint64_t handle,
    int64_t *out_dims,
    size_t out_cap,
    uint32_t *out_rank
) {
    return copy_shape(handle, 0, out_dims, out_cap, out_rank);
}

int32_t blood_onnx_run_logit(
    uint64_t handle,
    const float *input_data,
    size_t input_len,
    float *out_logit
) {
    if (out_logit != NULL) {
        *out_logit = 0.0f;
    }
    if (out_logit == NULL || input_data == NULL ||
        input_len != (size_t)BLOOD_ONNX_INPUT_FLOATS) {
        set_error_text("Expected exactly 3 * 384 * 384 float32 input values.");
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    for (size_t i = 0u; i < input_len; i++) {
        if (!isfinite((double)input_data[i])) {
            set_error_text("Refusing non-finite model input tensor.");
            return BLOOD_ONNX_ERR_NONFINITE;
        }
    }

    const OrtApi *api = NULL;
    const OrtMemoryInfo *cpu_mem = NULL;
    pthread_mutex_lock(&g_ort_mu);
    if (g_ort.ready) {
        api = g_ort.api;
        cpu_mem = g_ort.cpu_mem;
    }
    pthread_mutex_unlock(&g_ort_mu);
    if (api == NULL || cpu_mem == NULL) {
        set_error_text("ONNX Runtime is unavailable.");
        return BLOOD_ONNX_ERR_UNAVAILABLE;
    }

    pthread_mutex_lock(&g_slots_mu);
    blood_session_slot_t *slot = find_slot_locked(handle);
    if (slot == NULL) {
        pthread_mutex_unlock(&g_slots_mu);
        set_error_text("Invalid or released ONNX session handle.");
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }

    int32_t rc = BLOOD_ONNX_ERR_OPERATION;
    OrtValue *input_tensor = NULL;
    OrtValue *output_tensor = NULL;
    OrtTensorTypeAndShapeInfo *shape_info = NULL;
    const int64_t input_dims[4] = {1, 3, 384, 384};

    if (!check_status(
            api,
            api->CreateTensorWithDataAsOrtValue(
                cpu_mem,
                (void *)input_data,
                input_len * sizeof(float),
                input_dims,
                4u,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &input_tensor
            ),
            "CreateTensorWithDataAsOrtValue failed"
        )) {
        goto run_cleanup;
    }
    if (input_tensor == NULL) {
        set_error_text("CreateTensorWithDataAsOrtValue returned no tensor.");
        goto run_cleanup;
    }

    const OrtValue *inputs[1] = {input_tensor};
    const char *input_names[1] = {slot->input_name};
    const char *output_names[1] = {slot->output_name};
    OrtValue *outputs[1] = {NULL};
    if (!check_status(
            api,
            api->Run(
                slot->session,
                NULL,
                input_names,
                inputs,
                1u,
                output_names,
                1u,
                outputs
            ),
            "ONNX Runtime Run failed"
        )) {
        goto run_cleanup;
    }
    output_tensor = outputs[0];
    if (output_tensor == NULL) {
        set_error_text("ONNX Runtime Run returned no output tensor.");
        goto run_cleanup;
    }
    if (!check_status(
            api,
            api->GetTensorTypeAndShape(output_tensor, &shape_info),
            "GetTensorTypeAndShape failed"
        )) {
        goto run_cleanup;
    }
    ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if (!check_status(
            api,
            api->GetTensorElementType(shape_info, &dtype),
            "GetTensorElementType failed"
        )) {
        goto run_cleanup;
    }
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        set_error_text("Model output tensor is not float32.");
        goto run_cleanup;
    }
    size_t output_elems = 0u;
    if (!check_status(
            api,
            api->GetTensorShapeElementCount(shape_info, &output_elems),
            "GetTensorShapeElementCount failed"
        )) {
        goto run_cleanup;
    }
    if (output_elems < 1u) {
        set_error_text("Model output tensor is empty.");
        goto run_cleanup;
    }
    const void *raw_data = NULL;
    if (!check_status(
            api,
            api->GetTensorData(output_tensor, &raw_data),
            "GetTensorData failed"
        )) {
        goto run_cleanup;
    }
    if (raw_data == NULL) {
        set_error_text("Model output tensor data pointer is null.");
        goto run_cleanup;
    }
    float logit = ((const float *)raw_data)[0];
    if (!isfinite((double)logit)) {
        set_error_text("Model produced a non-finite logit.");
        rc = BLOOD_ONNX_ERR_NONFINITE;
        goto run_cleanup;
    }
    *out_logit = logit;
    rc = BLOOD_ONNX_OK;

run_cleanup:
    if (shape_info != NULL && api->ReleaseTensorTypeAndShapeInfo != NULL) {
        api->ReleaseTensorTypeAndShapeInfo(shape_info);
    }
    if (output_tensor != NULL && api->ReleaseValue != NULL) {
        api->ReleaseValue(output_tensor);
    }
    if (input_tensor != NULL && api->ReleaseValue != NULL) {
        api->ReleaseValue(input_tensor);
    }
    pthread_mutex_unlock(&g_slots_mu);
    return rc;
}

int32_t blood_onnx_release_session(uint64_t handle) {
    if (handle == 0u) {
        set_error_text("Invalid ONNX session handle.");
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    const OrtApi *api = NULL;
    pthread_mutex_lock(&g_ort_mu);
    if (g_ort.ready) {
        api = g_ort.api;
    }
    pthread_mutex_unlock(&g_ort_mu);
    if (api == NULL) {
        return BLOOD_ONNX_ERR_UNAVAILABLE;
    }

    pthread_mutex_lock(&g_slots_mu);
    blood_session_slot_t *slot = find_slot_locked(handle);
    if (slot == NULL) {
        pthread_mutex_unlock(&g_slots_mu);
        set_error_text("Invalid or already released ONNX session handle.");
        return BLOOD_ONNX_ERR_INVALID_ARG;
    }
    OrtSession *session = slot->session;
    slot->session = NULL;
    slot->active = 0;
    slot->handle = 0u;
    pthread_mutex_unlock(&g_slots_mu);

    if (session != NULL && api->ReleaseSession != NULL) {
        api->ReleaseSession(session);
    }
    return BLOOD_ONNX_OK;
}
