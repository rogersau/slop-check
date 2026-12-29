/*
 * Audited C11 shim bridging Blood's `prov_openssl` to system OpenSSL 3.0+ (`libcrypto`).
 *
 * Security & isolation invariants:
 * - Initializes one isolated `OSSL_LIB_CTX` (with only the `default` provider loaded and
 *   `OPENSSL_INIT_NO_LOAD_CONFIG`) thread-safely via `pthread_once`; never pollutes the
 *   process-global OpenSSL default library context.
 * - Verifies all C2PA COSE_Sign1 & X.509 signature algorithms via `EVP_DigestVerify`:
 *     * ECDSA P-256 (ES256), P-384 (ES384), P-521 (ES512):
 *       - Enforces exact SPKI named-curve NID match (`NID_X9_62_prime256v1`,
 *         `NID_secp384r1`, `NID_secp521r1`) and public key point validity.
 *       - COSE mode accepts IEEE P1363 fixed-width `(r || s)` (64 / 96 / 132 bytes),
 *         converting cleanly via `BN_bin2bn` + `ECDSA_SIG_set0` + `i2d_ECDSA_SIG`,
 *         as well as strict canonical ASN.1 DER `ECDSA_SIG`.
 *       - X.509 mode strictly requires canonical ASN.1 DER `ECDSA_SIG` (rejecting raw
 *         P1363 and trailing garbage).
 *     * RSA-PSS (PS256, PS384, PS512):
 *       - Enforces `EVP_PKEY_RSA` or `EVP_PKEY_RSA_PSS`, key size >= 2048 bits,
 *         `RSA_PKCS1_PSS_PADDING`, exact hash + MGF1 hash match, and exact
 *         `RSA_PSS_SALTLEN_DIGEST` (32 / 48 / 64 bytes).
 *     * RSA PKCS#1 v1.5 (RS256, RS384, RS512):
 *       - Enforces `EVP_PKEY_RSA` (never `EVP_PKEY_RSA_PSS`), key size >= 2048 bits,
 *         and `RSA_PKCS1_PADDING`.
 *     * Ed25519:
 *       - Enforces `EVP_PKEY_ED25519`, 64-byte signature, one-shot `EVP_DigestVerify`
 *         with `md = NULL`.
 * - Drains the calling thread's OpenSSL error queue before every return.
 */
#define _POSIX_C_SOURCE 200809L

#include <limits.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <openssl/bn.h>
#include <openssl/core_names.h>
#include <openssl/crypto.h>
#include <openssl/ec.h>
#include <openssl/ecdsa.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/obj_mac.h>
#include <openssl/objects.h>
#include <openssl/opensslv.h>
#include <openssl/provider.h>
#include <openssl/rsa.h>
#include <openssl/x509.h>

#if !defined(OPENSSL_VERSION_NUMBER) || OPENSSL_VERSION_NUMBER < 0x30000000L
#error "prov_openssl requires OpenSSL 3.0 or newer"
#endif

/* Public verification algorithm codes (must match `prov_openssl.alg_code`). */
#define OSSL_ALG_ES256   1u
#define OSSL_ALG_ES384   2u
#define OSSL_ALG_ES512   3u
#define OSSL_ALG_PS256   4u
#define OSSL_ALG_PS384   5u
#define OSSL_ALG_PS512   6u
#define OSSL_ALG_RS256   7u
#define OSSL_ALG_RS384   8u
#define OSSL_ALG_RS512   9u
#define OSSL_ALG_ED25519 10u

/* Test-only negative-policy vector codes (accepted ONLY by `blood_ossl_gen_test_vector`). */
#define OSSL_TEST_RSA1024_RS256    101u
#define OSSL_TEST_RSA1024_PS256    102u
#define OSSL_TEST_PS256_BAD_SALT   103u
#define OSSL_TEST_PS256_BAD_MGF1   104u
#define OSSL_TEST_RSAPSS_SPKI_256  105u
#define OSSL_TEST_SECP256K1_ES256  106u
#define OSSL_TEST_PS256_LARGE_SALT 107u

#define OSSL_MODE_COSE_RAW_OR_DER 1
#define OSSL_MODE_X509_DER_ONLY   2

#define OSSL_MAX_SPKI_BYTES (1024u * 1024u)
#define OSSL_MIN_RSA_BITS   2048

typedef enum {
    KEY_KIND_EC = 1,
    KEY_KIND_RSA_PSS = 2,
    KEY_KIND_RSA_PKCS1 = 3,
    KEY_KIND_ED25519 = 4
} ossl_key_kind_t;

typedef struct {
    ossl_key_kind_t kind;
    const char *md_name;
    int ec_curve_nid;
    size_t ec_coord_len;
} ossl_alg_spec_t;

static pthread_once_t g_ossl_once = PTHREAD_ONCE_INIT;
static OSSL_LIB_CTX *g_libctx = NULL;
static OSSL_PROVIDER *g_default_prov = NULL;
static int g_ossl_ready = 0;

static void init_ossl_once(void) {
    if (OPENSSL_init_crypto(OPENSSL_INIT_NO_LOAD_CONFIG, NULL) != 1) {
        ERR_clear_error();
        return;
    }
    g_libctx = OSSL_LIB_CTX_new();
    if (g_libctx == NULL) {
        ERR_clear_error();
        return;
    }
    g_default_prov = OSSL_PROVIDER_load(g_libctx, "default");
    if (g_default_prov == NULL) {
        OSSL_LIB_CTX_free(g_libctx);
        g_libctx = NULL;
        ERR_clear_error();
        return;
    }
    ERR_clear_error();
    g_ossl_ready = 1;
}

static int ensure_ossl_ready(void) {
    pthread_once(&g_ossl_once, init_ossl_once);
    return g_ossl_ready;
}

static int lookup_alg_spec(uint32_t alg, ossl_alg_spec_t *out) {
    switch (alg) {
        case OSSL_ALG_ES256:
            out->kind = KEY_KIND_EC;
            out->md_name = "SHA256";
            out->ec_curve_nid = NID_X9_62_prime256v1;
            out->ec_coord_len = 32u;
            return 1;
        case OSSL_ALG_ES384:
            out->kind = KEY_KIND_EC;
            out->md_name = "SHA384";
            out->ec_curve_nid = NID_secp384r1;
            out->ec_coord_len = 48u;
            return 1;
        case OSSL_ALG_ES512:
            out->kind = KEY_KIND_EC;
            out->md_name = "SHA512";
            out->ec_curve_nid = NID_secp521r1;
            out->ec_coord_len = 66u;
            return 1;
        case OSSL_ALG_PS256:
            out->kind = KEY_KIND_RSA_PSS;
            out->md_name = "SHA256";
            out->ec_curve_nid = NID_undef;
            out->ec_coord_len = 0u;
            return 1;
        case OSSL_ALG_PS384:
            out->kind = KEY_KIND_RSA_PSS;
            out->md_name = "SHA384";
            out->ec_curve_nid = NID_undef;
            out->ec_coord_len = 0u;
            return 1;
        case OSSL_ALG_PS512:
            out->kind = KEY_KIND_RSA_PSS;
            out->md_name = "SHA512";
            out->ec_curve_nid = NID_undef;
            out->ec_coord_len = 0u;
            return 1;
        case OSSL_ALG_RS256:
            out->kind = KEY_KIND_RSA_PKCS1;
            out->md_name = "SHA256";
            out->ec_curve_nid = NID_undef;
            out->ec_coord_len = 0u;
            return 1;
        case OSSL_ALG_RS384:
            out->kind = KEY_KIND_RSA_PKCS1;
            out->md_name = "SHA384";
            out->ec_curve_nid = NID_undef;
            out->ec_coord_len = 0u;
            return 1;
        case OSSL_ALG_RS512:
            out->kind = KEY_KIND_RSA_PKCS1;
            out->md_name = "SHA512";
            out->ec_curve_nid = NID_undef;
            out->ec_coord_len = 0u;
            return 1;
        case OSSL_ALG_ED25519:
            out->kind = KEY_KIND_ED25519;
            out->md_name = NULL;
            out->ec_curve_nid = NID_undef;
            out->ec_coord_len = 0u;
            return 1;
        default:
            return 0;
    }
}

/*
 * Validates that `pkey` matches the algorithm's required key family, exact EC curve NID
 * (or RSA minimum bit length >= 2048), and EC public point validity.
 * Returns 1 if policy-compliant, 0 if mismatched/rejected.
 */
static int validate_pkey_for_spec(const ossl_alg_spec_t *spec, EVP_PKEY *pkey) {
    int base_id = EVP_PKEY_get_base_id(pkey);
    switch (spec->kind) {
        case KEY_KIND_EC: {
            if (base_id != EVP_PKEY_EC) {
                return 0;
            }
            char group_name[64];
            size_t group_len = 0;
            if (EVP_PKEY_get_utf8_string_param(
                    pkey, OSSL_PKEY_PARAM_GROUP_NAME,
                    group_name, sizeof(group_name), &group_len) != 1 ||
                group_len == 0) {
                return 0;
            }
            int nid = OBJ_txt2nid(group_name);
            if (nid == NID_undef) {
                nid = EC_curve_nist2nid(group_name);
            }
            if (nid != spec->ec_curve_nid) {
                return 0;
            }
            EVP_PKEY_CTX *chk = EVP_PKEY_CTX_new_from_pkey(g_libctx, pkey, NULL);
            if (chk == NULL) {
                return 0;
            }
            int pt_ok = (EVP_PKEY_public_check(chk) == 1);
            EVP_PKEY_CTX_free(chk);
            return pt_ok ? 1 : 0;
        }
        case KEY_KIND_RSA_PSS: {
            if (base_id != EVP_PKEY_RSA && base_id != EVP_PKEY_RSA_PSS) {
                return 0;
            }
            if (EVP_PKEY_get_bits(pkey) < OSSL_MIN_RSA_BITS) {
                return 0;
            }
            return 1;
        }
        case KEY_KIND_RSA_PKCS1: {
            if (base_id != EVP_PKEY_RSA) {
                return 0;
            }
            if (EVP_PKEY_get_bits(pkey) < OSSL_MIN_RSA_BITS) {
                return 0;
            }
            return 1;
        }
        case KEY_KIND_ED25519:
            return (base_id == EVP_PKEY_ED25519) ? 1 : 0;
        default:
            return 0;
    }
}

/*
 * Converts fixed-width IEEE P1363 ECDSA `(r || s)` (`coord_len * 2` bytes) into
 * canonical ASN.1 DER `ECDSA_SIG` via `BN_bin2bn` + `ECDSA_SIG_set0` + `i2d_ECDSA_SIG`.
 * Returns: 1 on success (`*der_out` allocated with `OPENSSL_malloc`),
 *          0 if `r` or `s` is zero (invalid signature),
 *         -1 on internal allocation/encoding error.
 */
static int p1363_to_der(
    const uint8_t *raw_sig,
    size_t coord_len,
    unsigned char **der_out,
    size_t *der_len_out
) {
    *der_out = NULL;
    *der_len_out = 0;

    BIGNUM *r = BN_bin2bn(raw_sig, (int)coord_len, NULL);
    BIGNUM *s = BN_bin2bn(raw_sig + coord_len, (int)coord_len, NULL);
    if (r == NULL || s == NULL) {
        BN_free(r);
        BN_free(s);
        return -1;
    }
    if (BN_is_zero(r) || BN_is_zero(s)) {
        BN_free(r);
        BN_free(s);
        return 0;
    }

    ECDSA_SIG *esig = ECDSA_SIG_new();
    if (esig == NULL) {
        BN_free(r);
        BN_free(s);
        return -1;
    }
    if (ECDSA_SIG_set0(esig, r, s) != 1) {
        BN_free(r);
        BN_free(s);
        ECDSA_SIG_free(esig);
        return -1;
    }

    int der_len = i2d_ECDSA_SIG(esig, NULL);
    if (der_len <= 0) {
        ECDSA_SIG_free(esig);
        return -1;
    }
    unsigned char *buf = (unsigned char *)OPENSSL_malloc((size_t)der_len);
    if (buf == NULL) {
        ECDSA_SIG_free(esig);
        return -1;
    }
    unsigned char *p = buf;
    int written = i2d_ECDSA_SIG(esig, &p);
    ECDSA_SIG_free(esig);
    if (written != der_len) {
        OPENSSL_free(buf);
        return -1;
    }

    *der_out = buf;
    *der_len_out = (size_t)der_len;
    return 1;
}

/*
 * Checks that `sig_ptr[0..sig_len]` is a strictly canonical ASN.1 DER `ECDSA_SIG`
 * with no trailing bytes and positive `(r, s)`.
 */
static int is_strict_der_ecdsa_sig(const uint8_t *sig_ptr, size_t sig_len) {
    if (sig_ptr == NULL || sig_len < 8u || sig_len > 256u || sig_ptr[0] != 0x30u) {
        return 0;
    }
    const unsigned char *p = (const unsigned char *)sig_ptr;
    ECDSA_SIG *esig = d2i_ECDSA_SIG(NULL, &p, (long)sig_len);
    if (esig == NULL) {
        ERR_clear_error();
        return 0;
    }
    if ((size_t)(p - (const unsigned char *)sig_ptr) != sig_len) {
        ECDSA_SIG_free(esig);
        return 0;
    }
    const BIGNUM *r = NULL;
    const BIGNUM *s = NULL;
    ECDSA_SIG_get0(esig, &r, &s);
    if (r == NULL || s == NULL || BN_is_negative(r) || BN_is_negative(s) ||
        BN_is_zero(r) || BN_is_zero(s)) {
        ECDSA_SIG_free(esig);
        return 0;
    }
    int canon_len = i2d_ECDSA_SIG(esig, NULL);
    unsigned char canon_buf[256];
    if (canon_len <= 0 || (size_t)canon_len != sig_len ||
        (size_t)canon_len > sizeof(canon_buf)) {
        ECDSA_SIG_free(esig);
        return 0;
    }
    unsigned char *q = canon_buf;
    int written = i2d_ECDSA_SIG(esig, &q);
    ECDSA_SIG_free(esig);
    if (written != canon_len || memcmp(canon_buf, sig_ptr, sig_len) != 0) {
        return 0;
    }
    return 1;
}

/* Converts ASN.1 DER `ECDSA_SIG` into fixed-width IEEE P1363 `(r || s)`. */
static int der_to_p1363(
    const uint8_t *der_sig,
    size_t der_len,
    size_t coord_len,
    uint8_t *raw_out,
    size_t raw_cap
) {
    if (raw_cap < coord_len * 2u) {
        return -1;
    }
    const unsigned char *p = (const unsigned char *)der_sig;
    ECDSA_SIG *esig = d2i_ECDSA_SIG(NULL, &p, (long)der_len);
    if (esig == NULL || (size_t)(p - (const unsigned char *)der_sig) != der_len) {
        ECDSA_SIG_free(esig);
        return -1;
    }
    const BIGNUM *r = NULL;
    const BIGNUM *s = NULL;
    ECDSA_SIG_get0(esig, &r, &s);
    int ok = (r != NULL && s != NULL &&
              BN_bn2binpad(r, raw_out, (int)coord_len) == (int)coord_len &&
              BN_bn2binpad(s, raw_out + coord_len, (int)coord_len) == (int)coord_len);
    ECDSA_SIG_free(esig);
    return ok ? 0 : -1;
}

/* Executes one OpenSSL 3 `EVP_DigestVerify` against an already policy-validated `pkey`. */
static int32_t verify_evp_once(
    const ossl_alg_spec_t *spec,
    EVP_PKEY *pkey,
    const uint8_t *msg_ptr,
    size_t msg_len,
    const uint8_t *sig_ptr,
    size_t sig_len
) {
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    if (mctx == NULL) {
        return -1;
    }

    int32_t result = -1;
    EVP_PKEY_CTX *pctx = NULL;
    int init_ok = EVP_DigestVerifyInit_ex(
        mctx, &pctx, spec->md_name, g_libctx, NULL, pkey, NULL
    );
    if (init_ok != 1) {
        /* A restricted `EVP_PKEY_RSA_PSS` SPKI rejects incompatible hash algorithms here. */
        if (spec->kind == KEY_KIND_RSA_PSS &&
            EVP_PKEY_get_base_id(pkey) == EVP_PKEY_RSA_PSS) {
            result = 0;
        }
        EVP_MD_CTX_free(mctx);
        ERR_clear_error();
        return result;
    }

    if (spec->kind == KEY_KIND_RSA_PSS) {
        if (pctx == NULL ||
            EVP_PKEY_CTX_set_rsa_padding(pctx, RSA_PKCS1_PSS_PADDING) <= 0 ||
            EVP_PKEY_CTX_set_rsa_mgf1_md_name(pctx, spec->md_name, NULL) <= 0 ||
            EVP_PKEY_CTX_set_rsa_pss_saltlen(pctx, RSA_PSS_SALTLEN_DIGEST) <= 0) {
            result = (EVP_PKEY_get_base_id(pkey) == EVP_PKEY_RSA_PSS) ? 0 : -1;
            EVP_MD_CTX_free(mctx);
            ERR_clear_error();
            return result;
        }
    } else if (spec->kind == KEY_KIND_RSA_PKCS1) {
        if (pctx == NULL ||
            EVP_PKEY_CTX_set_rsa_padding(pctx, RSA_PKCS1_PADDING) <= 0) {
            EVP_MD_CTX_free(mctx);
            ERR_clear_error();
            return -1;
        }
    }

    static const uint8_t empty_byte = 0;
    const uint8_t *mptr = (msg_len == 0u) ? &empty_byte : msg_ptr;
    int vrc = EVP_DigestVerify(mctx, sig_ptr, sig_len, mptr, msg_len);
    if (vrc == 1) {
        result = 1;
    } else if (vrc == 0) {
        result = 0;
    } else {
        result = -1;
    }

    EVP_MD_CTX_free(mctx);
    ERR_clear_error();
    return result;
}

static int32_t verify_sig_impl(
    uint32_t alg,
    int mode,
    const uint8_t *spki_ptr,
    size_t spki_len,
    const uint8_t *msg_ptr,
    size_t msg_len,
    const uint8_t *sig_ptr,
    size_t sig_len
) {
    if (spki_ptr == NULL || spki_len == 0u || spki_len > OSSL_MAX_SPKI_BYTES ||
        sig_ptr == NULL || sig_len == 0u) {
        return -1;
    }
    if (msg_len > 0u && msg_ptr == NULL) {
        return -1;
    }

    ossl_alg_spec_t spec;
    if (!lookup_alg_spec(alg, &spec)) {
        return -1;
    }
    if (!ensure_ossl_ready()) {
        return -1;
    }

    const unsigned char *p = (const unsigned char *)spki_ptr;
    EVP_PKEY *pkey = d2i_PUBKEY_ex(NULL, &p, (long)spki_len, g_libctx, NULL);
    if (pkey == NULL || (size_t)(p - (const unsigned char *)spki_ptr) != spki_len) {
        EVP_PKEY_free(pkey);
        ERR_clear_error();
        return -1;
    }

    if (!validate_pkey_for_spec(&spec, pkey)) {
        EVP_PKEY_free(pkey);
        ERR_clear_error();
        return 0;
    }

    int32_t result = 0;
    if (spec.kind == KEY_KIND_EC) {
        if (mode == OSSL_MODE_X509_DER_ONLY) {
            if (is_strict_der_ecdsa_sig(sig_ptr, sig_len)) {
                result = verify_evp_once(&spec, pkey, msg_ptr, msg_len, sig_ptr, sig_len);
            } else {
                result = 0;
            }
        } else {
            size_t raw_len = spec.ec_coord_len * 2u;
            if (sig_len == raw_len) {
                unsigned char *der_buf = NULL;
                size_t der_len = 0;
                int conv = p1363_to_der(sig_ptr, spec.ec_coord_len, &der_buf, &der_len);
                if (conv == 1) {
                    result = verify_evp_once(&spec, pkey, msg_ptr, msg_len, der_buf, der_len);
                    OPENSSL_free(der_buf);
                } else if (conv < 0) {
                    result = -1;
                } else {
                    result = 0;
                }
                /* Rare edge case: a canonical DER signature whose total length equals raw_len. */
                if (result == 0 && is_strict_der_ecdsa_sig(sig_ptr, sig_len)) {
                    result = verify_evp_once(&spec, pkey, msg_ptr, msg_len, sig_ptr, sig_len);
                }
            } else if (is_strict_der_ecdsa_sig(sig_ptr, sig_len)) {
                result = verify_evp_once(&spec, pkey, msg_ptr, msg_len, sig_ptr, sig_len);
            } else {
                result = 0;
            }
        }
    } else if (spec.kind == KEY_KIND_ED25519) {
        if (sig_len != 64u) {
            result = 0;
        } else {
            result = verify_evp_once(&spec, pkey, msg_ptr, msg_len, sig_ptr, sig_len);
        }
    } else {
        /* RSA-PSS or RSA PKCS#1 v1.5: signature length must equal modulus byte length. */
        int mod_bytes = EVP_PKEY_get_size(pkey);
        if (mod_bytes < (OSSL_MIN_RSA_BITS / 8) || sig_len != (size_t)mod_bytes) {
            result = 0;
        } else {
            result = verify_evp_once(&spec, pkey, msg_ptr, msg_len, sig_ptr, sig_len);
        }
    }

    EVP_PKEY_free(pkey);
    ERR_clear_error();
    return result;
}

/* --- Exported FFI entry points --- */

int32_t blood_ossl_available(void) {
    return ensure_ossl_ready() ? 1 : 0;
}

int32_t blood_ossl_version(uint8_t *out_ptr, size_t out_cap, uint32_t *out_len) {
    if (out_ptr == NULL || out_len == NULL || out_cap == 0u) {
        return -1;
    }
    (void)ensure_ossl_ready();
    const char *ver = OpenSSL_version(OPENSSL_VERSION);
    if (ver == NULL) {
        ERR_clear_error();
        return -1;
    }
    size_t n = strlen(ver);
    if (n > out_cap || n > (size_t)UINT32_MAX) {
        ERR_clear_error();
        return -1;
    }
    memcpy(out_ptr, ver, n);
    *out_len = (uint32_t)n;
    ERR_clear_error();
    return 0;
}

/* Returns: 1 = valid signature, 0 = invalid signature / policy mismatch, -1 = error / bad SPKI */
int32_t blood_ossl_verify_cose_sig(
    uint32_t alg,
    const uint8_t *spki_ptr,
    size_t spki_len,
    const uint8_t *msg_ptr,
    size_t msg_len,
    const uint8_t *sig_ptr,
    size_t sig_len
) {
    return verify_sig_impl(
        alg, OSSL_MODE_COSE_RAW_OR_DER,
        spki_ptr, spki_len, msg_ptr, msg_len, sig_ptr, sig_len
    );
}

/* Returns: 1 = valid signature, 0 = invalid signature / policy mismatch, -1 = error / bad SPKI */
int32_t blood_ossl_verify_x509_sig(
    uint32_t alg,
    const uint8_t *spki_ptr,
    size_t spki_len,
    const uint8_t *tbs_ptr,
    size_t tbs_len,
    const uint8_t *der_sig_ptr,
    size_t der_sig_len
) {
    return verify_sig_impl(
        alg, OSSL_MODE_X509_DER_ONLY,
        spki_ptr, spki_len, tbs_ptr, tbs_len, der_sig_ptr, der_sig_len
    );
}

/* Backwards-compatible alias delegating to `blood_ossl_verify_cose_sig`. */
int32_t blood_ossl_verify_spki_sig(
    uint32_t alg,
    const uint8_t *spki_ptr,
    size_t spki_len,
    const uint8_t *msg_ptr,
    size_t msg_len,
    const uint8_t *sig_ptr,
    size_t sig_len
) {
    return blood_ossl_verify_cose_sig(
        alg, spki_ptr, spki_len, msg_ptr, msg_len, sig_ptr, sig_len
    );
}

/* Computes audited SHA-256 / SHA-384 / SHA-512 via OpenSSL 3 isolated `OSSL_LIB_CTX`. */
int32_t blood_ossl_sha2_digest(
    uint32_t bits,
    const uint8_t *data_ptr,
    size_t data_len,
    uint8_t *out_ptr,
    size_t out_cap,
    uint32_t *out_len
) {
    if (out_ptr == NULL || out_len == NULL) {
        return -1;
    }
    if (data_len > 0u && data_ptr == NULL) {
        return -1;
    }

    const char *md_name = NULL;
    unsigned int expected_len = 0u;
    switch (bits) {
        case 256u:
            md_name = "SHA256";
            expected_len = 32u;
            break;
        case 384u:
            md_name = "SHA384";
            expected_len = 48u;
            break;
        case 512u:
            md_name = "SHA512";
            expected_len = 64u;
            break;
        default:
            return -1;
    }
    if (out_cap < (size_t)expected_len) {
        return -1;
    }
    if (!ensure_ossl_ready()) {
        return -1;
    }

    EVP_MD *md = EVP_MD_fetch(g_libctx, md_name, NULL);
    if (md == NULL) {
        ERR_clear_error();
        return -1;
    }
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    if (mctx == NULL) {
        EVP_MD_free(md);
        ERR_clear_error();
        return -1;
    }

    static const uint8_t empty_byte = 0;
    const uint8_t *dptr = (data_len == 0u) ? &empty_byte : data_ptr;
    unsigned int md_len = 0u;
    int ok = (EVP_DigestInit_ex2(mctx, md, NULL) == 1 &&
              EVP_DigestUpdate(mctx, dptr, data_len) == 1 &&
              EVP_DigestFinal_ex(mctx, out_ptr, &md_len) == 1 &&
              md_len == expected_len);

    EVP_MD_CTX_free(mctx);
    EVP_MD_free(md);
    ERR_clear_error();
    if (!ok) {
        return -1;
    }
    *out_len = (uint32_t)md_len;
    return 0;
}

/* --- Internal signing & keygen helpers for selftests and test fixtures --- */

static int export_spki_der(EVP_PKEY *pkey, uint8_t *out, size_t cap, uint32_t *out_len) {
    int needed = i2d_PUBKEY(pkey, NULL);
    if (needed <= 0 || (size_t)needed > cap) {
        return -1;
    }
    unsigned char *p = (unsigned char *)out;
    int written = i2d_PUBKEY(pkey, &p);
    if (written != needed) {
        return -1;
    }
    *out_len = (uint32_t)written;
    return 0;
}

static int sign_with_pkey(
    EVP_PKEY *pkey,
    const char *md_name,
    int rsa_padding,
    const char *mgf1_name,
    int pss_salt_len,
    const uint8_t *msg_ptr,
    size_t msg_len,
    uint8_t *sig_out,
    size_t sig_cap,
    size_t *sig_len_out
) {
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    if (mctx == NULL) {
        return -1;
    }
    EVP_PKEY_CTX *pctx = NULL;
    int ok = (EVP_DigestSignInit_ex(mctx, &pctx, md_name, g_libctx, NULL, pkey, NULL) == 1);
    if (ok && rsa_padding == RSA_PKCS1_PSS_PADDING) {
        ok = (pctx != NULL &&
              EVP_PKEY_CTX_set_rsa_padding(pctx, RSA_PKCS1_PSS_PADDING) > 0 &&
              EVP_PKEY_CTX_set_rsa_mgf1_md_name(pctx, mgf1_name, NULL) > 0 &&
              EVP_PKEY_CTX_set_rsa_pss_saltlen(pctx, pss_salt_len) > 0);
    } else if (ok && rsa_padding == RSA_PKCS1_PADDING) {
        ok = (pctx != NULL &&
              EVP_PKEY_CTX_set_rsa_padding(pctx, RSA_PKCS1_PADDING) > 0);
    }
    if (ok) {
        static const uint8_t empty_byte = 0;
        const uint8_t *mptr = (msg_len == 0u) ? &empty_byte : msg_ptr;
        size_t slen = 0;
        ok = (EVP_DigestSign(mctx, NULL, &slen, mptr, msg_len) == 1 && slen <= sig_cap);
        if (ok) {
            ok = (EVP_DigestSign(mctx, sig_out, &slen, mptr, msg_len) == 1);
            if (ok) {
                *sig_len_out = slen;
            }
        }
    }
    EVP_MD_CTX_free(mctx);
    ERR_clear_error();
    return ok ? 0 : -1;
}

static EVP_PKEY *keygen_rsa_pss_sha256(int bits) {
    EVP_PKEY_CTX *kctx = EVP_PKEY_CTX_new_from_name(g_libctx, "RSA-PSS", NULL);
    if (kctx == NULL) {
        return NULL;
    }
    EVP_PKEY *pkey = NULL;
    if (EVP_PKEY_keygen_init(kctx) == 1 &&
        EVP_PKEY_CTX_set_rsa_keygen_bits(kctx, bits) > 0 &&
        EVP_PKEY_CTX_set_rsa_pss_keygen_md_name(kctx, "SHA256", NULL) > 0 &&
        EVP_PKEY_CTX_set_rsa_pss_keygen_mgf1_md_name(kctx, "SHA256") > 0 &&
        EVP_PKEY_CTX_set_rsa_pss_keygen_saltlen(kctx, 32) > 0) {
        (void)EVP_PKEY_keygen(kctx, &pkey);
    }
    EVP_PKEY_CTX_free(kctx);
    ERR_clear_error();
    return pkey;
}

/*
 * Generates a real OpenSSL 3 keypair + SPKI DER + COSE signature + X.509 signature
 * for `alg` (public algs 1..10 or test-only negative-policy codes 101..107).
 * Returns 0 on success, negative on error.
 */
int32_t blood_ossl_gen_test_vector(
    uint32_t alg,
    const uint8_t *msg_ptr,
    size_t msg_len,
    uint8_t *spki_out,
    size_t spki_cap,
    uint32_t *spki_len,
    uint8_t *cose_sig_out,
    size_t cose_sig_cap,
    uint32_t *cose_sig_len,
    uint8_t *x509_sig_out,
    size_t x509_sig_cap,
    uint32_t *x509_sig_len
) {
    if (spki_out == NULL || spki_len == NULL ||
        cose_sig_out == NULL || cose_sig_len == NULL ||
        x509_sig_out == NULL || x509_sig_len == NULL) {
        return -1;
    }
    if (msg_len > 0u && msg_ptr == NULL) {
        return -1;
    }
    if (!ensure_ossl_ready()) {
        return -2;
    }

    EVP_PKEY *pkey = NULL;
    const char *md_name = NULL;
    const char *mgf1_name = NULL;
    int rsa_padding = 0;
    int pss_salt_len = 0;
    size_t ec_coord_len = 0u;

    switch (alg) {
        case OSSL_ALG_ES256:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "EC", "prime256v1");
            md_name = "SHA256";
            ec_coord_len = 32u;
            break;
        case OSSL_ALG_ES384:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "EC", "secp384r1");
            md_name = "SHA384";
            ec_coord_len = 48u;
            break;
        case OSSL_ALG_ES512:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "EC", "secp521r1");
            md_name = "SHA512";
            ec_coord_len = 66u;
            break;
        case OSSL_ALG_PS256:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
            md_name = "SHA256";
            mgf1_name = "SHA256";
            rsa_padding = RSA_PKCS1_PSS_PADDING;
            pss_salt_len = RSA_PSS_SALTLEN_DIGEST;
            break;
        case OSSL_ALG_PS384:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
            md_name = "SHA384";
            mgf1_name = "SHA384";
            rsa_padding = RSA_PKCS1_PSS_PADDING;
            pss_salt_len = RSA_PSS_SALTLEN_DIGEST;
            break;
        case OSSL_ALG_PS512:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
            md_name = "SHA512";
            mgf1_name = "SHA512";
            rsa_padding = RSA_PKCS1_PSS_PADDING;
            pss_salt_len = RSA_PSS_SALTLEN_DIGEST;
            break;
        case OSSL_ALG_RS256:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
            md_name = "SHA256";
            rsa_padding = RSA_PKCS1_PADDING;
            break;
        case OSSL_ALG_RS384:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
            md_name = "SHA384";
            rsa_padding = RSA_PKCS1_PADDING;
            break;
        case OSSL_ALG_RS512:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
            md_name = "SHA512";
            rsa_padding = RSA_PKCS1_PADDING;
            break;
        case OSSL_ALG_ED25519:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "ED25519");
            md_name = NULL;
            break;
        case OSSL_TEST_RSA1024_RS256:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)1024);
            md_name = "SHA256";
            rsa_padding = RSA_PKCS1_PADDING;
            break;
        case OSSL_TEST_RSA1024_PS256:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)1024);
            md_name = "SHA256";
            mgf1_name = "SHA256";
            rsa_padding = RSA_PKCS1_PSS_PADDING;
            pss_salt_len = RSA_PSS_SALTLEN_DIGEST;
            break;
        case OSSL_TEST_PS256_BAD_SALT:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
            md_name = "SHA256";
            mgf1_name = "SHA256";
            rsa_padding = RSA_PKCS1_PSS_PADDING;
            pss_salt_len = 20;
            break;
        case OSSL_TEST_PS256_BAD_MGF1:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
            md_name = "SHA256";
            mgf1_name = "SHA384";
            rsa_padding = RSA_PKCS1_PSS_PADDING;
            pss_salt_len = 32;
            break;
        case OSSL_TEST_RSAPSS_SPKI_256:
            pkey = keygen_rsa_pss_sha256(2048);
            md_name = "SHA256";
            mgf1_name = "SHA256";
            rsa_padding = RSA_PKCS1_PSS_PADDING;
            pss_salt_len = RSA_PSS_SALTLEN_DIGEST;
            break;
        case OSSL_TEST_SECP256K1_ES256:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "EC", "secp256k1");
            md_name = "SHA256";
            ec_coord_len = 32u;
            break;
        case OSSL_TEST_PS256_LARGE_SALT:
            pkey = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
            md_name = "SHA256";
            mgf1_name = "SHA256";
            rsa_padding = RSA_PKCS1_PSS_PADDING;
            pss_salt_len = 48;
            break;
        default:
            return -3;
    }

    if (pkey == NULL) {
        ERR_clear_error();
        return -4;
    }

    if (export_spki_der(pkey, spki_out, spki_cap, spki_len) != 0) {
        EVP_PKEY_free(pkey);
        ERR_clear_error();
        return -5;
    }

    size_t sig_len = 0u;
    if (sign_with_pkey(
            pkey, md_name, rsa_padding, mgf1_name, pss_salt_len,
            msg_ptr, msg_len, x509_sig_out, x509_sig_cap, &sig_len) != 0) {
        EVP_PKEY_free(pkey);
        ERR_clear_error();
        return -6;
    }
    EVP_PKEY_free(pkey);

    if (sig_len > (size_t)UINT32_MAX) {
        ERR_clear_error();
        return -7;
    }
    *x509_sig_len = (uint32_t)sig_len;

    if (ec_coord_len > 0u) {
        if (der_to_p1363(x509_sig_out, sig_len, ec_coord_len, cose_sig_out, cose_sig_cap) != 0) {
            ERR_clear_error();
            return -8;
        }
        *cose_sig_len = (uint32_t)(ec_coord_len * 2u);
    } else {
        if (sig_len > cose_sig_cap) {
            ERR_clear_error();
            return -9;
        }
        memcpy(cose_sig_out, x509_sig_out, sig_len);
        *cose_sig_len = (uint32_t)sig_len;
    }

    ERR_clear_error();
    return 0;
}

static int32_t selftest_single_ec(
    uint32_t alg,
    uint32_t wrong_alg,
    size_t expected_raw_len
) {
    uint8_t msg[36] = "C2PA-OpenSSL3-ECDSA-selftest-vector";
    uint8_t spki[512];
    uint32_t spki_len = 0;
    uint8_t raw_sig[256];
    uint32_t raw_len = 0;
    uint8_t der_sig[256];
    uint32_t der_len = 0;

    if (blood_ossl_gen_test_vector(
            alg, msg, sizeof(msg) - 1u,
            spki, sizeof(spki), &spki_len,
            raw_sig, sizeof(raw_sig), &raw_len,
            der_sig, sizeof(der_sig), &der_len) != 0) {
        return -10;
    }
    if ((size_t)raw_len != expected_raw_len) {
        return -11;
    }
    /* Positive: COSE P1363 raw, COSE DER, X.509 DER */
    if (blood_ossl_verify_cose_sig(alg, spki, spki_len, msg, sizeof(msg) - 1u, raw_sig, raw_len) != 1) {
        return -12;
    }
    if (blood_ossl_verify_cose_sig(alg, spki, spki_len, msg, sizeof(msg) - 1u, der_sig, der_len) != 1) {
        return -13;
    }
    if (blood_ossl_verify_x509_sig(alg, spki, spki_len, msg, sizeof(msg) - 1u, der_sig, der_len) != 1) {
        return -14;
    }
    /* Negative: raw P1363 rejected in X.509 DER-only mode */
    if (blood_ossl_verify_x509_sig(alg, spki, spki_len, msg, sizeof(msg) - 1u, raw_sig, raw_len) != 0) {
        return -15;
    }
    /* Negative: curve/alg mismatch */
    if (blood_ossl_verify_cose_sig(wrong_alg, spki, spki_len, msg, sizeof(msg) - 1u, raw_sig, raw_len) != 0) {
        return -16;
    }
    /* Negative: 1-bit payload tamper */
    msg[0] ^= 0x01u;
    if (blood_ossl_verify_cose_sig(alg, spki, spki_len, msg, sizeof(msg) - 1u, raw_sig, raw_len) != 0) {
        return -17;
    }
    if (blood_ossl_verify_x509_sig(alg, spki, spki_len, msg, sizeof(msg) - 1u, der_sig, der_len) != 0) {
        return -18;
    }
    msg[0] ^= 0x01u;
    /* Negative: 1-bit signature tamper */
    raw_sig[raw_len - 1u] ^= 0x01u;
    if (blood_ossl_verify_cose_sig(alg, spki, spki_len, msg, sizeof(msg) - 1u, raw_sig, raw_len) != 0) {
        return -19;
    }
    der_sig[der_len - 1u] ^= 0x01u;
    if (blood_ossl_verify_x509_sig(alg, spki, spki_len, msg, sizeof(msg) - 1u, der_sig, der_len) != 0) {
        return -20;
    }
    return 0;
}

/* End-to-end OpenSSL 3 selftest for ECDSA P-521 (ES512) COSE 132-byte P1363 + X.509 DER. */
int32_t blood_ossl_selftest_es512(void) {
    return selftest_single_ec(OSSL_ALG_ES512, OSSL_ALG_ES256, 132u);
}

/* End-to-end OpenSSL 3 selftest covering ES256, ES384, ES512, PS256/384/512, RS256/384/512, Ed25519. */
int32_t blood_ossl_selftest_all(void) {
    if (!ensure_ossl_ready()) {
        return -1;
    }
    if (selftest_single_ec(OSSL_ALG_ES256, OSSL_ALG_ES512, 64u) != 0) {
        return -2;
    }
    if (selftest_single_ec(OSSL_ALG_ES384, OSSL_ALG_ES256, 96u) != 0) {
        return -3;
    }
    if (selftest_single_ec(OSSL_ALG_ES512, OSSL_ALG_ES384, 132u) != 0) {
        return -4;
    }

    /* Single 2048-bit RSA keypair reused across PS256/384/512 and RS256/384/512 for speed. */
    EVP_PKEY *rsa_key = EVP_PKEY_Q_keygen(g_libctx, NULL, "RSA", (size_t)2048);
    if (rsa_key == NULL) {
        ERR_clear_error();
        return -5;
    }
    uint8_t rsa_spki[1024];
    uint32_t rsa_spki_len = 0;
    if (export_spki_der(rsa_key, rsa_spki, sizeof(rsa_spki), &rsa_spki_len) != 0) {
        EVP_PKEY_free(rsa_key);
        ERR_clear_error();
        return -6;
    }

    static const struct {
        uint32_t alg;
        uint32_t wrong_alg;
        const char *md;
        int padding;
    } rsa_cases[6] = {
        { OSSL_ALG_PS256, OSSL_ALG_RS256, "SHA256", RSA_PKCS1_PSS_PADDING },
        { OSSL_ALG_PS384, OSSL_ALG_RS384, "SHA384", RSA_PKCS1_PSS_PADDING },
        { OSSL_ALG_PS512, OSSL_ALG_RS512, "SHA512", RSA_PKCS1_PSS_PADDING },
        { OSSL_ALG_RS256, OSSL_ALG_PS256, "SHA256", RSA_PKCS1_PADDING },
        { OSSL_ALG_RS384, OSSL_ALG_PS384, "SHA384", RSA_PKCS1_PADDING },
        { OSSL_ALG_RS512, OSSL_ALG_PS512, "SHA512", RSA_PKCS1_PADDING }
    };

    uint8_t msg[32] = "C2PA-OpenSSL3-RSA-selftest-data";
    uint8_t sig[512];
    for (size_t i = 0; i < 6u; i++) {
        size_t slen = 0u;
        if (sign_with_pkey(
                rsa_key, rsa_cases[i].md, rsa_cases[i].padding,
                rsa_cases[i].md, RSA_PSS_SALTLEN_DIGEST,
                msg, sizeof(msg) - 1u, sig, sizeof(sig), &slen) != 0) {
            EVP_PKEY_free(rsa_key);
            return -7;
        }
        if (blood_ossl_verify_cose_sig(
                rsa_cases[i].alg, rsa_spki, rsa_spki_len,
                msg, sizeof(msg) - 1u, sig, slen) != 1) {
            EVP_PKEY_free(rsa_key);
            return -8;
        }
        if (blood_ossl_verify_x509_sig(
                rsa_cases[i].alg, rsa_spki, rsa_spki_len,
                msg, sizeof(msg) - 1u, sig, slen) != 1) {
            EVP_PKEY_free(rsa_key);
            return -9;
        }
        /* Cross-padding mismatch rejected */
        if (blood_ossl_verify_cose_sig(
                rsa_cases[i].wrong_alg, rsa_spki, rsa_spki_len,
                msg, sizeof(msg) - 1u, sig, slen) != 0) {
            EVP_PKEY_free(rsa_key);
            return -10;
        }
        /* 1-bit signature tamper rejected */
        sig[slen - 1u] ^= 0x01u;
        if (blood_ossl_verify_cose_sig(
                rsa_cases[i].alg, rsa_spki, rsa_spki_len,
                msg, sizeof(msg) - 1u, sig, slen) != 0) {
            EVP_PKEY_free(rsa_key);
            return -11;
        }
    }
    EVP_PKEY_free(rsa_key);

    /* Ed25519 */
    uint8_t ed_spki[128];
    uint32_t ed_spki_len = 0;
    uint8_t ed_cose[128];
    uint32_t ed_cose_len = 0;
    uint8_t ed_x509[128];
    uint32_t ed_x509_len = 0;
    if (blood_ossl_gen_test_vector(
            OSSL_ALG_ED25519, msg, sizeof(msg) - 1u,
            ed_spki, sizeof(ed_spki), &ed_spki_len,
            ed_cose, sizeof(ed_cose), &ed_cose_len,
            ed_x509, sizeof(ed_x509), &ed_x509_len) != 0 ||
        ed_cose_len != 64u) {
        return -12;
    }
    if (blood_ossl_verify_cose_sig(
            OSSL_ALG_ED25519, ed_spki, ed_spki_len,
            msg, sizeof(msg) - 1u, ed_cose, ed_cose_len) != 1) {
        return -13;
    }
    if (blood_ossl_verify_x509_sig(
            OSSL_ALG_ED25519, ed_spki, ed_spki_len,
            msg, sizeof(msg) - 1u, ed_x509, ed_x509_len) != 1) {
        return -14;
    }
    ed_cose[0] ^= 0x80u;
    if (blood_ossl_verify_cose_sig(
            OSSL_ALG_ED25519, ed_spki, ed_spki_len,
            msg, sizeof(msg) - 1u, ed_cose, ed_cose_len) != 0) {
        return -15;
    }

    ERR_clear_error();
    return 0;
}
