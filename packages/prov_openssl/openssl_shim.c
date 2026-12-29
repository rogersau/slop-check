/*
 * Narrow C11 shim bridging Blood's `prov_openssl` to system OpenSSL 3.0+ (`libcrypto`).
 *
 * - Uses an isolated `OSSL_LIB_CTX` with only the `default` provider loaded.
 * - Supports ES256/ES384/ES512 (P-256/P-384/P-521), PS256/PS384/PS512 (RSA-PSS),
 *   RS256/RS384/RS512 (RSA PKCS#1 v1.5), and Ed25519.
 * - Drains per-thread OpenSSL error/thread state before every return.
 */
#include <stddef.h>
#include <stdint.h>

#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/opensslv.h>
#include <openssl/provider.h>
#include <openssl/rsa.h>
#include <openssl/x509.h>

#if !defined(OPENSSL_VERSION_NUMBER) || OPENSSL_VERSION_NUMBER < 0x30000000L
#error "prov_openssl requires OpenSSL 3.0 or newer"
#endif

#define OSSL_ALG_ES256 1u
#define OSSL_ALG_ES384 2u
#define OSSL_ALG_ES512 3u
#define OSSL_ALG_PS256 4u
#define OSSL_ALG_PS384 5u
#define OSSL_ALG_PS512 6u
#define OSSL_ALG_RS256 7u
#define OSSL_ALG_RS384 8u
#define OSSL_ALG_RS512 9u
#define OSSL_ALG_ED25519 10u

static void cleanup_libctx(OSSL_LIB_CTX *libctx, OSSL_PROVIDER *prov) {
    if (prov != NULL) {
        (void)OSSL_PROVIDER_unload(prov);
    }
    ERR_clear_error();
    if (libctx != NULL) {
        OPENSSL_thread_stop_ex(libctx);
        OSSL_LIB_CTX_free(libctx);
    }
}

int32_t blood_ossl_available(void) {
    OPENSSL_init_crypto(OPENSSL_INIT_NO_LOAD_CONFIG, NULL);
    OSSL_LIB_CTX *libctx = OSSL_LIB_CTX_new();
    if (libctx == NULL) {
        return 0;
    }
    OSSL_PROVIDER *prov = OSSL_PROVIDER_load(libctx, "default");
    int ok = (prov != NULL) ? 1 : 0;
    cleanup_libctx(libctx, prov);
    return ok;
}

/* Returns: 1 = valid signature, 0 = invalid signature, -1 = unsupported / error */
int32_t blood_ossl_verify_spki_sig(
    uint32_t alg,
    const uint8_t *spki_ptr,
    size_t spki_len,
    const uint8_t *msg_ptr,
    size_t msg_len,
    const uint8_t *sig_ptr,
    size_t sig_len
) {
    if (spki_ptr == NULL || spki_len == 0 || sig_ptr == NULL || sig_len == 0) {
        return -1;
    }
    if (msg_len > 0 && msg_ptr == NULL) {
        return -1;
    }

    const char *md_name = NULL;
    int is_pss = 0;
    int is_ed25519 = 0;
    switch (alg) {
        case OSSL_ALG_ES256:
        case OSSL_ALG_RS256:
            md_name = "SHA256";
            break;
        case OSSL_ALG_ES384:
        case OSSL_ALG_RS384:
            md_name = "SHA384";
            break;
        case OSSL_ALG_ES512:
        case OSSL_ALG_RS512:
            md_name = "SHA512";
            break;
        case OSSL_ALG_PS256:
            md_name = "SHA256";
            is_pss = 1;
            break;
        case OSSL_ALG_PS384:
            md_name = "SHA384";
            is_pss = 1;
            break;
        case OSSL_ALG_PS512:
            md_name = "SHA512";
            is_pss = 1;
            break;
        case OSSL_ALG_ED25519:
            is_ed25519 = 1;
            break;
        default:
            return -1;
    }

    OPENSSL_init_crypto(OPENSSL_INIT_NO_LOAD_CONFIG, NULL);
    OSSL_LIB_CTX *libctx = OSSL_LIB_CTX_new();
    if (libctx == NULL) {
        return -1;
    }
    OSSL_PROVIDER *prov = OSSL_PROVIDER_load(libctx, "default");
    if (prov == NULL) {
        cleanup_libctx(libctx, NULL);
        return -1;
    }

    int32_t result = -1;
    const unsigned char *p = (const unsigned char *)spki_ptr;
    EVP_PKEY *pkey = d2i_PUBKEY_ex(NULL, &p, (long)spki_len, libctx, NULL);
    if (pkey == NULL || (size_t)(p - (const unsigned char *)spki_ptr) != spki_len) {
        EVP_PKEY_free(pkey);
        cleanup_libctx(libctx, prov);
        return -1;
    }

    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    if (mctx != NULL) {
        EVP_PKEY_CTX *pctx = NULL;
        int init_ok = EVP_DigestVerifyInit_ex(
            mctx, &pctx, is_ed25519 ? NULL : md_name, libctx, NULL, pkey, NULL
        );
        if (init_ok == 1 && is_pss) {
            if (pctx == NULL ||
                EVP_PKEY_CTX_set_rsa_padding(pctx, RSA_PKCS1_PSS_PADDING) <= 0 ||
                EVP_PKEY_CTX_set_rsa_pss_saltlen(pctx, RSA_PSS_SALTLEN_DIGEST) <= 0) {
                init_ok = 0;
            }
        }
        if (init_ok == 1) {
            static const uint8_t empty_byte = 0;
            const uint8_t *mptr = (msg_len == 0) ? &empty_byte : msg_ptr;
            int vrc = EVP_DigestVerify(mctx, sig_ptr, sig_len, mptr, msg_len);
            if (vrc == 1) {
                result = 1;
            } else if (vrc == 0) {
                result = 0;
            } else {
                result = -1;
            }
        }
        EVP_MD_CTX_free(mctx);
    }

    EVP_PKEY_free(pkey);
    cleanup_libctx(libctx, prov);
    return result;
}
