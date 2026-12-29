#!/usr/bin/env python3
"""Builds a minimal C2PA JUMBF JPEG signed with ECDSA P-521 (ES512, COSE -36).

Uses the system `openssl` CLI for real P-521 root/leaf certificate generation and ECDSA-SHA512
signing, then packages the signature in COSE_Sign1 + ISO 19566-5 JUMBF + JPEG APP11 segments.
Outputs:
  - p521-es512-c2pa.jpg  (real C2PA JUMBF JPEG, P-521 leaf signed by P-521 root)
  - p521-root.pem        (P-521 root CA trust anchor)

Requires OpenSSL 3.x CLI. The script generates fresh ephemeral keys each run; the committed
fixture bytes in this directory are fixed and immutable for tests.
Usage: python3 packages/prov_openssl/fixtures/generate_p521_fixture.py
"""
from __future__ import annotations

import hashlib
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent.parent
BASE_JPEG = REPO / "tests/fixtures/images/jpeg-iptc-capture.jpg"

UUID_C2PA_STORE = bytes.fromhex("6332706100110010800000aa00389b71")
UUID_C2PA_MANIFEST = bytes.fromhex("63326d6100110010800000aa00389b71")
UUID_C2PA_ASSERTIONS = bytes.fromhex("6332617300110010800000aa00389b71")
UUID_C2PA_CLAIM_V1 = bytes.fromhex("6332636c00110010800000aa00389b71")
UUID_C2PA_SIGNATURE = bytes.fromhex("6332637300110010800000aa00389b71")
UUID_CBOR = bytes.fromhex("63626f7200110010800000aa00389b71")


def run(*args: str, cwd: Path) -> bytes:
    res = subprocess.run(args, cwd=cwd, check=True, capture_output=True)
    return res.stdout


def cbor_head(major: int, n: int) -> bytes:
    if n < 24:
        return bytes([(major << 5) | n])
    if n < 0x100:
        return bytes([(major << 5) | 24, n])
    if n < 0x10000:
        return bytes([(major << 5) | 25]) + struct.pack(">H", n)
    if n < 0x100000000:
        return bytes([(major << 5) | 26]) + struct.pack(">I", n)
    return bytes([(major << 5) | 27]) + struct.pack(">Q", n)


def cbor_int(n: int) -> bytes:
    if n >= 0:
        return cbor_head(0, n)
    return cbor_head(1, -1 - n)


def cbor_bytes(b: bytes) -> bytes:
    return cbor_head(2, len(b)) + b


def cbor_text(s: str) -> bytes:
    b = s.encode("utf-8")
    return cbor_head(3, len(b)) + b


def cbor_array(items: list[bytes]) -> bytes:
    return cbor_head(4, len(items)) + b"".join(items)


def cbor_map(pairs: list[tuple[str, bytes]]) -> bytes:
    return cbor_head(5, len(pairs)) + b"".join(cbor_text(k) + v for k, v in pairs)


def box(btype: bytes, payload: bytes) -> bytes:
    assert len(btype) == 4
    return struct.pack(">I", 8 + len(payload)) + btype + payload


def make_jumb(uuid: bytes, label: str, children: list[bytes]) -> bytes:
    jumd_body = uuid + b"\x03" + label.encode("utf-8") + b"\x00"
    return box(b"jumb", box(b"jumd", jumd_body) + b"".join(children))


def make_content(btype: bytes, payload: bytes) -> bytes:
    return box(btype, payload)


def der_ecdsa_to_p1363(der: bytes, coord_len: int) -> bytes:
    # Minimal strict DER SEQUENCE { INTEGER r, INTEGER s } parser.
    assert der[0] == 0x30
    idx = 2 if der[1] < 0x80 else 2 + (der[1] & 0x7F)
    assert der[idx] == 0x02
    r_len = der[idx + 1]
    r = der[idx + 2 : idx + 2 + r_len]
    idx = idx + 2 + r_len
    assert der[idx] == 0x02
    s_len = der[idx + 1]
    s = der[idx + 2 : idx + 2 + s_len]
    idx = idx + 2 + s_len
    assert idx == len(der)
    r = r.lstrip(b"\x00")
    s = s.lstrip(b"\x00")
    assert len(r) <= coord_len and len(s) <= coord_len
    return r.rjust(coord_len, b"\x00") + s.rjust(coord_len, b"\x00")


def main() -> None:
    base_jpeg = BASE_JPEG.read_bytes()
    assert base_jpeg[:2] == b"\xff\xd8"
    image_digest = hashlib.sha256(base_jpeg).digest()

    with tempfile.TemporaryDirectory(prefix="p521-c2pa-") as td:
        td_path = Path(td)
        run("openssl", "ecparam", "-name", "secp521r1", "-genkey", "-noout", "-out", "root.key", cwd=td_path)
        run("openssl", "ecparam", "-name", "secp521r1", "-genkey", "-noout", "-out", "leaf.key", cwd=td_path)
        run(
            "openssl", "req", "-x509", "-new", "-key", "root.key", "-sha512", "-days", "3650",
            "-subj", "/C=US/O=Blood P521 Test/CN=P521 Root CA",
            "-addext", "basicConstraints=critical,CA:TRUE",
            "-addext", "keyUsage=critical,keyCertSign",
            "-out", "root.pem", cwd=td_path,
        )
        run(
            "openssl", "req", "-new", "-key", "leaf.key",
            "-subj", "/C=US/O=Blood P521 Test/CN=P521 Leaf Signer",
            "-out", "leaf.csr", cwd=td_path,
        )
        (td_path / "leaf.ext").write_text(
            "basicConstraints=critical,CA:FALSE\n"
            "keyUsage=critical,digitalSignature\n"
        )
        run(
            "openssl", "x509", "-req", "-in", "leaf.csr", "-CA", "root.pem", "-CAkey", "root.key",
            "-set_serial", "2", "-sha512", "-days", "3650", "-extfile", "leaf.ext",
            "-out", "leaf.pem", cwd=td_path,
        )
        root_pem = (td_path / "root.pem").read_bytes()
        leaf_der = run("openssl", "x509", "-in", "leaf.pem", "-outform", "DER", cwd=td_path)

        excl_len = 0
        final_jumbf = b""
        for _ in range(8):
            hash_cbor = cbor_map([
                ("alg", cbor_text("sha256")),
                ("hash", cbor_bytes(image_digest)),
                ("exclusions", cbor_array([
                    cbor_map([
                        ("start", cbor_int(2)),
                        ("length", cbor_int(excl_len)),
                    ])
                ])),
            ])
            assertion = make_jumb(UUID_CBOR, "c2pa.hash.data", [make_content(b"cbor", hash_cbor)])
            assertion_hash = hashlib.sha256(assertion[8:]).digest()
            claim_cbor = cbor_map([
                ("dc:title", cbor_text("OpenSSL P-521 ES512 Fixture")),
                ("alg", cbor_text("sha256")),
                ("claim_generator", cbor_text("BloodOpenSslP521Fixture/1.0")),
                ("signature", cbor_text("self#jumbf=c2pa.signature")),
                ("assertions", cbor_array([
                    cbor_map([
                        ("url", cbor_text("self#jumbf=c2pa.assertions/c2pa.hash.data")),
                        ("hash", cbor_bytes(assertion_hash)),
                    ])
                ])),
            ])
            protected = cbor_head(5, 2) + cbor_int(1) + cbor_int(-36) + cbor_int(33) + cbor_array([cbor_bytes(leaf_der)])
            sig_structure = cbor_array([
                cbor_text("Signature1"),
                cbor_bytes(protected),
                cbor_bytes(b""),
                cbor_bytes(claim_cbor),
            ])
            (td_path / "claim.cbor").write_bytes(sig_structure)
            run(
                "openssl", "dgst", "-sha512", "-sign", "leaf.key", "-out", "sig.der",
                "claim.cbor", cwd=td_path,
            )
            der_sig = (td_path / "sig.der").read_bytes()
            raw_sig = der_ecdsa_to_p1363(der_sig, 66)
            assert len(raw_sig) == 132
            cose = (
                cbor_head(6, 18)
                + cbor_array([
                    cbor_bytes(protected),
                    cbor_head(5, 0),
                    b"\xf6",
                    cbor_bytes(raw_sig),
                ])
            )
            assertions_store = make_jumb(UUID_C2PA_ASSERTIONS, "c2pa.assertions", [assertion])
            claim_box = make_jumb(UUID_C2PA_CLAIM_V1, "c2pa.claim", [make_content(b"cbor", claim_cbor)])
            sig_box = make_jumb(UUID_C2PA_SIGNATURE, "c2pa.signature", [make_content(b"cbor", cose)])
            manifest = make_jumb(
                UUID_C2PA_MANIFEST,
                "urn:uuid:7021a521-7c2a-4f1b-9e3c-512c2a2026f1",
                [assertions_store, claim_box, sig_box],
            )
            store = make_jumb(UUID_C2PA_STORE, "c2pa", [manifest])
            payload_len = 8 + len(store)
            seg_total = 4 + payload_len
            final_jumbf = store
            if seg_total == excl_len:
                break
            excl_len = seg_total

        payload = b"JP" + struct.pack(">H", 1) + struct.pack(">I", 0) + final_jumbf
        seg_len = len(payload) + 2
        assert seg_len <= 0xFFFF
        app11 = b"\xff\xeb" + struct.pack(">H", seg_len) + payload
        fixture = base_jpeg[:2] + app11 + base_jpeg[2:]
        assert len(app11) == excl_len

        sig_offset = fixture.find(raw_sig)
        assert sig_offset >= 0
        payload_tamper_offset = 2 + len(app11) + (len(base_jpeg) - 4)
        (ROOT / "p521-es512-c2pa.jpg").write_bytes(fixture)
        (ROOT / "p521-root.pem").write_bytes(root_pem)
        print(f"wrote p521-es512-c2pa.jpg ({len(fixture)} bytes)")
        print(f"wrote p521-root.pem ({len(root_pem)} bytes)")
        print(f"APP11 segment: offset=2 length={len(app11)}")
        print(f"COSE raw P-521 signature: offset={sig_offset} length={len(raw_sig)}")
        print(f"JPEG payload tamper byte offset: {payload_tamper_offset}")


if __name__ == "__main__":
    main()
