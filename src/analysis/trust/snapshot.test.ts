import { createHash, X509Certificate } from "node:crypto";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vite-plus/test";
import { PRODUCTION_TRUST_ANCHORS_PEM, TRUST_SNAPSHOT } from "./snapshot";

const PEM_URL = new URL("./c2pa-trust-list.pem", import.meta.url);
const CERT_BLOCK_RE = /-----BEGIN CERTIFICATE-----[\s\S]*?-----END CERTIFICATE-----/g;
const TEST_ROOT_RE = /\b(?:FOR\s+TESTING_ONLY|TESTING_ONLY|TEST[\s_-]+ROOT|C2PA[\s_-]+TEST)\b/i;

describe("C2PA production trust list snapshot", () => {
  const pemBytes = readFileSync(PEM_URL);
  const pemText = pemBytes.toString("utf8");
  const certBlocks = pemText.match(CERT_BLOCK_RE) ?? [];

  it("matches the pinned SHA-256 digest and raw import content", () => {
    const actualSha256 = createHash("sha256").update(pemBytes).digest("hex");
    expect(TRUST_SNAPSHOT.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(actualSha256).toBe(TRUST_SNAPSHOT.sha256);
    expect(PRODUCTION_TRUST_ANCHORS_PEM).toBe(pemText);
  });

  it("matches the declared certificate count and metadata format", () => {
    expect(TRUST_SNAPSHOT.source).toMatch(/^https:\/\//);
    expect(TRUST_SNAPSHOT.retrievedAt).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    expect(certBlocks.length).toBe(TRUST_SNAPSHOT.certificateCount);
    expect(certBlocks.length).toBeGreaterThan(0);
  });

  it("contains only valid, unique X.509 certificates with zero test roots", () => {
    expect(pemText).not.toMatch(TEST_ROOT_RE);

    const fingerprints = new Set<string>();
    for (const [index, block] of certBlocks.entries()) {
      const cert = new X509Certificate(block);
      expect(cert.subject.length, `cert[${index}] subject`).toBeGreaterThan(0);
      expect(cert.issuer.length, `cert[${index}] issuer`).toBeGreaterThan(0);
      expect(cert.serialNumber.length, `cert[${index}] serialNumber`).toBeGreaterThan(0);
      expect(cert.fingerprint256.length, `cert[${index}] fingerprint256`).toBeGreaterThan(0);

      expect(cert.subject, `cert[${index}] subject is not a test root`).not.toMatch(TEST_ROOT_RE);
      expect(cert.issuer, `cert[${index}] issuer is not a test root`).not.toMatch(TEST_ROOT_RE);

      expect(fingerprints.has(cert.fingerprint256), `cert[${index}] unique fingerprint`).toBe(
        false,
      );
      fingerprints.add(cert.fingerprint256);
    }
  });

  it("has sane non-expired validity windows across all bundled anchors", () => {
    const snapshotMs = Date.parse(`${TRUST_SNAPSHOT.retrievedAt}T23:59:59Z`);
    const nowMs = Date.now();
    expect(Number.isFinite(snapshotMs)).toBe(true);

    for (const [index, block] of certBlocks.entries()) {
      const cert = new X509Certificate(block);
      const validFromMs = Date.parse(cert.validFrom);
      const validToMs = Date.parse(cert.validTo);

      expect(Number.isFinite(validFromMs), `cert[${index}] validFrom parseable`).toBe(true);
      expect(Number.isFinite(validToMs), `cert[${index}] validTo parseable`).toBe(true);
      expect(validFromMs, `cert[${index}] validFrom < validTo`).toBeLessThan(validToMs);
      expect(validFromMs, `cert[${index}] issued on or before snapshot date`).toBeLessThanOrEqual(
        snapshotMs,
      );
      expect(validToMs, `cert[${index}] valid beyond snapshot date`).toBeGreaterThan(snapshotMs);
      expect(validToMs, `cert[${index}] not currently expired`).toBeGreaterThan(nowMs);
    }
  });
});
