#!/usr/bin/env node
/**
 * Offline C2PA production trust-list health checker.
 *
 * Verifies `assets/trust/c2pa-trust-list.pem` against the pinned metadata
 * constants (`TRUST_SNAPSHOT_DATE`, `TRUST_SNAPSHOT_SHA256`,
 * `TRUST_SNAPSHOT_CERT_COUNT`) in `packages/prov_types/types.blood` using
 * Node 24 built-ins (`node:crypto` `X509Certificate` & `createHash`).
 *
 * Default execution is 100% offline. Pass `--check-upstream` explicitly to
 * compare against the upstream C2PA conformance repository trust list.
 */
import { createHash, X509Certificate } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";

const REPO_ROOT = resolve(import.meta.dirname, "..");
const DEFAULT_PEM_PATH = resolve(REPO_ROOT, "assets/trust/c2pa-trust-list.pem");
const DEFAULT_SNAPSHOT_PATH = resolve(REPO_ROOT, "packages/prov_types/types.blood");
const DEFAULT_OUTPUT_PATH = resolve(REPO_ROOT, ".cache/validation-results/trust-health.json");
const UPSTREAM_TRUST_LIST_URL =
  "https://raw.githubusercontent.com/c2pa-org/conformance-public/main/trust-list/C2PA-TRUST-LIST.pem";
const MIN_CERTIFICATE_COUNT = 20;
const EXPIRY_WARNING_DAYS = 90;
const MS_PER_DAY = 86_400_000;
const PEM_BLOCK_PATTERN = /-----BEGIN CERTIFICATE-----[\s\S]*?-----END CERTIFICATE-----/g;
const TEST_ROOT_PATTERN = /FOR\s+TESTING_ONLY|TESTING_ONLY|C2PA\s+Test\s+(?:Root|Signing)/i;

function parseArgs(argv) {
  let checkUpstream = false;
  let printJson = false;
  let outputPath = DEFAULT_OUTPUT_PATH;
  let pemPath = DEFAULT_PEM_PATH;
  let snapshotPath = DEFAULT_SNAPSHOT_PATH;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--check-upstream") {
      checkUpstream = true;
    } else if (arg === "--json") {
      printJson = true;
    } else if (arg === "--out") {
      const next = argv[i + 1];
      if (!next || next.startsWith("--")) {
        throw new Error("--out requires a file path.");
      }
      outputPath = resolve(next);
      i += 1;
    } else if (arg === "--pem") {
      const next = argv[i + 1];
      if (!next || next.startsWith("--")) {
        throw new Error("--pem requires a file path.");
      }
      pemPath = resolve(next);
      i += 1;
    } else if (arg === "--snapshot") {
      const next = argv[i + 1];
      if (!next || next.startsWith("--")) {
        throw new Error("--snapshot requires a file path.");
      }
      snapshotPath = resolve(next);
      i += 1;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }

  return { checkUpstream, printJson, outputPath, pemPath, snapshotPath };
}

function parseSnapshotMetadata(sourceText) {
  const dateMatch = /TRUST_SNAPSHOT_DATE\s*:\s*str\s*=\s*"([^"]+)"/.exec(sourceText);
  const shaMatch = /TRUST_SNAPSHOT_SHA256\s*:\s*str\s*=\s*"([0-9a-f]{64})"/i.exec(sourceText);
  const countMatch = /TRUST_SNAPSHOT_CERT_COUNT\s*:\s*u32\s*=\s*(\d+)(?:u32)?/.exec(sourceText);

  if (!dateMatch || !shaMatch || !countMatch) {
    throw new Error(
      "Could not parse TRUST_SNAPSHOT_DATE / TRUST_SNAPSHOT_SHA256 / TRUST_SNAPSHOT_CERT_COUNT from packages/prov_types/types.blood.",
    );
  }

  return {
    snapshotDate: dateMatch[1],
    expectedSha256: shaMatch[1].toLowerCase(),
    expectedCount: Number.parseInt(countMatch[1], 10),
  };
}

function normalizeDistinguishedName(value) {
  return value.replace(/\r?\n+/g, ", ").trim();
}

function extractPemBlocks(pemText) {
  return pemText.match(PEM_BLOCK_PATTERN) ?? [];
}

async function fetchUpstreamSummary(localSha256, localCount) {
  const response = await fetch(UPSTREAM_TRUST_LIST_URL, {
    headers: { accept: "text/plain" },
    redirect: "error",
    signal: AbortSignal.timeout(15_000),
  });
  if (!response.ok) {
    throw new Error(`Upstream trust-list fetch failed with HTTP ${response.status}.`);
  }
  const upstreamBytes = new Uint8Array(await response.arrayBuffer());
  const upstreamText = new TextDecoder().decode(upstreamBytes);
  const upstreamSha256 = createHash("sha256").update(upstreamBytes).digest("hex");
  const upstreamCount = extractPemBlocks(upstreamText).length;
  return {
    url: UPSTREAM_TRUST_LIST_URL,
    sha256: upstreamSha256,
    certificateCount: upstreamCount,
    matchesLocalSha256: upstreamSha256 === localSha256,
    countDiff: upstreamCount - localCount,
  };
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  const [pemBytes, snapshotSource] = await Promise.all([
    readFile(options.pemPath),
    readFile(options.snapshotPath, "utf8"),
  ]);

  if (pemBytes.byteLength === 0) {
    throw new Error(`Trust-list PEM file is empty: ${options.pemPath}`);
  }

  const { snapshotDate, expectedSha256, expectedCount } = parseSnapshotMetadata(snapshotSource);
  const actualSha256 = createHash("sha256").update(pemBytes).digest("hex");
  const pemText = pemBytes.toString("utf8");
  const blocks = extractPemBlocks(pemText);

  const nowMs = Date.now();
  const checkedAt = new Date(nowMs).toISOString();
  let containsTestRoot = TEST_ROOT_PATTERN.test(pemText);
  let expiredCount = 0;
  let expiringWithin90Days = 0;
  let soonestExpiryMs = Number.POSITIVE_INFINITY;
  let parseErrors = 0;

  const certificates = [];

  for (const block of blocks) {
    try {
      const cert = new X509Certificate(block);
      const subject = normalizeDistinguishedName(cert.subject);
      const issuer = normalizeDistinguishedName(cert.issuer);
      const validFromMs = Date.parse(cert.validFrom);
      const validToMs = Date.parse(cert.validTo);
      const validFrom = Number.isFinite(validFromMs)
        ? new Date(validFromMs).toISOString()
        : cert.validFrom;
      const validTo = Number.isFinite(validToMs) ? new Date(validToMs).toISOString() : cert.validTo;
      const daysRemaining = Number.isFinite(validToMs)
        ? Math.floor((validToMs - nowMs) / MS_PER_DAY)
        : -1;
      const expired = !Number.isFinite(validToMs) || validToMs <= nowMs;

      if (expired) {
        expiredCount += 1;
      } else if (daysRemaining <= EXPIRY_WARNING_DAYS) {
        expiringWithin90Days += 1;
      }

      if (Number.isFinite(validToMs) && validToMs < soonestExpiryMs) {
        soonestExpiryMs = validToMs;
      }

      if (TEST_ROOT_PATTERN.test(subject) || TEST_ROOT_PATTERN.test(issuer)) {
        containsTestRoot = true;
      }

      certificates.push({
        subject,
        issuer,
        validFrom,
        validTo,
        expired,
        daysRemaining,
      });
    } catch {
      parseErrors += 1;
    }
  }

  const actualCount = certificates.length;
  const sha256Match = actualSha256 === expectedSha256;
  const countMatch = actualCount === expectedCount && blocks.length === expectedCount;
  const meetsMinimumCount = actualCount >= MIN_CERTIFICATE_COUNT;
  const soonestExpiry = Number.isFinite(soonestExpiryMs)
    ? new Date(soonestExpiryMs).toISOString()
    : null;

  const ok =
    pemBytes.byteLength > 0 &&
    meetsMinimumCount &&
    sha256Match &&
    countMatch &&
    !containsTestRoot &&
    expiredCount === 0 &&
    parseErrors === 0;

  const report = {
    checkedAt,
    snapshotDate,
    minCertificateCount: MIN_CERTIFICATE_COUNT,
    meetsMinimumCount,
    expectedSha256,
    actualSha256,
    sha256Match,
    expectedCount,
    actualCount,
    countMatch,
    parseErrors,
    expiredCount,
    expiringWithin90Days,
    soonestExpiry,
    containsTestRoot,
    certificates,
    ok,
  };

  if (options.checkUpstream) {
    report.upstream = await fetchUpstreamSummary(actualSha256, actualCount);
  }

  await mkdir(dirname(options.outputPath), { recursive: true });
  await writeFile(options.outputPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");

  if (options.printJson) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    const status = ok ? "OK" : "FAILED";
    console.log(
      `Trust-list health: ${status} (${actualCount}/${expectedCount} certs, min=${MIN_CERTIFICATE_COUNT}, sha256Match=${sha256Match}, parseErrors=${parseErrors}, expired=${expiredCount}, expiring<=90d=${expiringWithin90Days}, testRoot=${containsTestRoot}, soonestExpiry=${soonestExpiry ?? "none"})`,
    );
    if (expiringWithin90Days > 0) {
      console.warn(
        `Warning: ${expiringWithin90Days} trust-list certificate(s) expire within ${EXPIRY_WARNING_DAYS} days (soonest: ${soonestExpiry ?? "unknown"}).`,
      );
    }
    if (report.upstream) {
      console.log(
        `Upstream comparison: matchesLocalSha256=${report.upstream.matchesLocalSha256}, countDiff=${report.upstream.countDiff} (upstream=${report.upstream.certificateCount})`,
      );
    }
  }

  process.exit(ok ? 0 : 1);
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exit(2);
});
