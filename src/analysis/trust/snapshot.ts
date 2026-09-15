import productionAnchors from "./c2pa-trust-list.pem?raw";

export const PRODUCTION_TRUST_ANCHORS_PEM = productionAnchors;

export const TRUST_SNAPSHOT = {
  source: "https://github.com/c2pa-org/conformance-public/blob/main/trust-list/C2PA-TRUST-LIST.pem",
  retrievedAt: "2026-09-15",
  sha256: "75cacc98b79ecac33713c7ecfb58d4a0ef383f3c1f886e7409f9e37e8664aea5",
  certificateCount: 30,
} as const;
