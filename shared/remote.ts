import type { CheckResult, Finding } from "./analysis";

/**
 * Wire contract shared by the browser and the Worker. The consent policy
 * version changes whenever the disclosure or provider set changes; the Worker
 * rejects scans that carry an older version.
 */
export const REMOTE_CONSENT_POLICY_VERSION = "2026-09-15-local";

export const TURNSTILE_ACTION = "remote-check";
export const TURNSTILE_TOKEN_HEADER = "x-turnstile-token";

export type TurnstileCapabilities = {
  required: boolean;
  siteKey: string | null;
};

export type RemoteProviderDefinition = {
  id: string;
  label: string;
  disclosure: string;
};

export const REMOTE_PROVIDERS: readonly RemoteProviderDefinition[] = [
  {
    id: "openai-provenance",
    label: "OpenAI",
    disclosure:
      "Sends the original image, including any embedded metadata, to OpenAI through this site's Cloudflare Worker. OpenAI's content provenance checks are not eligible for Zero Data Retention, and they only report OpenAI-issued signals.",
  },
];

export function remoteProvider(id: string): RemoteProviderDefinition | undefined {
  return REMOTE_PROVIDERS.find((provider) => provider.id === id);
}

export type CapabilitiesChecker = {
  id: string;
  kind: "local" | "remote";
  available: boolean;
  reasonCode: string | null;
  techniques: string[];
};

export type RemoteCapabilities = {
  schemaVersion: number;
  generatedAt: string;
  documentationReviewedAt: string;
  checkers: CapabilitiesChecker[];
  turnstile: TurnstileCapabilities;
  consent: {
    policyVersion: string;
    providers: RemoteProviderDefinition[];
  };
};

export type RemoteStartedEvent = {
  type: "started";
  version: 1;
  sequence: number;
  scanId: string;
};

export type RemoteCheckResultEvent = {
  type: "check_result";
  version: 1;
  sequence: number;
  scanId: string;
  result: CheckResult;
};

export type RemoteCompleteEvent = {
  type: "complete";
  version: 1;
  sequence: number;
  scanId: string;
};

export type RemoteEvent = RemoteStartedEvent | RemoteCheckResultEvent | RemoteCompleteEvent;

export type RemoteFinding = Finding;
