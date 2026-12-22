import { DurableObject } from "cloudflare:workers";
import type { Env } from "../env";

const RETENTION_DAYS = 7;
const DAY_MS = 86_400_000;
const DEFAULT_REPLAY_TTL_MS = 300_000;
const MIN_REPLAY_TTL_MS = 1_000;
const MAX_REPLAY_TTL_MS = 3_600_000;
const REPLAY_ID_PATTERN = /^[a-f0-9]{64}$/;
const MAX_REPLAY_CLEANUP_BATCH = 256;

export type QuotaReservation = {
  ok: boolean;
  used: number;
  remaining: number;
  resetAt: string;
};

export type ReplayClaim = {
  ok: boolean;
  replayed: boolean;
  expiresAt: string | null;
};

function dayKey(date: Date): string {
  return date.toISOString().slice(0, 10);
}

function nextReset(now: Date): string {
  return new Date(
    Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1),
  ).toISOString();
}

/**
 * One small Durable Object per provider / replay scope. Stores daily counters
 * and short-lived hashed replay IDs only: no image hashes, bytes, URLs or
 * results are ever stored here. Old daily counters are removed after seven
 * days and replay IDs expire after the Turnstile token window.
 */
export class ProviderQuota extends DurableObject<Env> {
  async reserve(providerId: string, dailyQuota: number): Promise<QuotaReservation> {
    const now = new Date();
    const key = `quota:${providerId}:${dayKey(now)}`;
    const used = (await this.ctx.storage.get<number>(key)) ?? 0;

    await this.#cleanupDaily(providerId, now);

    if (!Number.isInteger(dailyQuota) || dailyQuota <= 0 || used >= dailyQuota) {
      return { ok: false, used, remaining: 0, resetAt: nextReset(now) };
    }

    const next = used + 1;
    await this.ctx.storage.put(key, next);
    return { ok: true, used: next, remaining: dailyQuota - next, resetAt: nextReset(now) };
  }

  async claimReplayId(
    replayId: string,
    ttlMs: number = DEFAULT_REPLAY_TTL_MS,
  ): Promise<ReplayClaim> {
    if (!REPLAY_ID_PATTERN.test(replayId)) {
      return { ok: false, replayed: false, expiresAt: null };
    }

    const now = Date.now();
    const boundedTtl = Math.min(
      Math.max(Math.trunc(ttlMs), MIN_REPLAY_TTL_MS),
      MAX_REPLAY_TTL_MS,
    );
    const key = `replay:${replayId}`;
    const existing = await this.ctx.storage.get<number>(key);

    await this.#cleanupReplays(now);

    if (typeof existing === "number" && existing > now) {
      return { ok: false, replayed: true, expiresAt: new Date(existing).toISOString() };
    }

    const expiresAt = now + boundedTtl;
    await this.ctx.storage.put(key, expiresAt);
    return { ok: true, replayed: false, expiresAt: new Date(expiresAt).toISOString() };
  }

  async #cleanupDaily(providerId: string, now: Date): Promise<void> {
    const markerKey = `cleanup:${providerId}:${dayKey(now)}`;
    if (await this.ctx.storage.get(markerKey)) return;

    const cutoff = dayKey(new Date(now.getTime() - RETENTION_DAYS * DAY_MS));
    const entries = await this.ctx.storage.list<number>({ prefix: `quota:${providerId}:` });
    const stale: string[] = [];
    for (const key of entries.keys()) {
      const day = key.split(":").pop() ?? "";
      if (day < cutoff) stale.push(key);
    }
    if (stale.length > 0) await this.ctx.storage.delete(stale);
    await this.ctx.storage.put(markerKey, true);
  }

  async #cleanupReplays(now: number): Promise<void> {
    const entries = await this.ctx.storage.list<number>({
      prefix: "replay:",
      limit: MAX_REPLAY_CLEANUP_BATCH,
    });
    const expired: string[] = [];
    for (const [key, expiresAt] of entries) {
      if (typeof expiresAt !== "number" || expiresAt <= now) {
        expired.push(key);
      }
    }
    if (expired.length > 0) await this.ctx.storage.delete(expired);
  }
}
