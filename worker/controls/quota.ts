import { DurableObject } from "cloudflare:workers";
import type { Env } from "../env";

const RETENTION_DAYS = 7;
const DAY_MS = 86_400_000;

export type QuotaReservation = {
  ok: boolean;
  used: number;
  remaining: number;
  resetAt: string;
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
 * One small Durable Object per provider. Counts only: no image hashes, bytes,
 * URLs or results are ever stored here. Old daily counters are removed after
 * seven days.
 */
export class ProviderQuota extends DurableObject<Env> {
  async reserve(providerId: string, dailyQuota: number): Promise<QuotaReservation> {
    const now = new Date();
    const key = `quota:${providerId}:${dayKey(now)}`;
    const used = (await this.ctx.storage.get<number>(key)) ?? 0;

    await this.#cleanup(providerId, now);

    if (!Number.isInteger(dailyQuota) || dailyQuota <= 0 || used >= dailyQuota) {
      return { ok: false, used, remaining: 0, resetAt: nextReset(now) };
    }

    const next = used + 1;
    await this.ctx.storage.put(key, next);
    return { ok: true, used: next, remaining: dailyQuota - next, resetAt: nextReset(now) };
  }

  async #cleanup(providerId: string, now: Date): Promise<void> {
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
}
