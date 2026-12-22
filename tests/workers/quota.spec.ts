import { env } from "cloudflare:test";
import { describe, expect, it } from "vite-plus/test";

type QuotaReservation = {
  ok: boolean;
  used: number;
  remaining: number;
  resetAt: string;
};

type ReplayClaim = {
  ok: boolean;
  replayed: boolean;
  expiresAt: string | null;
};

type QuotaStub = {
  reserve(providerId: string, dailyQuota: number): Promise<QuotaReservation>;
  claimReplayId(replayId: string, ttlMs?: number): Promise<ReplayClaim>;
};

function quotaStub(name: string): QuotaStub {
  const namespace = (
    env as unknown as {
      QUOTA: { idFromName(value: string): unknown; get(id: unknown): unknown };
    }
  ).QUOTA;
  return namespace.get(namespace.idFromName(name)) as QuotaStub;
}

describe("ProviderQuota", () => {
  it("reserves atomically up to the configured daily quota", async () => {
    const quota = quotaStub("atomic-provider");

    const first = await quota.reserve("atomic-provider", 2);
    expect(first).toMatchObject({ ok: true, used: 1, remaining: 1 });

    const second = await quota.reserve("atomic-provider", 2);
    expect(second).toMatchObject({ ok: true, used: 2, remaining: 0 });

    const third = await quota.reserve("atomic-provider", 2);
    expect(third.ok).toBe(false);
    expect(third.used).toBe(2);
    expect(third.resetAt).toMatch(/T00:00:00\.000Z$/);
  });

  it("treats a non-positive quota as disabled", async () => {
    const quota = quotaStub("disabled-provider");
    expect((await quota.reserve("disabled-provider", 0)).ok).toBe(false);
    expect((await quota.reserve("disabled-provider", -5)).ok).toBe(false);
  });

  it("claims hashed replay IDs atomically and rejects duplicates", async () => {
    const quota = quotaStub("replay-scope");
    const replayId = "a".repeat(64);
    const otherReplayId = "b".repeat(64);

    const first = await quota.claimReplayId(replayId, 60_000);
    expect(first.ok).toBe(true);
    expect(first.replayed).toBe(false);
    expect(first.expiresAt).not.toBeNull();

    const duplicate = await quota.claimReplayId(replayId, 60_000);
    expect(duplicate.ok).toBe(false);
    expect(duplicate.replayed).toBe(true);

    const distinct = await quota.claimReplayId(otherReplayId, 60_000);
    expect(distinct.ok).toBe(true);
    expect(distinct.replayed).toBe(false);
  });

  it("rejects non-digest replay IDs so arbitrary payloads are never stored", async () => {
    const quota = quotaStub("replay-validation");
    expect(await quota.claimReplayId("https://example.com/image.png")).toEqual({
      ok: false,
      replayed: false,
      expiresAt: null,
    });
    expect(await quota.claimReplayId("short")).toEqual({
      ok: false,
      replayed: false,
      expiresAt: null,
    });
  });
});
