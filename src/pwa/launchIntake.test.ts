import { afterEach, describe, expect, it, vi } from "vite-plus/test";
import {
  isLaunchQueueSupported,
  subscribeToLaunchedFiles,
  type LaunchParams,
  type LaunchQueueHost,
} from "./launchIntake";

async function flushMicrotasks(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  await new Promise((resolve) => setTimeout(resolve, 0));
}

describe("launchIntake", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns a safe no-op unsubscribe when launchQueue is unavailable", () => {
    expect(isLaunchQueueSupported(null)).toBe(false);
    expect(isLaunchQueueSupported({})).toBe(false);

    const onFiles = vi.fn();
    const unsubscribe = subscribeToLaunchedFiles(onFiles, {});
    expect(typeof unsubscribe).toBe("function");
    expect(() => unsubscribe()).not.toThrow();
    expect(onFiles).not.toHaveBeenCalled();
  });

  it("delivers launched files in memory with exact original bytes preserved", async () => {
    let registeredConsumer: ((params: LaunchParams) => void | Promise<void>) | null = null;
    const host: LaunchQueueHost = {
      launchQueue: {
        setConsumer(consumer) {
          registeredConsumer = consumer;
        },
      },
    };

    expect(isLaunchQueueSupported(host)).toBe(true);

    const rawBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x42]);
    const launchedFile = new File([rawBytes], "photo.png", { type: "image/png" });
    const received: File[][] = [];

    const unsubscribe = subscribeToLaunchedFiles((files) => {
      received.push(files);
    }, host);

    expect(registeredConsumer).not.toBeNull();
    await registeredConsumer!({
      targetURL: "/",
      files: [{ kind: "file", getFile: async () => launchedFile }],
    });
    await flushMicrotasks();

    expect(received).toHaveLength(1);
    expect(received[0]).toHaveLength(1);
    expect(received[0]?.[0]).toBe(launchedFile);
    expect(new Uint8Array(await received[0]![0]!.arrayBuffer())).toEqual(rawBytes);

    unsubscribe();
  });

  it("skips directory handles and rejected file reads while keeping valid files", async () => {
    let registeredConsumer: ((params: LaunchParams) => void | Promise<void>) | null = null;
    const host: LaunchQueueHost = {
      launchQueue: {
        setConsumer(consumer) {
          registeredConsumer = consumer;
        },
      },
    };

    const goodFile = new File([new Uint8Array([1, 2, 3])], "good.jpg", { type: "image/jpeg" });
    const onFiles = vi.fn();

    subscribeToLaunchedFiles(onFiles, host);
    await registeredConsumer!({
      files: [
        { kind: "directory", getFile: async () => goodFile },
        {
          kind: "file",
          getFile: async () => {
            throw new DOMException("Permission denied", "NotAllowedError");
          },
        },
        { kind: "file", getFile: async () => goodFile },
      ],
    });
    await flushMicrotasks();

    expect(onFiles).toHaveBeenCalledTimes(1);
    expect(onFiles).toHaveBeenCalledWith([goodFile]);
  });

  it("does not invoke onFiles after unsubscribe, including for in-flight reads", async () => {
    let registeredConsumer: ((params: LaunchParams) => void | Promise<void>) | null = null;
    const host: LaunchQueueHost = {
      launchQueue: {
        setConsumer(consumer) {
          registeredConsumer = consumer;
        },
      },
    };

    let resolveFile!: (file: File) => void;
    const pendingFile = new Promise<File>((resolve) => {
      resolveFile = resolve;
    });
    const onFiles = vi.fn();
    const unsubscribe = subscribeToLaunchedFiles(onFiles, host);

    void registeredConsumer!({
      files: [{ kind: "file", getFile: () => pendingFile }],
    });

    unsubscribe();
    resolveFile(new File([new Uint8Array([9])], "late.png", { type: "image/png" }));
    await flushMicrotasks();

    // Subsequent launches after unsubscribe are also ignored.
    await registeredConsumer!({
      files: [
        {
          kind: "file",
          getFile: async () => new File([new Uint8Array([8])], "after.png", { type: "image/png" }),
        },
      ],
    });
    await flushMicrotasks();

    expect(onFiles).not.toHaveBeenCalled();
  });

  it("reads default global window.launchQueue when available", async () => {
    let registeredConsumer: ((params: LaunchParams) => void | Promise<void>) | null = null;
    vi.stubGlobal("window", {
      launchQueue: {
        setConsumer(consumer: (params: LaunchParams) => void | Promise<void>) {
          registeredConsumer = consumer;
        },
      },
    });

    expect(isLaunchQueueSupported()).toBe(true);
    const file = new File([new Uint8Array([7, 8])], "window.webp", { type: "image/webp" });
    const onFiles = vi.fn();
    const unsubscribe = subscribeToLaunchedFiles(onFiles);

    await registeredConsumer!({ files: [{ getFile: async () => file }] });
    await flushMicrotasks();

    expect(onFiles).toHaveBeenCalledWith([file]);
    unsubscribe();
  });

  it("ignores empty launches and catches synchronous setConsumer failures", async () => {
    let registeredConsumer: ((params: LaunchParams) => void | Promise<void>) | null = null;
    const onFiles = vi.fn();

    subscribeToLaunchedFiles(onFiles, {
      launchQueue: {
        setConsumer(consumer) {
          registeredConsumer = consumer;
        },
      },
    });
    await registeredConsumer!({ files: [] });
    await registeredConsumer!({});
    await flushMicrotasks();
    expect(onFiles).not.toHaveBeenCalled();

    const throwingHost: LaunchQueueHost = {
      launchQueue: {
        setConsumer() {
          throw new Error("launchQueue unavailable");
        },
      },
    };
    const unsubscribe = subscribeToLaunchedFiles(onFiles, throwingHost);
    expect(() => unsubscribe()).not.toThrow();
  });
});
