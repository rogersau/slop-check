export type LaunchFileHandle = {
  kind?: "file" | "directory";
  getFile?: () => Promise<File>;
};

export type LaunchParams = {
  targetURL?: string;
  files?: ReadonlyArray<LaunchFileHandle>;
};

export type LaunchQueue = {
  setConsumer: (consumer: (launchParams: LaunchParams) => void | Promise<void>) => void;
};

export type LaunchQueueHost = {
  launchQueue?: LaunchQueue;
};

function defaultHost(): LaunchQueueHost | null {
  return typeof window !== "undefined" ? (window as unknown as LaunchQueueHost) : null;
}

export function isLaunchQueueSupported(host: LaunchQueueHost | null = defaultHost()): boolean {
  return typeof host?.launchQueue?.setConsumer === "function";
}

/**
 * Subscribes to files opened via the PWA File Handling API (`window.launchQueue`).
 * Files are read strictly in memory via `FileSystemFileHandle.getFile()` with their
 * exact original bytes preserved — never cached, stored, or uploaded.
 */
export function subscribeToLaunchedFiles(
  onFiles: (files: File[]) => void,
  host: LaunchQueueHost | null = defaultHost(),
): () => void {
  const queue = host?.launchQueue;
  if (!queue || typeof queue.setConsumer !== "function") {
    return () => undefined;
  }

  let active = true;

  try {
    queue.setConsumer((launchParams) => {
      if (!active) return;
      const handles = launchParams?.files;
      if (!handles || handles.length === 0) return;

      const fileHandles = Array.from(handles).filter(
        (handle): handle is LaunchFileHandle & { getFile: () => Promise<File> } =>
          handle !== null &&
          typeof handle === "object" &&
          (handle.kind === undefined || handle.kind === "file") &&
          typeof handle.getFile === "function",
      );
      if (fileHandles.length === 0) return;

      void Promise.allSettled(fileHandles.map((handle) => handle.getFile()))
        .then((settled) => {
          if (!active) return;
          const files: File[] = [];
          for (const entry of settled) {
            if (entry.status === "fulfilled" && entry.value instanceof File) {
              files.push(entry.value);
            }
          }
          if (files.length > 0) {
            onFiles(files);
          }
        })
        .catch(() => undefined);
    });
  } catch {
    return () => undefined;
  }

  return () => {
    active = false;
  };
}
