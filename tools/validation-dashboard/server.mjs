#!/usr/bin/env node
/**
 * Local-only developer/QA Validation Dashboard HTTP + SSE server.
 *
 * - Strictly binds to loopback (`127.0.0.1` by default; refuses non-loopback hosts).
 * - Zero external npm dependencies (native Node `http`, `child_process`, `fs`).
 * - Strict CSP (no external origins, no inline scripts), `Cache-Control: no-store`.
 * - Reads/writes only `.cache/validation-results/` and spawns `scripts/run-validation-suite.mjs`
 *   with a single-run concurrency lock.
 */
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const DASHBOARD_DIR = resolve(fileURLToPath(new URL("./", import.meta.url)));
const ROOT = resolve(DASHBOARD_DIR, "..", "..");
const RESULTS_DIR = join(ROOT, ".cache", "validation-results");
const HISTORY_DIR = join(RESULTS_DIR, "history");
const RUNNER_SCRIPT = join(ROOT, "scripts", "run-validation-suite.mjs");

const ALLOWED_LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);

function parseCliArgs() {
  const argv = process.argv.slice(2);
  let port = Number(process.env.VALIDATION_DASHBOARD_PORT || 4177);
  let host = process.env.VALIDATION_DASHBOARD_HOST || "127.0.0.1";

  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === "--port" && argv[i + 1]) {
      port = Number(argv[i + 1]);
      i += 1;
    } else if (argv[i]?.startsWith("--port=")) {
      port = Number(argv[i].slice("--port=".length));
    } else if (argv[i] === "--host" && argv[i + 1]) {
      host = argv[i + 1];
      i += 1;
    } else if (argv[i]?.startsWith("--host=")) {
      host = argv[i].slice("--host=".length);
    }
  }

  if (!ALLOWED_LOOPBACK_HOSTS.has(host)) {
    console.error(
      `Refusing to bind validation dashboard to non-loopback host "${host}". Use 127.0.0.1.`,
    );
    process.exit(2);
  }
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    console.error(`Invalid port: ${port}`);
    process.exit(2);
  }
  return { host, port };
}

const SECURITY_HEADERS = {
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
  "Content-Security-Policy":
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
};

const STATIC_ALLOWLIST = new Map([
  ["/", { file: "index.html", contentType: "text/html; charset=utf-8" }],
  ["/index.html", { file: "index.html", contentType: "text/html; charset=utf-8" }],
  ["/app.js", { file: "app.js", contentType: "application/javascript; charset=utf-8" }],
  ["/styles.css", { file: "styles.css", contentType: "text/css; charset=utf-8" }],
]);

const sseClients = new Set();

const runState = {
  running: false,
  mode: null,
  runId: null,
  startedAt: null,
  finishedAt: null,
  lastExitCode: null,
  currentStep: null,
  steps: {},
  logs: [],
};

let activeChild = null;

function pushLog(stream, line) {
  const entry = {
    ts: new Date().toISOString(),
    stream,
    line,
  };
  runState.logs.push(entry);
  if (runState.logs.length > 400) {
    runState.logs.splice(0, runState.logs.length - 400);
  }
  broadcastSse("log", entry);
}

function broadcastSse(event, data) {
  const payload = `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
  for (const res of sseClients) {
    try {
      res.write(payload);
    } catch {
      sseClients.delete(res);
    }
  }
}

async function readJsonSafe(filePath) {
  try {
    const raw = await readFile(filePath, "utf8");
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

async function readHistoryPoints() {
  if (!existsSync(HISTORY_DIR)) return [];
  const files = (await readdir(HISTORY_DIR))
    .filter((name) => name.endsWith(".json"))
    .sort()
    .slice(-50);
  const points = [];
  for (const file of files) {
    const item = await readJsonSafe(join(HISTORY_DIR, file));
    if (item && item.generatedAt) points.push(item);
  }
  return points;
}

function isLocalOrigin(req, expectedPort) {
  const origin = req.headers.origin;
  if (!origin) return true;
  try {
    const parsed = new URL(origin);
    const portMatch =
      parsed.port === String(expectedPort) || (parsed.port === "" && expectedPort === 80);
    return ALLOWED_LOOPBACK_HOSTS.has(parsed.hostname) && portMatch;
  } catch {
    return false;
  }
}

function readBoundedBody(req, maxBytes = 4096) {
  return new Promise((resolvePromise, rejectPromise) => {
    let total = 0;
    const chunks = [];
    req.on("data", (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        rejectPromise(new Error("Request body too large"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolvePromise(Buffer.concat(chunks).toString("utf8")));
    req.on("error", rejectPromise);
  });
}

function sendJson(res, statusCode, body) {
  const payload = JSON.stringify(body);
  res.writeHead(statusCode, {
    ...SECURITY_HEADERS,
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(payload),
  });
  res.end(payload);
}

function handleRunnerLine(stream, rawLine) {
  const line = rawLine.replace(/\r$/, "");
  if (!line.trim()) return;

  if (stream === "stdout" && line.startsWith("[suite] ")) {
    const rest = line.slice("[suite] ".length);
    const spaceIdx = rest.indexOf(" ");
    const eventName = spaceIdx > 0 ? rest.slice(0, spaceIdx) : rest;
    let data = {};
    if (spaceIdx > 0) {
      try {
        data = JSON.parse(rest.slice(spaceIdx + 1));
      } catch {
        data = {};
      }
    }
    if (eventName === "step:start" && data.step) {
      runState.currentStep = data.step;
      runState.steps[data.step] = { status: "running", label: data.label || data.step };
      broadcastSse("step", { step: data.step, status: "running", ...data });
    } else if (eventName === "step:done" && data.step) {
      runState.steps[data.step] = { ...data };
      broadcastSse("step", { step: data.step, ...data });
    }
  }
  pushLog(stream, line);
}

function startValidationRun(mode) {
  if (runState.running) {
    return { started: false, reason: "A validation run is already in progress." };
  }

  const runId = new Date().toISOString().replace(/[:.]/g, "-");
  runState.running = true;
  runState.mode = mode;
  runState.runId = runId;
  runState.startedAt = new Date().toISOString();
  runState.finishedAt = null;
  runState.lastExitCode = null;
  runState.currentStep = "initializing";
  runState.steps = {};
  runState.logs = [];

  broadcastSse("run_start", {
    runId,
    mode,
    startedAt: runState.startedAt,
  });

  const child = spawn(process.execPath, [RUNNER_SCRIPT, mode === "full" ? "--full" : "--quick"], {
    cwd: ROOT,
    stdio: ["ignore", "pipe", "pipe"],
  });
  activeChild = child;

  let stdoutBuf = "";
  let stderrBuf = "";

  child.stdout.on("data", (chunk) => {
    stdoutBuf += chunk.toString("utf8");
    const lines = stdoutBuf.split("\n");
    stdoutBuf = lines.pop() ?? "";
    for (const line of lines) handleRunnerLine("stdout", line);
  });

  child.stderr.on("data", (chunk) => {
    stderrBuf += chunk.toString("utf8");
    const lines = stderrBuf.split("\n");
    stderrBuf = lines.pop() ?? "";
    for (const line of lines) handleRunnerLine("stderr", line);
  });

  child.on("error", (err) => {
    pushLog("stderr", `Failed to spawn runner: ${err.message}`);
  });

  child.on("close", async (code) => {
    if (stdoutBuf.trim()) handleRunnerLine("stdout", stdoutBuf);
    if (stderrBuf.trim()) handleRunnerLine("stderr", stderrBuf);

    activeChild = null;
    runState.running = false;
    runState.currentStep = null;
    runState.finishedAt = new Date().toISOString();
    runState.lastExitCode = code ?? 1;

    const [latest, history] = await Promise.all([
      readJsonSafe(join(RESULTS_DIR, "latest.json")),
      readHistoryPoints(),
    ]);

    broadcastSse("run_complete", {
      runId,
      mode,
      exitCode: runState.lastExitCode,
      finishedAt: runState.finishedAt,
      latest,
      history,
    });
  });

  return { started: true, runId, mode };
}

const { host, port } = parseCliArgs();

const server = createServer(async (req, res) => {
  const url = new URL(req.url || "/", `http://${host}:${port}`);
  const pathname = url.pathname;

  if (req.method === "GET" && pathname === "/favicon.ico") {
    res.writeHead(204, SECURITY_HEADERS);
    res.end();
    return;
  }

  // Static dashboard assets
  if (req.method === "GET" && STATIC_ALLOWLIST.has(pathname)) {
    const entry = STATIC_ALLOWLIST.get(pathname);
    try {
      const content = await readFile(join(DASHBOARD_DIR, entry.file));
      res.writeHead(200, {
        ...SECURITY_HEADERS,
        "Content-Type": entry.contentType,
        "Content-Length": content.byteLength,
      });
      res.end(content);
    } catch {
      sendJson(res, 500, { ok: false, error: "Dashboard asset unavailable" });
    }
    return;
  }

  // API: latest aggregated snapshot + history index
  if (req.method === "GET" && pathname === "/api/latest") {
    const [latest, history] = await Promise.all([
      readJsonSafe(join(RESULTS_DIR, "latest.json")),
      readHistoryPoints(),
    ]);
    sendJson(res, 200, {
      latest,
      history,
      runState: {
        running: runState.running,
        mode: runState.mode,
        runId: runState.runId,
        startedAt: runState.startedAt,
        finishedAt: runState.finishedAt,
        lastExitCode: runState.lastExitCode,
        currentStep: runState.currentStep,
        steps: runState.steps,
      },
    });
    return;
  }

  // API: run-over-run history points
  if (req.method === "GET" && pathname === "/api/history") {
    const points = await readHistoryPoints();
    sendJson(res, 200, { points });
    return;
  }

  // API: live SSE progress stream
  if (req.method === "GET" && pathname === "/api/events") {
    res.writeHead(200, {
      ...SECURITY_HEADERS,
      "Content-Type": "text/event-stream; charset=utf-8",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
    });
    sseClients.add(res);
    res.write(
      `event: state\ndata: ${JSON.stringify({
        running: runState.running,
        mode: runState.mode,
        runId: runState.runId,
        startedAt: runState.startedAt,
        finishedAt: runState.finishedAt,
        lastExitCode: runState.lastExitCode,
        currentStep: runState.currentStep,
        steps: runState.steps,
        logs: runState.logs.slice(-120),
      })}\n\n`,
    );

    const keepalive = setInterval(() => {
      try {
        res.write(": keepalive\n\n");
      } catch {
        clearInterval(keepalive);
        sseClients.delete(res);
      }
    }, 15_000);

    req.on("close", () => {
      clearInterval(keepalive);
      sseClients.delete(res);
    });
    return;
  }

  // API: trigger validation suite run
  if (req.method === "POST" && pathname === "/api/run") {
    if (!isLocalOrigin(req, port)) {
      sendJson(res, 403, { ok: false, error: "Cross-origin requests are forbidden." });
      return;
    }
    let bodyText = "";
    try {
      bodyText = await readBoundedBody(req, 4096);
    } catch {
      sendJson(res, 413, { ok: false, error: "Request body too large." });
      return;
    }
    let parsed = {};
    if (bodyText.trim().length > 0) {
      try {
        parsed = JSON.parse(bodyText);
      } catch {
        sendJson(res, 400, { ok: false, error: "Invalid JSON body." });
        return;
      }
    }
    const mode = parsed.mode === "full" ? "full" : parsed.mode === "quick" ? "quick" : null;
    if (!mode) {
      sendJson(res, 400, { ok: false, error: 'Specify `{ "mode": "quick" | "full" }`.' });
      return;
    }

    const result = startValidationRun(mode);
    if (!result.started) {
      sendJson(res, 409, {
        ok: false,
        error: result.reason,
        runState: {
          running: runState.running,
          mode: runState.mode,
          runId: runState.runId,
        },
      });
      return;
    }

    sendJson(res, 202, { ok: true, runId: result.runId, mode: result.mode });
    return;
  }

  sendJson(res, 404, { ok: false, error: "Not found" });
});

function shutdown(signal) {
  if (activeChild) {
    activeChild.kill("SIGTERM");
    activeChild = null;
  }
  for (const res of sseClients) {
    try {
      res.end();
    } catch {
      // ignore
    }
  }
  sseClients.clear();
  server.close(() => {
    process.stdout.write(`Validation dashboard stopped (${signal}).\n`);
    process.exit(0);
  });
  setTimeout(() => process.exit(0), 2000).unref();
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));

server.listen(port, host, () => {
  process.stdout.write(
    `Slop Check Validation Dashboard (local QA only) listening on http://${host}:${port}\n`,
  );
  process.stdout.write(`Reading snapshots from ${RESULTS_DIR}\n`);
});
