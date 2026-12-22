import { useEffect, useRef, useState } from "react";
import { TURNSTILE_ACTION } from "../../shared/remote";

const TURNSTILE_SCRIPT_URL =
  "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";

type TurnstileRenderOptions = {
  sitekey: string;
  action: string;
  theme?: "auto" | "light" | "dark";
  callback: (token: string) => void;
  "expired-callback"?: () => void;
  "error-callback"?: () => void;
};

type TurnstileApi = {
  render: (container: HTMLElement, options: TurnstileRenderOptions) => string;
  reset: (widgetId?: string) => void;
  remove: (widgetId?: string) => void;
};

declare global {
  interface Window {
    turnstile?: TurnstileApi;
  }
}

let scriptPromise: Promise<TurnstileApi> | null = null;

function loadTurnstileScript(): Promise<TurnstileApi> {
  if (window.turnstile) return Promise.resolve(window.turnstile);
  if (scriptPromise) return scriptPromise;

  scriptPromise = new Promise<TurnstileApi>((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>(
      `script[src="${TURNSTILE_SCRIPT_URL}"]`,
    );
    const script = existing ?? document.createElement("script");
    const onLoad = () => {
      if (window.turnstile) {
        resolve(window.turnstile);
      } else {
        scriptPromise = null;
        reject(new Error("Turnstile API unavailable after script load."));
      }
    };
    const onError = () => {
      scriptPromise = null;
      reject(new Error("Could not load Cloudflare Turnstile."));
    };

    script.addEventListener("load", onLoad, { once: true });
    script.addEventListener("error", onError, { once: true });

    if (!existing) {
      script.src = TURNSTILE_SCRIPT_URL;
      script.async = true;
      script.defer = true;
      script.referrerPolicy = "no-referrer";
      document.head.appendChild(script);
    }
  });
  return scriptPromise;
}

type TurnstileWidgetProps = {
  siteKey: string;
  resetNonce: number;
  onToken: (token: string | null) => void;
};

/**
 * Lazily renders Cloudflare Turnstile ONLY after the user explicitly consents
 * to an optional remote provider check. Local-only scans never load this
 * component or contact Cloudflare's Turnstile origin.
 */
export function TurnstileWidget({ siteKey, resetNonce, onToken }: TurnstileWidgetProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const widgetIdRef = useRef<string | null>(null);
  const onTokenRef = useRef(onToken);
  const [status, setStatus] = useState<"loading" | "ready" | "expired" | "error">("loading");

  useEffect(() => {
    onTokenRef.current = onToken;
  }, [onToken]);

  useEffect(() => {
    let active = true;
    onTokenRef.current(null);

    void loadTurnstileScript()
      .then((api) => {
        if (!active || !containerRef.current) return;
        setStatus("ready");
        widgetIdRef.current = api.render(containerRef.current, {
          sitekey: siteKey,
          action: TURNSTILE_ACTION,
          theme: "auto",
          callback: (token) => {
            if (!active) return;
            setStatus("ready");
            onTokenRef.current(token);
          },
          "expired-callback": () => {
            if (!active) return;
            setStatus("expired");
            onTokenRef.current(null);
          },
          "error-callback": () => {
            if (!active) return;
            setStatus("error");
            onTokenRef.current(null);
          },
        });
      })
      .catch(() => {
        if (!active) return;
        setStatus("error");
        onTokenRef.current(null);
      });

    return () => {
      active = false;
      onTokenRef.current(null);
      if (widgetIdRef.current !== null && window.turnstile) {
        try {
          window.turnstile.remove(widgetIdRef.current);
        } catch {
          // Ignore teardown errors if the DOM node was already removed.
        }
        widgetIdRef.current = null;
      }
    };
  }, [siteKey, resetNonce]);

  return (
    <div className="turnstile-gate" data-testid="turnstile-gate">
      <div ref={containerRef} />
      {status === "loading" ? (
        <p className="turnstile-note" role="status">
          Loading verification check…
        </p>
      ) : null}
      {status === "expired" ? (
        <p className="turnstile-note" role="status">
          Verification expired. Please complete the check again before sending.
        </p>
      ) : null}
      {status === "error" ? (
        <p className="turnstile-note" role="alert">
          Verification could not load. Your local findings are unaffected.
        </p>
      ) : null}
    </div>
  );
}
