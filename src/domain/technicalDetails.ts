export const MAX_TECHNICAL_BYTES = 256 * 1024;
const MAX_DEPTH = 128;
const OMIT = Symbol("omit");

type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

/** Bounds traversal and allocation before JSON.stringify; the original evidence is never changed. */
export function formatTechnicalDetails(
  input: unknown,
  maxBytes = MAX_TECHNICAL_BYTES,
): { text: string; truncated: boolean } {
  const limit = Number.isFinite(maxBytes)
    ? Math.max(64, Math.min(MAX_TECHNICAL_BYTES, maxBytes))
    : MAX_TECHNICAL_BYTES;
  let remaining = limit;
  let truncated = false;
  const ancestors = new WeakSet<object>();

  function spend(bytes: number): boolean {
    if (bytes > remaining) {
      truncated = true;
      return false;
    }
    remaining -= bytes;
    return true;
  }

  function visit(value: unknown, depth: number): JsonValue | typeof OMIT {
    // Reserve punctuation and both opening/closing indentation. Six bytes per
    // UTF-16 code unit bounds JSON escaping, including control characters.
    if (!spend(4 * depth + 16)) return OMIT;
    if (
      depth >= MAX_DEPTH ||
      (typeof value === "object" && value !== null && ancestors.has(value))
    ) {
      truncated = true;
      value = depth >= MAX_DEPTH ? "[Depth limit reached]" : "[Circular reference omitted]";
    }
    if (typeof value === "string") {
      const suffix = "… [string shortened]";
      const capacity = Math.min(8192, Math.floor((remaining - 2) / 6));
      if (capacity < 0) {
        truncated = true;
        return OMIT;
      }
      let text = value;
      if (text.length > capacity) {
        truncated = true;
        if (capacity < suffix.length) return OMIT;
        text = text.slice(0, capacity - suffix.length) + suffix;
      }
      if (!spend(text.length * 6 + 2)) return OMIT;
      return text;
    }
    if (value === null || typeof value === "boolean" || typeof value === "number") {
      if (!spend(26)) return OMIT;
      return typeof value === "number" && !Number.isFinite(value) ? null : value;
    }
    if (typeof value !== "object") {
      truncated = true;
      return null;
    }

    ancestors.add(value);
    if (Array.isArray(value)) {
      const result: JsonValue[] = [];
      for (let index = 0; index < value.length; index += 1) {
        const descriptor = Object.getOwnPropertyDescriptor(value, String(index));
        if (descriptor && !Object.hasOwn(descriptor, "value")) truncated = true;
        const child = visit(descriptor?.value ?? null, depth + 1);
        if (child === OMIT) break;
        result.push(child);
      }
      ancestors.delete(value);
      return result;
    }
    const result: { [key: string]: JsonValue } = Object.create(null) as {
      [key: string]: JsonValue;
    };
    for (const key in value) {
      if (!Object.hasOwn(value, key)) continue;
      const descriptor = Object.getOwnPropertyDescriptor(value, key);
      if (!descriptor || !Object.hasOwn(descriptor, "value")) {
        truncated = true;
        continue;
      }
      // Match JSON's ordinary omission rules without running source methods.
      if (
        descriptor.value === undefined ||
        typeof descriptor.value === "function" ||
        typeof descriptor.value === "symbol"
      )
        continue;
      if (!spend(key.length * 6 + 4)) break;
      const child = visit(descriptor.value, depth + 1);
      if (child === OMIT) break;
      result[key] = child;
    }
    ancestors.delete(value);
    return result;
  }

  const bounded = visit(input, 0);
  const text = JSON.stringify(bounded === OMIT ? null : bounded, null, 2);
  return { text, truncated };
}
