export const HERMES_ARCHIVE_CAUSE = "hermes-import";

/** Canonical OpenClaw agent ID: do not normalize an invalid identity into another owner. */
export function isRecallAgentId(value: unknown): value is string {
  return typeof value === "string" && /^[a-z0-9][a-z0-9_-]{0,63}$/.test(value);
}

/** Derive ownership from a host key or the same key persisted on a conversation. */
export function resolveSessionAgentId(sessionKey: string | null | undefined): string | undefined {
  const parts = sessionKey?.trim().split(":");
  if (!parts || parts.length < 3 || parts[0] !== "agent" || parts.slice(2).some((part) => !part)) {
    return undefined;
  }
  return isRecallAgentId(parts[1]) ? parts[1] : undefined;
}
