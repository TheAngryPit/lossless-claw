import { Type } from "@sinclair/typebox";
import { isRecallAgentId, resolveSessionAgentId } from "../agent-identity.js";
import type { ConversationScopePolicy } from "../db/config.js";
import type { LcmContextEngine } from "../engine.js";
import {
  getRuntimeExpansionAuthManager,
  resolveDelegatedExpansionGrantId,
} from "../expansion-auth.js";
import { isIsolatedCronSessionKey } from "../session-patterns.js";
import type { LcmDependencies } from "../types.js";
import { resolveSessionPrincipal } from "../session-principal.js";

export type LcmConversationScope = {
  conversationId?: number;
  conversationIds?: number[];
  allConversations: boolean;
  delegated: boolean;
  archiveAgentId?: string;
  error?: string;
};

export const lcmArchiveAgentIdParam = Type.Optional(Type.String({
  description: "Select only the named agent's imported Hermes archive. Requires an operator grant in agent recall mode. Omit for normal recall.",
}));

type ScopeInput = {
  lcm: LcmContextEngine;
  params: Record<string, unknown>;
  sessionId?: string;
  sessionKey?: string;
  deps?: Pick<LcmDependencies, "isSubagentSessionKey" | "log"> & Partial<Pick<LcmDependencies, "config">>;
};

type ConversationScopeStore = ReturnType<LcmContextEngine["getConversationStore"]> & {
  getConversationForSession?: (input: {
    sessionId?: string;
    sessionKey?: string;
  }) => Promise<{ conversationId: number } | null>;
  getConversationBySessionKey?: (sessionKey: string) => Promise<{ conversationId: number } | null>;
  getConversationFamilyIds?: (input: {
    conversationId?: number;
    sessionId?: string;
    sessionKey?: string;
  }) => Promise<number[]>;
};

async function lookupConversationForSession(input: {
  lcm: LcmContextEngine;
  sessionId?: string;
  sessionKey?: string;
}): Promise<{ conversationId: number; sessionKey?: string | null } | null> {
  const store = input.lcm.getConversationStore() as ConversationScopeStore;

  if (typeof store.getConversationForSession === "function") {
    return store.getConversationForSession({
      sessionId: input.sessionId,
      sessionKey: input.sessionKey,
    });
  }

  const normalizedSessionKey = input.sessionKey?.trim();
  if (normalizedSessionKey && typeof store.getConversationBySessionKey === "function") {
    const byKey = await store.getConversationBySessionKey(normalizedSessionKey);
    if (byKey) {
      return byKey;
    }
  }

  const normalizedSessionId = input.sessionId?.trim();
  if (!normalizedSessionId) {
    return null;
  }

  return store.getConversationBySessionId(normalizedSessionId);
}

/**
 * Parse an ISO-8601 timestamp tool parameter into a Date.
 *
 * Throws when the value is not a parseable timestamp string.
 */
export function parseIsoTimestampParam(
  params: Record<string, unknown>,
  key: string,
): Date | undefined {
  const raw = params[key];
  if (typeof raw !== "string") {
    return undefined;
  }
  const value = raw.trim();
  if (!value) {
    return undefined;
  }
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    throw new Error(`${key} must be a valid ISO timestamp.`);
  }
  return parsed;
}

/**
 * Resolve LCM conversation scope for tool calls.
 *
 * Priority:
 * 1. Explicit conversationId parameter
 * 2. allConversations=true (cross-conversation mode)
 * 3. Current session's LCM conversation
 */
export async function resolveLcmConversationScope(input: ScopeInput): Promise<LcmConversationScope> {
  const policy = input.deps?.config?.conversationScopePolicy;
  const rawArchive = input.params.archiveAgentId;
  // Strict tool adapters may materialize an omitted optional argument.
  const archiveAgentId = rawArchive == null || rawArchive === "" ? undefined : rawArchive;
  if (policy?.mode === "agent") return resolveAgentConversationScope(input, policy, archiveAgentId);
  if (archiveAgentId !== undefined) {
    return { allConversations: false, delegated: false, error: "Archive recall requires agent scope mode." };
  }
  const scope = await resolveBaseLcmConversationScope(input);
  // Preserve the original principal-policy delegation semantics.
  if (scope.error || scope.delegated) return scope;
  if (!policy || policy.mode === "unrestricted") return scope;
  const sessionKey = input.sessionKey?.trim();
  const principal = resolveSessionPrincipal(sessionKey);
  const denied = (error: string): LcmConversationScope => ({
    allConversations: false, delegated: false, error,
  });
  if (!principal) return denied("LCM principal scope requires an agent-scoped host session key.");
  if (policy.unrestrictedAgents.includes(principal.split(":")[1]!)) return scope;
  const allowedIds = await input.lcm.getConversationStore().getConversationIdsForPrincipal(sessionKey!);
  if (allowedIds.length === 0) return denied("No conversations are available in this principal scope.");
  if (scope.allConversations) {
    // Retain cross-conversation routing, with a mandatory bounded owner set.
    return { ...scope, conversationIds: allowedIds };
  }
  const requestedIds = scope.conversationIds ?? (scope.conversationId != null ? [scope.conversationId] : []);
  if (requestedIds.length === 0) {
    return denied("No LCM conversation found in this principal scope. Set allConversations=true to search permitted conversations.");
  }
  if (requestedIds.some((id) => !allowedIds.includes(id))) {
    return denied("Conversation is outside this principal scope.");
  }
  return scope;
}

async function resolveAgentConversationScope(
  input: ScopeInput,
  policy: ConversationScopePolicy,
  requestedArchive: unknown,
): Promise<LcmConversationScope> {
  const sessionKey = input.sessionKey?.trim();
  const caller = resolveSessionAgentId(sessionKey);
  if (!caller || !sessionKey) {
    return { allConversations: false, delegated: false, error: "LCM agent scope requires a valid host session key." };
  }
  const delegated = input.deps?.isSubagentSessionKey(sessionKey) === true;
  const deny = (error: string): LcmConversationScope => ({ allConversations: false, delegated, error });
  const mayReadArchive = (owner: string) => owner === caller || policy.archiveAccess?.some(
    (grant) => grant.readerAgentId === caller && grant.archiveAgentId === owner,
  );
  const store = input.lcm.getConversationStore();

  if (requestedArchive !== undefined) {
    if (delegated || !isRecallAgentId(requestedArchive) || !mayReadArchive(requestedArchive)) {
      return deny("Archive is outside the permitted recall scope.");
    }
    const ids = await store.getConversationIdsForAgent(requestedArchive, true);
    const id = getRequestedConversationId(input.params);
    if (id !== undefined) {
      return ids.includes(id)
        ? { conversationId: id, conversationIds: [id], allConversations: false, delegated, archiveAgentId: requestedArchive }
        : deny("Conversation is outside this archive scope.");
    }
    return ids.length > 0
      ? { conversationIds: ids, allConversations: true, delegated, archiveAgentId: requestedArchive }
      : deny("No conversations are available in this archive scope.");
  }

  const scope = await resolveBaseLcmConversationScope(input);
  if (scope.error) return scope;
  let inheritedArchive: string | undefined;
  if (scope.delegated) {
    const grantId = resolveDelegatedExpansionGrantId(sessionKey);
    const grant = grantId && getRuntimeExpansionAuthManager().getGrant(grantId);
    if (!grant) return deny("Delegated LCM retrieval requires a valid grant.");
    inheritedArchive = grant.archiveAgentId;
    if (inheritedArchive !== undefined && (
      resolveSessionAgentId(grant.issuerSessionId) !== caller || !mayReadArchive(inheritedArchive)
    )) {
      return deny("Archive is outside the permitted delegated recall scope.");
    }
  }
  const allowed = new Set(await store.getConversationIdsForAgent(inheritedArchive ?? caller, inheritedArchive !== undefined));
  if (scope.allConversations) {
    return allowed.size > 0
      ? { ...scope, conversationIds: [...allowed] }
      : deny("No conversations are available in this agent scope.");
  }
  const ids = getLcmConversationIds(scope)?.filter((id) => allowed.has(id)) ?? [];
  if (ids.length === 0 || (scope.conversationId !== undefined && !allowed.has(scope.conversationId))) {
    return deny("No permitted conversation found in this agent scope. Use allConversations=true for agent-wide search.");
  }
  return {
    ...scope,
    // Archive grants cannot inherit the general child-session exception.
    conversationIds: ids,
    conversationId: scope.conversationId ?? (ids.length === 1 ? ids[0] : undefined),
    ...(inheritedArchive !== undefined ? { archiveAgentId: inheritedArchive } : {}),
  };
}

export function getLcmConversationIds(scope: LcmConversationScope): number[] | undefined {
  return scope.conversationIds ?? (scope.conversationId != null ? [scope.conversationId] : undefined);
}

function getRequestedConversationId(params: Record<string, unknown>): number | undefined {
  // Strict tool schemas can send 0 for an absent optional argument.
  const value = typeof params.conversationId === "number" ? Math.trunc(params.conversationId) : 0;
  return Number.isFinite(value) && value > 0 ? value : undefined;
}

async function resolveBaseLcmConversationScope(input: {
  lcm: LcmContextEngine;
  params: Record<string, unknown>;
  sessionId?: string;
  sessionKey?: string;
  deps?: Pick<LcmDependencies, "isSubagentSessionKey" | "log">;
}): Promise<LcmConversationScope> {
  const { lcm, params } = input;
  const explicitSessionKey = input.sessionKey?.trim();
  const normalizedInputSessionId = input.sessionId?.trim();
  const sessionIdAsSessionKey =
    !explicitSessionKey
    && normalizedInputSessionId
    && input.deps?.isSubagentSessionKey(normalizedInputSessionId)
      ? normalizedInputSessionId
      : undefined;
  const normalizedSessionKey = explicitSessionKey || sessionIdAsSessionKey;
  const isDelegatedSession =
    Boolean(normalizedSessionKey) && Boolean(input.deps?.isSubagentSessionKey(normalizedSessionKey!));
  const isolateCurrentSessionFamily = isIsolatedCronSessionKey(normalizedSessionKey);
  let allowedConversationIds: number[] = [];

  const explicitConversationId = getRequestedConversationId(params);

  if (isDelegatedSession) {
    const delegatedGrantId = resolveDelegatedExpansionGrantId(normalizedSessionKey!);
    const authManager = getRuntimeExpansionAuthManager();
    const delegatedGrant =
      delegatedGrantId != null
        ? authManager.getGrant(delegatedGrantId)
        : null;
    if (!delegatedGrant) {
      if (delegatedGrantId) {
        const validation = authManager.validateExpansion(delegatedGrantId, {
          conversationId: explicitConversationId ?? 0,
          summaryIds: [],
          depth: 1,
          tokenCap: 1,
        });
        return {
          allConversations: false,
          delegated: true,
          error: `Expansion authorization failed: ${validation.reason ?? "Grant is unavailable"}`,
        };
      }
      return {
        allConversations: false,
        delegated: true,
        error:
          "Delegated LCM retrieval requires a valid grant. This sub-agent session has no propagated expansion grant.",
      };
    }

    allowedConversationIds = Array.from(
      new Set(
        delegatedGrant.allowedConversationIds
          .map((conversationId) => Math.trunc(conversationId))
          .filter((conversationId) => Number.isInteger(conversationId)),
      ),
    );
    if (allowedConversationIds.length === 0) {
      return {
        allConversations: false,
        delegated: true,
        error: "Delegated LCM retrieval grant has no allowed conversation scope.",
      };
    }

    // A delegated session may create its own active LCM conversation while
    // processing the delegated task. Large tool outputs written into that
    // conversation must remain retrievable by the same session, even when the
    // propagated grant only names the parent/source conversation.
    // Scope expansion requires the exact child key, without runtime-ID fallback.
    const delegatedSessionConversation = await lcm.getConversationStore()
      .getConversationBySessionKey(normalizedSessionKey!);
    if (
      delegatedSessionConversation?.active === true
      && !allowedConversationIds.includes(delegatedSessionConversation.conversationId)
    ) {
      allowedConversationIds.push(delegatedSessionConversation.conversationId);
    }

    if (explicitConversationId != null) {
      if (!allowedConversationIds.includes(explicitConversationId)) {
        return {
          allConversations: false,
          delegated: true,
          error: `Conversation ${explicitConversationId} is outside delegated conversation scope.`,
        };
      }
      return {
        conversationId: explicitConversationId,
        conversationIds: [explicitConversationId],
        allConversations: false,
        delegated: true,
      };
    }

    if (params.allConversations === true) {
      return {
        conversationId: allowedConversationIds.length === 1 ? allowedConversationIds[0] : undefined,
        conversationIds: allowedConversationIds,
        allConversations: false,
        delegated: true,
      };
    }
  }

  if (explicitConversationId != null) {
    return {
      conversationId: explicitConversationId,
      conversationIds: [explicitConversationId],
      allConversations: false,
      delegated: false,
    };
  }

  if (params.allConversations === true) {
    return {
      conversationId: undefined,
      conversationIds: undefined,
      allConversations: true,
      delegated: false,
    };
  }

  if (normalizedSessionKey) {
    const store = lcm.getConversationStore();
    const bySessionKey = await store.getConversationBySessionKey(normalizedSessionKey);
    if (bySessionKey) {
      const byRuntimeSession =
        !isDelegatedSession && normalizedInputSessionId && !sessionIdAsSessionKey
          ? await store.getConversationBySessionId(normalizedInputSessionId)
          : null;
      const runtimeSessionKey = byRuntimeSession?.sessionKey?.trim();
      const runtimeSessionOverridesStaleKey =
        byRuntimeSession?.active === true
        // A reused runtime ID must not override a different stable session identity.
        && (!runtimeSessionKey || runtimeSessionKey === normalizedSessionKey)
        && byRuntimeSession.conversationId !== bySessionKey.conversationId;
      const conversation = runtimeSessionOverridesStaleKey ? byRuntimeSession : bySessionKey;
      const conversationSessionKey = conversation.sessionKey?.trim();
      if (runtimeSessionOverridesStaleKey) {
        input.deps?.log.warn(
          `[lcm] recall scope: active runtime session overrides stale tool session key requestedSessionKey=${normalizedSessionKey} resolvedConversation=${bySessionKey.conversationId} resolvedSessionKey=${bySessionKey.sessionKey ?? ""} resolvedActive=${bySessionKey.active} runtimeSessionId=${normalizedInputSessionId} alternativeConversation=${byRuntimeSession.conversationId} alternativeSessionKey=${byRuntimeSession.sessionKey ?? ""} alternativeActive=${byRuntimeSession.active}`,
        );
      }
      if (isDelegatedSession && !allowedConversationIds.includes(bySessionKey.conversationId)) {
        return {
          allConversations: false,
          delegated: true,
          error: `Conversation ${bySessionKey.conversationId} is outside delegated conversation scope.`,
        };
      }
      const isolateResolvedSessionFamily = isIsolatedCronSessionKey(conversationSessionKey);
      const familyIds = isolateResolvedSessionFamily
        ? [conversation.conversationId]
        : typeof (lcm.getConversationStore() as ConversationScopeStore).getConversationFamilyIds === "function"
          ? await (lcm.getConversationStore() as ConversationScopeStore).getConversationFamilyIds({
              conversationId: conversation.conversationId,
              sessionId: runtimeSessionOverridesStaleKey ? normalizedInputSessionId : undefined,
              sessionKey: conversationSessionKey,
            })
          : [conversation.conversationId];
      const scopedFamilyIds = familyIds.length > 0 ? familyIds : [conversation.conversationId];
      const conversationIds = isDelegatedSession
        ? scopedFamilyIds.filter((conversationId) => allowedConversationIds.includes(conversationId))
        : scopedFamilyIds;
      return {
        conversationId: conversation.conversationId,
        conversationIds: conversationIds.length > 0 ? conversationIds : [conversation.conversationId],
        allConversations: false,
        delegated: isDelegatedSession,
      };
    }
  }

  const normalizedSessionId = sessionIdAsSessionKey ? undefined : normalizedInputSessionId;
  if (!normalizedSessionId && !input.sessionKey?.trim()) {
    return {
      conversationId:
        isDelegatedSession && allowedConversationIds.length === 1
          ? allowedConversationIds[0]
          : undefined,
      conversationIds: isDelegatedSession ? allowedConversationIds : undefined,
      allConversations: false,
      delegated: isDelegatedSession,
    };
  }

  const conversation = await lookupConversationForSession({
    lcm,
    sessionId: normalizedSessionId,
    sessionKey: input.sessionKey,
  });
  const conversationSessionKey = conversation?.sessionKey?.trim();
  if (
    !conversation
    || (normalizedSessionKey && conversationSessionKey && conversationSessionKey !== normalizedSessionKey)
  ) {
    return {
      conversationId:
        isDelegatedSession && allowedConversationIds.length === 1
          ? allowedConversationIds[0]
          : undefined,
      conversationIds: isDelegatedSession ? allowedConversationIds : undefined,
      allConversations: false,
      delegated: isDelegatedSession,
    };
  }

  const store = lcm.getConversationStore() as ConversationScopeStore;
  const familyIds = isolateCurrentSessionFamily
    ? [conversation.conversationId]
    : typeof store.getConversationFamilyIds === "function"
      ? await store.getConversationFamilyIds({
          conversationId: conversation.conversationId,
          sessionId: normalizedSessionId,
          sessionKey: input.sessionKey,
        })
      : [conversation.conversationId];

  const scopedFamilyIds = familyIds.length > 0 ? familyIds : [conversation.conversationId];
  const conversationIds = isDelegatedSession
    ? scopedFamilyIds.filter((conversationId) => allowedConversationIds.includes(conversationId))
    : scopedFamilyIds;
  if (isDelegatedSession && !allowedConversationIds.includes(conversation.conversationId)) {
    return {
      allConversations: false,
      delegated: true,
      error: `Conversation ${conversation.conversationId} is outside delegated conversation scope.`,
    };
  }

  return {
    conversationId: conversation.conversationId,
    conversationIds: conversationIds.length > 0 ? conversationIds : [conversation.conversationId],
    allConversations: false,
    delegated: isDelegatedSession,
  };
}
