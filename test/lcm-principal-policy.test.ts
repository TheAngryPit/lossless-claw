import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import manifest from "../openclaw.plugin.json" with { type: "json" };
import { HERMES_ARCHIVE_CAUSE, resolveSessionAgentId } from "../src/agent-identity.js";
import { resolveLcmConfig } from "../src/db/config.js";
import { getLcmDbFeatures } from "../src/db/features.js";
import { runLcmMigrations } from "../src/db/migration.js";
import type { LcmContextEngine } from "../src/engine.js";
import { createDelegatedExpansionGrant, resetDelegatedExpansionGrantsForTests } from "../src/expansion-auth.js";
import { RetrievalEngine } from "../src/retrieval.js";
import { resolveSessionPrincipal } from "../src/session-principal.js";
import { ConversationStore } from "../src/store/conversation-store.js";
import { SummaryStore } from "../src/store/summary-store.js";
import { createLcmDescribeTool } from "../src/tools/lcm-describe-tool.js";
import { createLcmExpandQueryTool } from "../src/tools/lcm-expand-query-tool.js";
import { createLcmExpandTool } from "../src/tools/lcm-expand-tool.js";
import { createLcmGrepTool } from "../src/tools/lcm-grep-tool.js";
import { getLcmConversationIds, resolveLcmConversationScope } from "../src/tools/lcm-conversation-scope.js";
import { resetExpansionDelegationGuardForTests } from "../src/tools/lcm-expansion-recursion-guard.js";
import type { LcmDependencies } from "../src/types.js";

const ownKey = "agent:service:telegram:direct:alice";

describe("principal policy configuration and identities", () => {
  it("keeps the default unrestricted and exposes the same schema", () => {
    expect(resolveLcmConfig({}).conversationScopePolicy).toEqual({ mode: "unrestricted", unrestrictedAgents: [] });
    expect(manifest.configSchema.properties.conversationScopePolicy.properties.mode.enum).toEqual(["unrestricted", "principal", "agent"]);
    expect(manifest.configSchema.properties.conversationScopePolicy.properties.mode.default).toBe("unrestricted");
    expect(manifest.configSchema.properties.conversationScopePolicy.additionalProperties).toBe(false);
    expect(resolveLcmConfig({}, { conversationScopePolicy: { mode: "principal", unrestrictedAgents: ["main", "main"] } }).conversationScopePolicy)
      .toEqual({ mode: "principal", unrestrictedAgents: ["main"] });
  });

  it.each([null, [], { mode: "other" }, { unrestrictedAgents: "main" }, { unrestrictedAgents: [""] }, { unrestrictedAgents: ["agent:main"] }, { typo: true }])(
    "rejects malformed policy instead of silently enabling global recall: %j", (policy) => {
      expect(() => resolveLcmConfig({}, { conversationScopePolicy: policy })).toThrow("conversationScopePolicy");
    },
  );

  it("loads exact directed archive pairs only in agent mode", () => {
    const policy = { mode: "agent", archiveAccess: [{ readerAgentId: "service", archiveAgentId: "other" }] };
    expect(resolveLcmConfig({}, { conversationScopePolicy: policy }).conversationScopePolicy)
      .toEqual({ ...policy, unrestrictedAgents: [] });
    expect(manifest.configSchema.properties.conversationScopePolicy.properties.archiveAccess.items.required)
      .toEqual(["readerAgentId", "archiveAgentId"]);
    expect(resolveSessionAgentId("agent:eva_2:discord:group:safe")).toBe("eva_2");
    expect(resolveSessionAgentId("agent:Eva_2:main")).toBeUndefined();
  });

  it.each([
    { mode: "agent", unrestrictedAgents: ["main"] },
    { mode: "agent", archiveAccess: null },
    { mode: "agent", archiveAccess: { service: "other" } },
    { mode: "agent", archiveAccess: [{ readerAgentId: "service", archiveAgentId: "*" }] },
    { mode: "agent", archiveAccess: [{ readerAgentId: "Service", archiveAgentId: "other" }] },
    { mode: "agent", archiveAccess: [{ readerAgentId: "service", archiveAgentId: "other", wildcard: true }] },
    { mode: "principal", archiveAccess: [{ readerAgentId: "service", archiveAgentId: "other" }] },
    { archiveAccess: [{ readerAgentId: "service", archiveAgentId: "other" }] },
  ])("rejects unsafe agent archive configuration %j", (policy) => {
    expect(() => resolveLcmConfig({}, { conversationScopePolicy: policy })).toThrow("conversationScopePolicy");
  });

  it.each([
    [ownKey, ownKey],
    [`${ownKey}:topic:12`, ownKey],
    [`${ownKey}:heartbeat`, ownKey],
    ["agent:service:main:heartbeat", "agent:service:main"],
    ["agent:service:custom:child", "agent:service:custom:child"],
    ["agent:service:custom:direct:alice:private", "agent:service:custom:direct:alice:private"],
    ["agent:service:line:group:friends:topic:1", "agent:service:line:group:friends"],
    [undefined, undefined], ["unscoped", undefined], ["agent::main", undefined],
  ])("normalizes only host agent-scoped identities: %s", (key, expected) => {
    expect(resolveSessionPrincipal(key)).toBe(expected);
  });
});

describe("principal-scoped recall with real SQLite stores", () => {
  let db: DatabaseSync;
  let dir: string;
  let conversations: ConversationStore;
  let summaries: SummaryStore;
  let retrieval: RetrievalEngine;
  let lcm: LcmContextEngine;
  let deps: LcmDependencies;
  let ids: Record<string, number>;
  const replies = new Map<string, string>();

  beforeEach(async () => {
    await resetDelegatedExpansionGrantsForTests();
    resetExpansionDelegationGuardForTests();
    replies.clear();
    dir = mkdtempSync(join(tmpdir(), "lcm-principal-policy-"));
    db = new DatabaseSync(":memory:");
    const features = getLcmDbFeatures(db);
    runLcmMigrations(db, features);
    conversations = new ConversationStore(db, features);
    summaries = new SummaryStore(db, features);
    retrieval = new RetrievalEngine(conversations, summaries);
    lcm = {
      timezone: "UTC", configView: { largeFilesDir: dir },
      getConversationStore: () => conversations,
      getSummaryStore: () => summaries,
      getRetrieval: () => retrieval,
    } as LcmContextEngine;
    deps = {
      config: resolveLcmConfig({}, { conversationScopePolicy: { mode: "principal" }, largeFilesDir: dir }),
      isSubagentSessionKey: (key: string) => key.includes(":subagent:"),
      parseAgentSessionKey: (key: string) => ({ agentId: key.split(":")[1]!, suffix: key.split(":").slice(2).join(":") }),
      normalizeAgentId: (id?: string) => id || "main",
      buildSubagentSystemPrompt: () => "test retrieval",
      readLatestAssistantReply: (messages: unknown[]) => (messages[0] as { content?: string })?.content,
      agentLaneSubagent: "subagent",
      log: { info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
    } as unknown as LcmDependencies;
    // The fake host actually invokes the child retrieval tool under the issued
    // grant. No model, network, production database, or outbound delivery is used.
    deps.callGateway = vi.fn(async ({ method, params }) => {
      const p = params ?? {};
      if (method === "agent") {
        const key = String(p.sessionKey);
        const task = String(p.message);
        const conversationId = Number(task.match(/Conversation scope: (\d+)/)?.[1]);
        const summaryIds = task.match(/Seed summary IDs: ([^\n]+)/)![1]!.split(", ");
        const expanded = await createLcmExpandTool({ deps, lcm, sessionKey: key }).execute("child-expand", {
          conversationId, summaryIds, includeMessages: true,
        });
        const details = expanded.details as { citedIds?: string[]; text?: string; error?: string };
        expect(details.error).toBeUndefined();
        replies.set(key, JSON.stringify({
          answer: details.text || "Expanded owner history", citedIds: details.citedIds,
          expandedSummaryCount: summaryIds.length, totalSourceTokens: 20, truncated: false,
        }));
        return { runId: key };
      }
      if (method === "agent.wait") return { status: "ok" };
      if (method === "sessions.get") return { messages: [{ role: "assistant", content: replies.get(String(p.key)) }] };
      return {};
    });
    ids = {};
    const keys: Record<string, string | undefined> = {
      archive: ownKey, own: ownKey, topic: `${ownKey}:topic:12`, heartbeat: `${ownKey}:heartbeat`,
      otherdm: "agent:service:telegram:direct:bob",
      group: "agent:service:telegram:group:alice",
      channel: "agent:service:telegram:channel:alice",
      otherchannel: "agent:service:discord:direct:alice",
      otheragent: "agent:other:telegram:direct:alice",
      othergroup: "agent:other:discord:group:board",
      otherarchive: "agent:other:hermes-archive:a",
      otherordinaryarchive: "agent:other:hermes-archive:unmarked",
      ownimport: "agent:service:hermes-archive:b",
      third: "agent:third:main",
      unknown: undefined,
    };
    for (const [label, sessionKey] of Object.entries(keys)) {
      const conversationId = (await conversations.createConversation({ sessionId: label, sessionKey })).conversationId;
      ids[label] = conversationId;
      const message = await conversations.createMessage({ conversationId, seq: 1, role: "user", content: `policyfact ${label}`, tokenCount: 3 });
      await summaries.insertSummary({ summaryId: `sum_${label}`, conversationId, kind: "leaf", content: `policyfact ${label}`, tokenCount: 3 });
      await summaries.linkSummaryToMessages(`sum_${label}`, [message.messageId]);
      const storageUri = join(dir, `${label}.txt`);
      writeFileSync(storageUri, `policyfact ${label}`);
      await summaries.insertLargeFile({ fileId: `file_${label}`, conversationId, storageUri, mimeType: "text/plain", byteSize: 32 });
      if (label === "archive") await conversations.archiveConversation(conversationId, "manual-reset");
      if (label === "otherordinaryarchive") await conversations.archiveConversation(conversationId, "manual-reset");
      if (["otherarchive", "ownimport"].includes(label)) {
        await conversations.archiveConversation(conversationId, HERMES_ARCHIVE_CAUSE);
      }
    }
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    await resetDelegatedExpansionGrantsForTests();
    resetExpansionDelegationGuardForTests();
    db.close();
    rmSync(dir, { recursive: true, force: true });
  });

  function grep(sessionKey = ownKey) {
    return createLcmGrepTool({ deps, lcm, sessionKey });
  }
  function describeItem(sessionKey = ownKey) {
    return createLcmDescribeTool({ deps, lcm, sessionKey });
  }
  function expandQuery(sessionKey = ownKey) {
    return createLcmExpandQueryTool({ deps, lcm, sessionKey, requesterSessionKey: sessionKey });
  }

  it.each(["full_text", "regex"])("bounds %s message and summary search, including archives", async (mode) => {
    const result = await grep().execute("grep", { pattern: "policyfact", mode, allConversations: true });
    const text = JSON.stringify(result);
    for (const label of ["own", "archive", "topic", "heartbeat"]) expect(text).toContain(`sum_${label}`);
    for (const label of ["otherdm", "group", "channel", "otherchannel", "otheragent", "unknown"]) expect(text).not.toContain(`sum_${label}`);
    const details = result.details as { messages: Array<{ conversationId: number }>; summaries: Array<{ conversationId: number }> };
    const allowed = [ids.own, ids.archive, ids.topic, ids.heartbeat];
    expect(details.messages).toHaveLength(4);
    expect(details.summaries).toHaveLength(4);
    for (const row of [...details.messages, ...details.summaries]) expect(allowed).toContain(row.conversationId);
  });

  it.each(["otherdm", "group", "channel", "otherchannel", "otheragent", "unknown"])("rejects foreign explicit conversation %s", async (label) => {
    const search = vi.spyOn(retrieval, "grep");
    const result = await grep().execute("foreign", { pattern: "policyfact", conversationId: ids[label] });
    expect(JSON.stringify(result)).toContain("outside this principal scope");
    expect(search).not.toHaveBeenCalled();
  });

  it("never follows a runtime-ID fallback to a different principal", async () => {
    const result = await createLcmGrepTool({ deps, lcm, sessionKey: ownKey, sessionId: "otherdm" })
      .execute("stale", { pattern: "policyfact" });
    const details = result.details as {
      error?: string;
      messages?: Array<{ conversationId: number }>;
      summaries?: Array<{ conversationId: number }>;
    };
    const rows = [...(details.messages ?? []), ...(details.summaries ?? [])];
    // The policy denies a resolver that follows the foreign runtime ID; a resolver that
    // keeps the requested key (#1285) stays in the caller's family. Neither returns foreign rows.
    expect(details.error?.includes("outside this principal scope") || rows.length > 0).toBe(true);
    for (const row of rows) expect([ids.own, ids.archive]).toContain(row.conversationId);
  });

  it("denies an unresolved exact topic within a known principal before content access", async () => {
    const sessionKey = `${ownKey}:topic:uncreated`;
    expect(await conversations.getConversationIdsForPrincipal(sessionKey)).not.toHaveLength(0);
    expect(await conversations.getConversationBySessionKey(sessionKey)).toBeNull();
    const scope = await resolveLcmConversationScope({ deps, lcm, sessionKey, params: {} });
    expect(scope.error).toContain("No LCM conversation found in this principal scope");
    expect(getLcmConversationIds(scope)).toBeUndefined();
    const read = vi.spyOn(retrieval, "describe");
    const result = await describeItem(sessionKey).execute("new-topic", { id: "file_otherdm", expandFile: true });
    expect(JSON.stringify(result)).toContain("No LCM conversation found in this principal scope");
    expect(read).not.toHaveBeenCalled();
  });

  it.each(["grep", "describe", "expand_query"])("keeps unresolved exact topic %s calls out of retrieval", async (kind) => {
    const sessionKey = `${ownKey}:topic:uncreated`;
    const search = vi.spyOn(retrieval, "grep");
    const read = vi.spyOn(retrieval, "describe");
    const tool = kind === "grep" ? grep(sessionKey) : kind === "describe" ? describeItem(sessionKey) : expandQuery(sessionKey);
    const result = await tool.execute("uncreated", {
      pattern: "policyfact", id: "file_otherdm", summaryIds: ["sum_otherdm"], prompt: "Recall", expandFile: true,
    });
    expect(JSON.stringify(result)).toContain("No LCM conversation found");
    expect(JSON.stringify(result)).not.toContain("policyfact otherdm");
    expect(search).not.toHaveBeenCalled();
    expect(read).not.toHaveBeenCalled();
    expect(deps.callGateway).not.toHaveBeenCalled();
  });

  it("permits bounded allConversations for a new exact topic within a known principal", async () => {
    const sessionKey = `${ownKey}:topic:uncreated`;
    const scope = await resolveLcmConversationScope({ deps, lcm, sessionKey, params: { allConversations: true } });
    expect(scope.error).toBeUndefined();
    expect(scope.conversationIds?.sort()).toEqual([ids.own, ids.archive, ids.topic, ids.heartbeat].sort());
    const own = await describeItem(sessionKey).execute("own", { id: "file_own", expandFile: true, allConversations: true });
    const foreign = await describeItem(sessionKey).execute("foreign", { id: "file_otherdm", expandFile: true, allConversations: true });
    expect(JSON.stringify(own)).toContain("policyfact own");
    expect(JSON.stringify(foreign)).toContain("Not found");
  });

  it.each([undefined, "not-an-agent", "agent:service:telegram:direct:missing"])("fails closed on a missing or unknown host identity %s", async (sessionKey) => {
    const search = vi.spyOn(retrieval, "grep");
    const result = await createLcmGrepTool({ deps, lcm, sessionKey }).execute("unknown", {
      pattern: "policyfact", allConversations: true, agentId: "other", sessionKey: ownKey,
    });
    expect(JSON.stringify(result)).toMatch(/requires an agent-scoped|No conversations are available/);
    expect(search).not.toHaveBeenCalled();
  });

  it("filters explicit file IDs before loading any foreign file body", async () => {
    const fileRecord = vi.spyOn(summaries, "getLargeFile");
    const read = vi.spyOn(summaries as unknown as {
      readValidatedLargeFileContentUpTo: (uri: string, options: unknown) => Promise<unknown>;
    }, "readValidatedLargeFileContentUpTo");
    const result = await grep().execute("files", {
      pattern: "policyfact", scope: "files", fileIds: ["file_own", "file_otherdm"], allConversations: true,
    });
    expect(JSON.stringify(result)).toContain("policyfact own");
    expect(JSON.stringify(result)).not.toContain("policyfact otherdm");
    expect(read).toHaveBeenCalledTimes(1);
    expect(read.mock.calls[0]?.[0]).toBe(join(dir, "own.txt"));
    expect(fileRecord).toHaveBeenCalledTimes(1);
    expect(fileRecord).toHaveBeenCalledWith("file_own");
  });

  it.each(["sum", "file"])("rejects foreign direct %s IDs before content/lineage/file reads", async (kind) => {
    const summaryRead = vi.spyOn(summaries, "getSummary");
    const fileRead = vi.spyOn(summaries, "getLargeFile");
    const result = await describeItem().execute("describe", { id: `${kind}_otherdm`, expandFile: true, allConversations: true });
    expect(JSON.stringify(result)).toContain("Not found");
    expect(summaryRead).not.toHaveBeenCalled();
    expect(fileRead).not.toHaveBeenCalled();
    expect(JSON.stringify(result)).not.toContain("policyfact otherdm");
  });

  it("permits own archived file expansion and summary description", async () => {
    const file = await describeItem().execute("file", { id: "file_archive", expandFile: true, allConversations: true });
    const summary = await describeItem().execute("summary", { id: "sum_archive", allConversations: true });
    expect(JSON.stringify(file)).toContain("policyfact archive");
    expect(JSON.stringify(summary)).toContain("policyfact archive");
  });

  it("treats an explicit empty describe scope as deny-all", async () => {
    const read = vi.spyOn(summaries, "getItemConversationId");
    expect(await retrieval.describe("file_own", { conversationIds: [], expandFile: true, largeFilesDir: dir })).toBeNull();
    expect(read).not.toHaveBeenCalled();
  });

  it("expands multiple permitted buckets through real child tools and bounded grants", async () => {
    const result = await expandQuery().execute("query", { summaryIds: ["sum_own", "sum_archive"], prompt: "Recall the facts", allConversations: true });
    expect((result.details as { sourceConversationIds: number[] }).sourceConversationIds.sort()).toEqual(
      [ids.own, ids.archive].sort(),
    );
    expect(replies.size).toBe(2);
    for (const value of replies.values()) expect(value).not.toContain("policyfact other");
  });

  it.each([true, false])("rejects mixed/foreign explicit summary IDs before delegation, all=%s", async (allConversations) => {
    const result = await expandQuery().execute("mixed", {
      summaryIds: ["sum_own", "sum_otherdm"], prompt: "Recall", allConversations,
    });
    expect(JSON.stringify(result)).toContain("Summary not found");
    expect(deps.callGateway).not.toHaveBeenCalled();
  });

  it("preserves unrestricted defaults and explicit operator exceptions", async () => {
    for (const policy of [undefined, { mode: "unrestricted" }, { mode: "principal", unrestrictedAgents: ["service"] }]) {
      deps.config = resolveLcmConfig({}, policy ? { conversationScopePolicy: policy } : {});
      const result = await grep().execute("global", { pattern: "policyfact", allConversations: true });
      expect(JSON.stringify(result)).toContain("sum_otheragent");
      const direct = await describeItem().execute("direct", { id: "sum_otheragent", allConversations: true });
      expect(JSON.stringify(direct)).toContain("policyfact otheragent");
      const strictAdapter = await grep().execute("placeholder", { pattern: "policyfact", allConversations: true, archiveAgentId: null });
      expect(JSON.stringify(strictAdapter)).toContain("sum_otheragent");
    }
  });

  it("preserves delegated source and own-child file scope without widening the grant", async () => {
    const childKey = "agent:service:subagent:test-child";
    const childId = (await conversations.createConversation({ sessionId: "child", sessionKey: childKey })).conversationId;
    const storageUri = join(dir, "child.txt");
    writeFileSync(storageUri, "own child instructions");
    await summaries.insertLargeFile({ fileId: "file_child", conversationId: childId, storageUri, mimeType: "text/plain" });
    const grant = await createDelegatedExpansionGrant({ delegatedSessionKey: childKey, issuerSessionId: "own", allowedConversationIds: [ids.own!], tokenCap: 100 });
    deps.config.conversationScopePolicy!.unrestrictedAgents = ["service"];
    const file = await describeItem(childKey).execute("child-file", { id: "file_child", expandFile: true, allConversations: true });
    expect(JSON.stringify(file)).toContain("own child instructions");
    const expanded = await createLcmExpandTool({ deps, lcm, sessionKey: childKey }).execute("allowed", {
      summaryIds: ["sum_own"], conversationId: ids.own, includeMessages: true,
    });
    expect((expanded.details as { citedIds: string[] }).citedIds).toContain("sum_own");
    const foreign = await createLcmExpandTool({ deps, lcm, sessionKey: childKey }).execute("foreign", {
      summaryIds: ["sum_otherdm"], conversationId: ids.own,
    });
    expect(JSON.stringify(foreign)).toContain("outside conversation");
    const foreignFile = await describeItem(childKey).execute("foreign-file", { id: "file_otherdm", allConversations: true, expandFile: true });
    expect(JSON.stringify(foreignFile)).not.toContain("policyfact otherdm");
    expect(grant.allowedConversationIds).toEqual([ids.own]);
  });

  it.each(["missing", "expired"])("denies delegated reads with %s grants even for an exempt agent", async (state) => {
    const key = "agent:service:subagent:invalid";
    deps.config.conversationScopePolicy!.unrestrictedAgents = ["service"];
    if (state === "expired") await createDelegatedExpansionGrant({ delegatedSessionKey: key, issuerSessionId: "own", allowedConversationIds: [ids.own!], tokenCap: 100, ttlMs: -1 });
    const result = await describeItem(key).execute("invalid", { id: "sum_own", allConversations: true });
    expect(JSON.stringify(result)).toMatch(/requires a valid grant|authorization failed/);
    expect(JSON.stringify(result)).not.toContain("policyfact own");
  });

  function agentPolicy(grant = false) {
    deps.config.conversationScopePolicy = resolveLcmConfig({}, {
      conversationScopePolicy: {
        mode: "agent",
        archiveAccess: grant ? [{ readerAgentId: "service", archiveAgentId: "other" }] : [],
      },
    }).conversationScopePolicy;
  }

  const directions = [
    { key: ownKey, owner: "service", own: "group", imported: "ownimport", foreign: "otheragent", foreignArchive: "otherarchive" },
    { key: "agent:other:telegram:direct:alice", owner: "other", own: "othergroup", imported: "otherarchive", foreign: "own", foreignArchive: "ownimport" },
  ];

  for (const { key, owner, own, imported, foreign, foreignArchive } of directions) {
    it.each(["regex", "full_text"])(`${owner} bounded %s recall includes own groups and imports only`, async (mode) => {
      agentPolicy(true);
      const current = JSON.stringify(await grep(key).execute("current", { pattern: "policyfact", mode }));
      const all = JSON.stringify(await grep(key).execute("all", { pattern: "policyfact", mode, allConversations: true }));
      expect(current).not.toContain(`sum_${own}"`);
      expect(all).toContain(`sum_${own}"`);
      expect(all).toContain(`sum_${imported}"`);
      for (const forbidden of [foreign, foreignArchive, "third", "unknown"]) {
        expect(all).not.toContain(`sum_${forbidden}"`);
        expect(all).not.toContain(`policyfact ${forbidden}"`);
      }
    });

    it(`${owner} rejects foreign conversation and summary IDs before delegation`, async () => {
      agentPolicy();
      const search = vi.spyOn(retrieval, "grep");
      for (const tool of [grep(key), describeItem(key), expandQuery(key)]) {
        const result = await tool.execute("explicit", {
          pattern: "policyfact", id: `sum_${foreign}`, summaryIds: [`sum_${foreign}`],
          prompt: "Recall", conversationId: ids[foreign], allConversations: true,
        });
        expect(result.details).toMatchObject({ error: expect.stringContaining("agent scope") });
      }
      const denied = await expandQuery(key).execute("summary", {
        summaryIds: [`sum_${own}`, `sum_${foreign}`], prompt: "Recall", allConversations: true,
      });
      expect(denied.details).toMatchObject({ error: expect.stringContaining("Summary not found") });
      expect(search).not.toHaveBeenCalled();
      expect(deps.callGateway).not.toHaveBeenCalled();
    });

    it(`${owner} scopes direct describe and both file paths before opening files`, async () => {
      agentPolicy();
      const getFile = vi.spyOn(summaries, "getLargeFile");
      const declined = await describeItem(key).execute("file", { id: `file_${foreignArchive}`, expandFile: true, allConversations: true });
      expect(declined.details).toMatchObject({ error: expect.stringContaining("Not found") });
      expect(getFile).not.toHaveBeenCalled();
      const foreignSummary = await describeItem(key).execute("summary", { id: `sum_${foreign}`, allConversations: true });
      expect(foreignSummary.details).toMatchObject({ error: expect.stringContaining("Not found") });
      const ownFile = await describeItem(key).execute("own-file", { id: `file_${imported}`, expandFile: true, allConversations: true });
      expect(JSON.stringify(ownFile)).toContain(`policyfact ${imported}`);
      const search = await grep(key).execute("search-files", {
        pattern: "policyfact", scope: "files", fileIds: [`file_${imported}`, `file_${foreignArchive}`], allConversations: true,
      });
      expect(JSON.stringify(search)).toContain(`policyfact ${imported}`);
      expect(JSON.stringify(search)).not.toContain(`policyfact ${foreignArchive}`);
      expect(getFile.mock.calls.map(([id]) => id)).toEqual([`file_${imported}`, `file_${imported}`]);
    });

    it(`${owner} intersects a delegated grant with owner scope for all four tools`, async () => {
      agentPolicy();
      const childKey = `agent:${owner}:subagent:fixture`;
      await createDelegatedExpansionGrant({ delegatedSessionKey: childKey, issuerSessionId: key,
        allowedConversationIds: [ids[own]!, ids[foreign]!], tokenCap: 1_000 });
      const searched = await grep(childKey).execute("search", { pattern: "policyfact", allConversations: true });
      expect(JSON.stringify(searched)).toContain(`sum_${own}"`);
      expect(JSON.stringify(searched)).not.toContain(`sum_${foreign}"`);
      const described = await describeItem(childKey).execute("describe", { id: `file_${foreign}`, expandFile: true, allConversations: true });
      expect(described.details).toMatchObject({ error: expect.stringContaining("Not found") });
      const child = createLcmExpandTool({ deps, lcm, sessionKey: childKey });
      const permitted = await child.execute("expand", { summaryIds: [`sum_${own}`], allConversations: true, includeMessages: true });
      expect(permitted.details).toMatchObject({ citedIds: [`sum_${own}`] });
      const denied = await child.execute("expand", { summaryIds: [`sum_${foreign}`], conversationId: ids[foreign] });
      expect(denied.details).toMatchObject({ error: expect.stringContaining("agent scope") });
      const foreignSeed = await child.execute("expand", { summaryIds: [`sum_${foreign}`], conversationId: ids[own] });
      expect(JSON.stringify(foreignSeed)).not.toContain(`policyfact ${foreign}"`);
      const foreignQuery = await expandQuery(childKey).execute("expand-query", {
        summaryIds: [`sum_${foreign}`], prompt: "Recall", allConversations: true,
      });
      expect(foreignQuery.details).toMatchObject({ error: expect.any(String) });
      expect(deps.callGateway).not.toHaveBeenCalled();
    });

    it(`${owner} delegates own group and imported summaries to real child recall`, async () => {
      agentPolicy();
      const result = await expandQuery(key).execute("own", { summaryIds: [`sum_${own}`, `sum_${imported}`], prompt: "Recall", allConversations: true });
      expect(result.details).toMatchObject({ sourceConversationIds: expect.arrayContaining([ids[own], ids[imported]]) });
      expect(replies.size).toBe(2);
    });
  }

  it("does not mix normal lookup with a directed named archive; only the marked inactive import qualifies", async () => {
    agentPolicy(true);
    const normal = await grep().execute("normal", { pattern: "policyfact", allConversations: true });
    expect(JSON.stringify(normal)).not.toContain("sum_otherarchive");
    const named = await grep().execute("named", { pattern: "policyfact", archiveAgentId: "other" });
    expect(named.details).toMatchObject({ messages: [{ conversationId: ids.otherarchive }], summaries: [{ conversationId: ids.otherarchive }] });
    for (const id of [ids.otheragent, ids.otherordinaryarchive, ids.own]) {
      const foreign = await grep().execute("wrong", { pattern: "policyfact", archiveAgentId: "other", conversationId: id });
      expect(foreign.details).toMatchObject({ error: expect.stringContaining("archive scope") });
    }
    for (const [caller, archiveAgentId] of [["agent:other:main", "service"], ["agent:third:main", "other"], [ownKey, "*"]] as const) {
      const foreign = await grep(caller).execute("denied", { pattern: "policyfact", archiveAgentId });
      expect(foreign.details).toMatchObject({ error: expect.stringContaining("permitted recall scope") });
    }
    const file = await describeItem().execute("file", { id: "file_otherarchive", expandFile: true, archiveAgentId: "other" });
    expect(JSON.stringify(file)).toContain("policyfact otherarchive");
    const deniedFile = await describeItem().execute("file", { id: "file_otherordinaryarchive", expandFile: true, archiveAgentId: "other" });
    expect(deniedFile.details).toMatchObject({ error: expect.stringContaining("Not found") });
    const expanded = await expandQuery().execute("named", { summaryIds: ["sum_otherarchive"], prompt: "Recall", archiveAgentId: "other" });
    expect(expanded.details).toMatchObject({ sourceConversationIds: [ids.otherarchive], citedIds: ["sum_otherarchive"] });
  });

  it("an archive child must have the persisted explicit intent, matching issuer, and still-active config grant", async () => {
    agentPolicy(true);
    const childKey = "agent:service:subagent:archive";
    const child = createLcmExpandTool({ deps, lcm, sessionKey: childKey });
    const params = { conversationId: ids.otherarchive, summaryIds: ["sum_otherarchive"] };
    const grantOptions = { delegatedSessionKey: childKey, issuerSessionId: ownKey,
      allowedConversationIds: [ids.otherarchive!, ids.otherordinaryarchive!, ids.own!], tokenCap: 1_000 };
    await createDelegatedExpansionGrant(grantOptions);
    expect((await child.execute("legacy", params)).details).toMatchObject({ error: expect.any(String) });
    await createDelegatedExpansionGrant({ ...grantOptions, archiveAgentId: "other", issuerSessionId: "agent:third:main" });
    expect((await child.execute("foreign-issuer", params)).details).toMatchObject({ error: expect.any(String) });
    await createDelegatedExpansionGrant({ ...grantOptions, archiveAgentId: "other" });
    expect((await child.execute("allowed", { ...params, query: "policyfact" })).details).toMatchObject({ citedIds: ["sum_otherarchive"] });
    expect((await child.execute("switch", { ...params, archiveAgentId: "service" })).details).toMatchObject({ error: expect.any(String) });
    const archive = await grep(childKey).execute("allowed", { pattern: "policyfact", allConversations: true });
    expect(archive.details).toMatchObject({ messages: [{ conversationId: ids.otherarchive }] });
    agentPolicy(false);
    expect((await child.execute("removed", params)).details).toMatchObject({ error: expect.any(String) });
  });

  it("rejects untrusted identities, unowned rows and lookalike namespaces", async () => {
    agentPolicy();
    const lookup = vi.spyOn(retrieval, "grep");
    const caller = createLcmGrepTool({ deps, lcm, sessionId: ownKey });
    expect((await caller.execute("spoof", { pattern: "policyfact", allConversations: true, sessionKey: ownKey })).details)
      .toMatchObject({ error: expect.stringContaining("host session key") });
    expect((await grep().execute("unowned", { pattern: "policyfact", conversationId: ids.unknown })).details)
      .toMatchObject({ error: expect.any(String) });
    expect(lookup).not.toHaveBeenCalled();
    for (const key of ["agent:svc_:main", "agent:svc-:main", "agent:svc_x:main", "agent:SVC_:main", "agent:svc_:"]) {
      await conversations.createConversation({ sessionId: key, sessionKey: key });
    }
    const exact = await conversations.getConversationBySessionKey("agent:svc_:main");
    expect(await conversations.getConversationIdsForAgent("svc_")).toEqual([exact?.conversationId]);
  });

  it("matches unusual agent keys exactly and escapes SQL LIKE metacharacters", async () => {
    const key = "agent:percent_%:custom:exact";
    const own = (await conversations.createConversation({ sessionId: "special", sessionKey: key })).conversationId;
    const heartbeat = (await conversations.createConversation({ sessionId: "special-heartbeat", sessionKey: `${key}:heartbeat` })).conversationId;
    await conversations.createConversation({ sessionId: "special-other", sessionKey: `${key}:other` });
    await conversations.createConversation({ sessionId: "wildcard", sessionKey: "agent:percent_AB:custom:exact" });
    expect((await conversations.getConversationIdsForPrincipal(key)).sort()).toEqual([own, heartbeat].sort());
    const custom = "agent:service:custom:direct:alice";
    const exact = (await conversations.createConversation({ sessionId: "custom", sessionKey: custom })).conversationId;
    await conversations.createConversation({ sessionId: "custom-private", sessionKey: `${custom}:private` });
    expect(await conversations.getConversationIdsForPrincipal(custom)).toEqual([exact]);
  });
});
