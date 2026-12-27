import { test } from "node:test"
import assert from "node:assert/strict"
import { registerTurnCap } from "../src/plugin.ts"
import { isTurnLimitError, registerHttpFallback } from "../src/http-fallback.ts"
import type { TurnCapHttpEvent, TurnCapRetryEvent } from "../src/plugin.ts"

const OPTS = { guard: "fold", trigger: 95, hardCap: 100, providerIDs: ["relay"], modelIDs: ["limited"] }
const MODEL = { providerID: "relay", id: "limited" }

type Handler = (ev: never) => Promise<void> | void

interface HarnessOptions {
  failHooks?: string[]
}

async function setup(opts: Record<string, unknown>, harnessOpts: HarnessOptions = {}) {
  const handlers = new Map<string, Handler>()
  const registeredNames: string[] = []
  const disposedNames: string[] = []
  const logs: string[] = []
  const ctx = {
    options: opts,
    session: {
      async hook(name: string, cb: Handler) {
        registeredNames.push(name)
        if (harnessOpts.failHooks?.includes(name)) {
          throw new Error(`injected registration failure for ${name}`)
        }
        handlers.set(name, cb)
        return {
          async dispose() {
            disposedNames.push(name)
            handlers.delete(name)
          },
        }
      },
      async compact() {},
    },
  }
  const logger = {
    info: (...a: unknown[]) => logs.push(a.join(" ")),
    warn: (...a: unknown[]) => logs.push(a.join(" ")),
  }
  const reg = await registerTurnCap(ctx as never, opts, logger)
  return {
    reg,
    logs,
    registeredNames,
    disposedNames,
    has: (name: string) => handlers.has(name),
    fireContext: async (messages: unknown[], model = MODEL, sessionID = "ses_1") => {
      const h = handlers.get("context")
      if (h) await h({ sessionID, model, messages } as never)
    },
    fireResponse: async (ev: Partial<TurnCapHttpEvent> & { response?: Response; model?: { providerID?: string; id?: string } }) => {
      const full = {
        sessionID: "ses_1",
        kind: "primary",
        model: MODEL,
        ...ev,
      }
      if (full.response === undefined) {
        full.response = new Response(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e" } }), { status: 400 })
      }
      const h = handlers.get("http.response")
      if (h) await h(full as never)
      return full.response
    },
    fireRetry: async (overrides: Partial<TurnCapRetryEvent> = {}) => {
      const ev: TurnCapRetryEvent = {
        sessionID: "ses_1",
        model: MODEL,
        error: { status: 400 },
        attempt: 2,
        decision: { retry: false },
        ...overrides,
      }
      const h = handlers.get("retry")
      if (h) await h(ev as never)
      return ev.decision
    },
  }
}

function turnBatch(i: number, fanout = 1) {
  const ids = Array.from({ length: fanout }, (_, j) => `call_${i}_${j}`)
  return [
    { role: "assistant", content: ids.map((id) => ({ type: "tool-call", id, name: "read", input: {} })) },
    ...ids.map((id) => ({
      role: "tool",
      content: [{ type: "tool-result", id, name: "read", result: { type: "text", value: `ok-${id}` } }],
    })),
  ]
}

function turns(count: number, fanout = 1) {
  const rows: unknown[] = []
  for (let i = 0; i < count; i++) rows.push(...turnBatch(i, fanout))
  return rows
}

function countTurnRuns(rows: unknown[]): number {
  let total = 0
  let prevAssistant = false
  for (const r of rows as Record<string, unknown>[]) {
    if (r && r.role === "assistant") {
      if (!prevAssistant) total++
      prevAssistant = true
    } else {
      prevAssistant = false
    }
  }
  return total
}

function assertToolPairing(rows: unknown[]): void {
  const pending = new Set<string>()
  for (const r of rows as Record<string, unknown>[]) {
    if (!r) throw new Error("non-object row")
    if (r.role === "assistant" && Array.isArray(r.content)) {
      for (const p of r.content as Record<string, unknown>[]) {
        if (p?.type === "tool-call") {
          assert.ok(typeof p.id === "string" && !pending.has(p.id), `duplicate call id ${String(p.id)}`)
          pending.add(p.id as string)
        }
      }
    } else if (r.role === "tool") {
      assert.ok(Array.isArray(r.content), "tool row content must be array")
      for (const p of r.content as Record<string, unknown>[]) {
        assert.equal(p?.type, "tool-result", "tool row must contain tool-result parts")
        assert.ok(pending.delete(p.id as string), `orphan or duplicate tool-result id ${String(p.id)}`)
      }
    } else {
      assert.equal(pending.size, 0, "unclosed tool calls before non-tool row")
    }
  }
  assert.equal(pending.size, 0, "unclosed tool calls at end of folded history")
}

test("turn-limit matcher: anchored code/message rules and strict non-turn-limit rejections", () => {
  // Accepted forms
  assert.ok(isTurnLimitError(400, '{"error":{"code":"session_turn_limit_exceeded","message":"x"}}'))
  assert.ok(isTurnLimitError(400, '{"error":{"code":"session_turn_limit_exceeded"}}'))
  assert.ok(isTurnLimitError(400, "\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650\u3002Codex \u8bf7\u8f93\u5165 <path>"))
  assert.ok(isTurnLimitError(400, '{"error":{"message":"\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 105 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650"}}'))
  assert.ok(isTurnLimitError(400, "\u5f53\u524d\u4f1a\u8bdd\u5df2\u6ee1 100 \u8f6e\u5bf9\u8bdd\uff0c\u8bf7\u65b0\u5f00\u4e00\u4e2a\u4f1a\u8bdd\u7ee7\u7eed"))
  assert.ok(isTurnLimitError(400, '{"error":{"message":"This conversation has reached 100 model turns."}}'))
  assert.ok(isTurnLimitError(400, "This conversation has reached 105 model turns."))
  assert.ok(isTurnLimitError(400, '[400]: \u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650'))
  assert.ok(isTurnLimitError(400, '{"error":{"code":"invalid_request","message":"\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650"}}'))

  // Non-400 statuses never match
  for (const st of [401, 403, 429, 500, 502, 503]) {
    assert.equal(isTurnLimitError(st, "\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e"), false)
  }

  // Policy / rate-limit / quota codes reject even when message carries turn-limit text or code
  assert.equal(
    isTurnLimitError(400, '{"error":{"code":"cyber_policy","message":"\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650"}}'),
    false,
  )
  assert.equal(
    isTurnLimitError(400, '{"error":{"code":"cyber_policy","message":"code session_turn_limit_exceeded was mentioned"}}'),
    false,
  )
  assert.equal(
    isTurnLimitError(400, '{"error":{"code":"rate_limit_exceeded","message":"\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650"}}'),
    false,
  )
  assert.equal(
    isTurnLimitError(400, '{"error":{"code":"session_turn_limit_exceeded","type":"cyber_policy","message":"x"}}'),
    false,
  )
  assert.equal(
    isTurnLimitError(400, '{"error":{"code":"session_turn_limit_exceeded","type":"content_filter","message":"x"}}'),
    false,
  )

  // Echoed user/tool strings in non-error fields or mid-message never match
  assert.equal(isTurnLimitError(400, '{"error":{"code":"invalid_request","message":"Bad input: This conversation has reached 100 model turns."}}'), false)
  assert.equal(isTurnLimitError(400, '{"error":{"code":"invalid_request","message":"\u53c2\u6570\u9519\u8bef\uff1a\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650"}}'), false)
  assert.equal(isTurnLimitError(400, '{"error":{"code":"invalid_request","message":"bad param session_turn_limit_exceeded"}}'), false)
  assert.equal(isTurnLimitError(400, '{"error":{"message":"Invalid request"},"detail":"\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e"}'), false)
  assert.equal(isTurnLimitError(400, '{"code":"session_turn_limit_exceeded"}\nunexpected trailing'), false)

  // Generic non-turn-limit bodies and malformed bodies
  assert.equal(isTurnLimitError(400, "cyber_policy: cybersecurity risk"), false)
  assert.equal(isTurnLimitError(400, "Upstream rate limit exceeded, please retry later"), false)
  assert.equal(isTurnLimitError(400, "Failed to parse request body"), false)
  assert.equal(isTurnLimitError(400, '{"error":{"code":"session_turn_limit_exceeded"'), false)
  assert.equal(isTurnLimitError(400, '{"input":"\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650"}'), false)
})

test("fold + fallback registers exactly context, http.response, retry (never http.request)", async () => {
  const h = await setup(OPTS)
  assert.deepEqual([...h.registeredNames].sort(), ["context", "http.response", "retry"])
  assert.equal(h.has("http.request"), false)
  await h.reg.dispose()
  assert.equal(h.disposedNames.length, 3)
  assert.deepEqual([...h.disposedNames].sort(), ["context", "http.response", "retry"])

  const noFb = await setup({ ...OPTS, fallbackOnTurnLimit: false })
  assert.deepEqual(noFb.registeredNames, ["context"])
  await noFb.reg.dispose()

  const disabled = await setup({ ...OPTS, enabled: false })
  assert.equal(disabled.registeredNames.length, 0)
  await disabled.reg.dispose()

  // Standalone registerHttpFallback registers only its two hooks
  const names: string[] = []
  const regs = await registerHttpFallback(
    { session: { async hook(n: string) { names.push(n); return { async dispose() {} } }, async compact() {} } } as never,
    { ...OPTS, guard: "fold" } as never,
  )
  assert.deepEqual([...names].sort(), ["http.response", "retry"])
  assert.equal(regs.length, 2)
  await Promise.all(regs.map((r) => r.dispose()))
})

test("passive 400 authorizes one host-native retry and tightens next context fold", async () => {
  const h = await setup({ ...OPTS, emergencyKeepTurns: 12 })

  // 80 turns are below proactive trigger 95 so proactive fold leaves them untouched.
  const originalDraft = turns(80)
  await h.fireContext(originalDraft)
  assert.equal(countTurnRuns(originalDraft), 80)

  const originalResp = new Response('{"error":{"message":"\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 105 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650"}}', {
    status: 400,
    headers: { "content-type": "application/json" },
  })
  const returned = await h.fireResponse({ response: originalResp })
  assert.equal(returned, originalResp, "event.response reference must stay untouched")
  assert.equal(originalResp.bodyUsed, false, "original response body must remain unread by host consumers")
  assert.ok(originalResp.body !== null)

  const decision = await h.fireRetry()
  assert.deepEqual(decision, { retry: true, delay: 0 })

  // Host re-invokes context hooks on a fresh draft array during its retry loop.
  const retryDraft = turns(80)
  await h.fireContext(retryDraft)
  const afterRuns = countTurnRuns(retryDraft)
  assert.ok(afterRuns < 80, `emergency fold must shrink turn runs, got ${afterRuns}`)
  assert.ok(afterRuns <= 20, `emergency fold toward emergencyKeepTurns 12 must stay small, got ${afterRuns}`)
  assertToolPairing(retryDraft)

  // Retry succeeds -> http.response 200 consumes retried marker without side effects.
  await h.fireResponse({ response: new Response("ok", { status: 200 }) })

  // A later independent turn on the same session can also be rescued once (not permanently locked out).
  await h.fireContext(turns(80))
  await h.fireResponse()
  const secondDecision = await h.fireRetry()
  assert.deepEqual(secondDecision, { retry: true, delay: 0 })
  await h.reg.dispose()
})

test("retry response (even another turn-limit 400) never re-arms: at most one retry, no loop", async () => {
  const h = await setup(OPTS)
  await h.fireContext(turns(80))
  await h.fireResponse()
  const first = await h.fireRetry({ attempt: 2 })
  assert.deepEqual(first, { retry: true, delay: 0 })

  await h.fireContext(turns(80))
  await h.fireResponse() // retry itself gets another turn-limit 400

  // Host asks retry hook again (attempt 3, or even repeated attempt 2): never authorized again.
  const second = await h.fireRetry({ attempt: 3 })
  assert.deepEqual(second, { retry: false })
  const replayed = await h.fireRetry({ attempt: 2 })
  assert.deepEqual(replayed, { retry: false })
  await h.reg.dispose()
})

test("never authorizes retry for 403/429/5xx, policy 400, echoed-text 400, or kind=compaction", async () => {
  const nonRetryPayloads: Array<{ status: number; body: unknown }> = [
    { status: 403, body: { error: { code: "cyber_policy", message: "cyber risk" } } },
    { status: 429, body: { error: { message: "rate limit" } } },
    { status: 503, body: { error: { message: "\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e" } } },
    { status: 400, body: { error: { code: "cyber_policy", message: "\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650" } } },
    { status: 400, body: { error: { code: "invalid_request", message: "echo: session_turn_limit_exceeded" } } },
  ]
  for (const item of nonRetryPayloads) {
    const h = await setup(OPTS)
    await h.fireResponse({
      response: new Response(JSON.stringify(item.body), { status: item.status }),
    })
    const d = await h.fireRetry()
    assert.deepEqual(d, { retry: false }, `status ${item.status} must not be retried`)
    await h.reg.dispose()
  }

  // kind=compaction on http.response is never armed even for a real turn-limit 400 body.
  const hc = await setup(OPTS)
  await hc.fireResponse({ kind: "compaction" })
  assert.deepEqual(await hc.fireRetry(), { retry: false })
  await hc.reg.dispose()

  // kind omitted is treated as primary (compatibility pin): armed and retried once.
  const hu = await setup(OPTS)
  await hu.fireResponse({ kind: undefined })
  assert.deepEqual(await hu.fireRetry(), { retry: true, delay: 0 })
  await hu.reg.dispose()
})

test("unpoliced routes, wrong model, wrong session and non-400 retry error are not authorized", async () => {
  const h = await setup(OPTS)
  await h.fireResponse({ model: { providerID: "other", id: "limited" } })
  assert.deepEqual(await h.fireRetry(), { retry: false })

  // Arm ses_1, then retry event for another session/model is not authorized.
  await h.fireResponse({ sessionID: "ses_1" })
  assert.deepEqual(await h.fireRetry({ sessionID: "ses_other" }), { retry: false })
  assert.deepEqual(await h.fireRetry({ model: { providerID: "relay", id: "other-model" } }), { retry: false })

  // ses_1 is still armed and its matching attempt <= 2 retry works unless error.status contradicts.
  assert.deepEqual(await h.fireRetry({ error: { status: 403 } }), { retry: false })
  assert.deepEqual(await h.fireRetry({ attempt: 4 }), { retry: false })
  assert.deepEqual(await h.fireRetry({ attempt: 2 }), { retry: true, delay: 0 })
  await h.reg.dispose()
})

test("retry hook kind=compaction on an armed session is ignored without consuming arm", async () => {
  const h = await setup(OPTS)
  await h.fireResponse() // arms ses_1 / primary MODEL
  const wrongKind = await h.fireRetry({ kind: "compaction", attempt: 2 })
  assert.deepEqual(wrongKind, { retry: false }, "non-primary retry hook event must not authorize retry")
  // Arm must still be intact (not consumed by rejected non-primary event).
  const rightKind = await h.fireRetry({ kind: "primary", attempt: 2 })
  assert.deepEqual(rightKind, { retry: true, delay: 0 })
  await h.reg.dispose()
})

test("fresh context turn clears stale armed from an aborted prior turn so policy 400 is never retried", async () => {
  const h = await setup(OPTS)
  await h.fireResponse() // arms ses_1 on turn-limit 400
  // Turn ends/aborts without host invoking retry hook (e.g. user abort): no retry pass runs.

  // Next user turn runs normal context hook on the same session.
  await h.fireContext(turns(10))
  // Next upstream response is a policy 400 (isTurnLimitError false -> does not arm, does not clear armed).
  await h.fireResponse({
    response: new Response(JSON.stringify({ error: { code: "cyber_policy", message: "blocked" } }), { status: 400 }),
  })
  const d = await h.fireRetry({ error: { status: 400 }, attempt: 2 })
  assert.deepEqual(d, { retry: false }, "stale armed from prior aborted turn must have been cleared by fresh context")
  await h.reg.dispose()
})

test("fresh context turn clears stale retried marker after retry transport failure before http.response", async () => {
  const h = await setup(OPTS)
  await h.fireContext(turns(20))
  await h.fireResponse()
  assert.deepEqual(await h.fireRetry({ attempt: 2 }), { retry: true, delay: 0 })
  await h.fireContext(turns(20)) // consumes tighten, leaves retried awaiting retry's http.response
  // Retry transport dies: retry's http.response never fires, so `retried` stays set.

  // Next fresh user turn runs normal context (not emergency) and must clear stale `retried`.
  await h.fireContext(turns(10))
  await h.fireResponse() // new turn's own turn-limit 400 must be allowed to arm
  const d = await h.fireRetry({ attempt: 2 })
  assert.deepEqual(d, { retry: true, delay: 0 }, "stale retried from abandoned retry must not block a new turn's rescue")
  await h.reg.dispose()
})

test("slash-containing model IDs cannot collide or share retry markers across models", async () => {
  // L1 P3 counterexample: non-policed {relay/a, b} must not match policed {relay, a/b}'s key.
  const optsA = { guard: "fold", trigger: 95, hardCap: 100, providerIDs: ["relay"], modelIDs: ["a/b"] }
  const h = await setup(optsA)
  await h.fireResponse({ model: { providerID: "relay", id: "a/b" }, sessionID: "ses_1" })
  const other = await h.fireRetry({
    model: { providerID: "relay/a", id: "b" },
    sessionID: "ses_1",
    error: { status: 400 },
    attempt: 2,
  })
  assert.deepEqual(other, { retry: false }, "slash-ambiguous non-policed model must not consume another model's arm")
  const original = await h.fireRetry({
    model: { providerID: "relay", id: "a/b" },
    sessionID: "ses_1",
    error: { status: 400 },
    attempt: 2,
  })
  assert.deepEqual(original, { retry: true, delay: 0 }, "original policed model's arm stays intact and authorizes once")
  await h.reg.dispose()

  // Both models policed via allowlist: one model's in-flight retry marker must not eat the other's 400.
  const optsB = { guard: "fold", trigger: 95, hardCap: 100, providerIDs: ["relay", "relay/a"], modelIDs: ["a/b", "b"] }
  const h2 = await setup(optsB)
  const modelA = { providerID: "relay", id: "a/b" }
  const modelB = { providerID: "relay/a", id: "b" }
  await h2.fireContext(turns(10), modelA, "ses_1")
  await h2.fireContext(turns(10), modelB, "ses_1")
  await h2.fireResponse({ model: modelA, sessionID: "ses_1" })
  assert.deepEqual(await h2.fireRetry({ model: modelA, sessionID: "ses_1", attempt: 2 }), { retry: true, delay: 0 })
  await h2.fireContext(turns(10), modelA, "ses_1") // A's retry in flight (retried marker set for A)
  // Model B gets its own turn-limit 400 while A's retry is awaiting response
  await h2.fireResponse({ model: modelB, sessionID: "ses_1" })
  assert.deepEqual(
    await h2.fireRetry({ model: modelB, sessionID: "ses_1", attempt: 2 }),
    { retry: true, delay: 0 },
    "model B's turn-limit 400 must arm independently of model A's in-flight retry marker",
  )
  await h2.reg.dispose()
})

test("emergency fold refusal leaves draft untouched and never crashes host context hook", async () => {
  const h = await setup(OPTS)
  await h.fireContext(turns(20))
  await h.fireResponse()
  assert.deepEqual(await h.fireRetry(), { retry: true, delay: 0 })

  // Deliberately malformed pairing (orphan tool result) triggers foldReplay refusal.
  const malformed: unknown[] = [
    { role: "tool", content: [{ type: "tool-result", id: "orphan" }] },
    ...turns(100),
  ]
  await h.fireContext(malformed)
  assert.ok(h.logs.some((l) => l.includes("emergency fold refused locally")))
  await h.reg.dispose()
})

test("partial hook registration failure disposes every hook that did register", async () => {
  const scenarios: Array<{ fail: string[]; expectDisposed: string[] }> = [
    { fail: ["retry"], expectDisposed: ["context", "http.response"] },
    { fail: ["http.response"], expectDisposed: ["context", "retry"] },
    { fail: ["context"], expectDisposed: ["http.response", "retry"] },
    { fail: ["context", "http.response"], expectDisposed: ["retry"] },
    { fail: ["context", "retry"], expectDisposed: ["http.response"] },
  ]
  for (const sc of scenarios) {
    const disposed: string[] = []
    const ctx = {
      session: {
        async hook(name: string) {
          if (sc.fail.includes(name)) {
            // Simulate a hook rejecting slightly later so all registrations settle before cleanup.
            await new Promise((r) => setTimeout(r, 5))
            throw new Error(`fail ${name}`)
          }
          await new Promise((r) => setTimeout(r, 1))
          return {
            async dispose() {
              await new Promise((r) => setTimeout(r, 20))
              disposed.push(name)
            },
          }
        },
        async compact() {},
      },
    }
    await assert.rejects(registerTurnCap(ctx as never, OPTS), /fail /)
    assert.deepEqual(disposed.sort(), sc.expectDisposed.sort(), `fail=${sc.fail.join(",")} cleanup mismatch`)
  }
})

function mulberry32(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

test("property: 400 randomized histories rescue once, fold tighter safely, never retry twice", async () => {
  const rand = mulberry32(0x5eed1234)
  let episodesRetried = 0
  let emergencyFoldsShrunk = 0

  for (let iter = 0; iter < 400; iter++) {
    const keepTurns = 4 + Math.floor(rand() * 20)
    const trigger = 95
    const nTurns = 40 + Math.floor(rand() * 140)
    const fanout = 1 + Math.floor(rand() * 3)
    const h = await setup({ ...OPTS, trigger, emergencyKeepTurns: keepTurns })

    const sid = `ses_prop_${iter}`
    // Fresh normal turn draft.
    const normalDraft = turns(nTurns, fanout)
    await h.fireContext(normalDraft, MODEL, sid)
    assertToolPairing(normalDraft)

    const beforeEmergency = turns(nTurns, fanout)
    const beforeRuns = countTurnRuns(beforeEmergency)
    await h.fireContext(beforeEmergency, MODEL, sid)

    // Relay unexpectedly rejects with turn-limit 400 (count drift).
    await h.fireResponse({ sessionID: sid })
    const decision = await h.fireRetry({ sessionID: sid, attempt: 2 })
    assert.deepEqual(decision, { retry: true, delay: 0 }, `iter ${iter} must authorize first rescue`)
    episodesRetried++

    // Host retry pass re-runs context on fresh draft of nTurns.
    const retryDraft = turns(nTurns, fanout)
    await h.fireContext(retryDraft, MODEL, sid)
    assertToolPairing(retryDraft)
    const afterRuns = countTurnRuns(retryDraft)
    assert.ok(afterRuns < trigger, `iter ${iter}: after emergency fold runs ${afterRuns} must be < trigger ${trigger}`)
    if (afterRuns < beforeRuns) emergencyFoldsShrunk++

    // Retry gets 400 again -> no second retry.
    await h.fireResponse({ sessionID: sid })
    const d2 = await h.fireRetry({ sessionID: sid, attempt: 3 })
    assert.deepEqual(d2, { retry: false }, `iter ${iter}: must never retry twice`)
    await h.reg.dispose()
  }

  assert.equal(episodesRetried, 400, "every simulated turn-limit episode must produce one authorized retry")
  assert.ok(emergencyFoldsShrunk > 300, `emergency fold must actually shrink drafts in most cases, shrank=${emergencyFoldsShrunk}`)
})
