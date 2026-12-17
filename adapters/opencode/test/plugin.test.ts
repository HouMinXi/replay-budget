import { test } from "node:test"
import assert from "node:assert/strict"
import { registerTurnCap } from "../src/plugin.ts"
import { replyCount } from "../src/policy.ts"
import { assistant, call, syntheticUser, text, user } from "./fixtures.ts"

const MODEL = { providerID: "oneapi", id: "yinhe-thinking" }

function harness(options, { compact, events } = {}) {
  const compactCalls = []
  const logs = []
  let handler
  let disposeCalls = 0
  let aborted = false
  const ctx = {
    options,
    session: {
      async hook(name, callback) {
        assert.equal(name, "context")
        handler = callback
        return {
          dispose: async () => {
            disposeCalls += 1
            handler = undefined
          },
        }
      },
      async compact(input) {
        compactCalls.push(input)
        if (compact) return compact(input)
        return { type: "compaction" }
      },
    },
  }
  let pushEvent
  if (events !== undefined) {
    const queue = [...events]
    let wake = null
    ctx.event = {
      subscribe: ({ signal }) => ({
        async *[Symbol.asyncIterator]() {
          signal.addEventListener(
            "abort",
            () => {
              aborted = true
              wake?.()
            },
            { once: true },
          )
          while (!signal.aborted) {
            if (queue.length > 0) {
              yield queue.shift()
              continue
            }
            await new Promise((resolve) => {
              wake = resolve
            })
            wake = null
          }
        },
      }),
    }
    pushEvent = (event) => {
      queue.push(event)
      wake?.()
    }
  }
  const logger = { info: (...args) => logs.push(args.join(" ")), warn: (...args) => logs.push(args.join(" ")) }
  return {
    ctx,
    compactCalls,
    logs,
    logger,
    fire: (event) => handler(event),
    hasHandler: () => Boolean(handler),
    disposeCalls: () => disposeCalls,
    isAborted: () => aborted,
    pushEvent: (event) => pushEvent?.(event),
  }
}

test("below trigger: no compaction request", async () => {
  const h = harness({ trigger: 95, providerIDs: ["oneapi"] })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = Array.from({ length: 94 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: MODEL, messages })
  assert.equal(h.compactCalls.length, 0)
})

test("at trigger: requests compaction once per cooldown", async () => {
  const h = harness({ trigger: 95, providerIDs: ["oneapi"], cooldownMs: 30_000 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = Array.from({ length: 95 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: MODEL, messages })
  await h.fire({ sessionID: "ses_a", model: MODEL, messages })
  assert.deepEqual(h.compactCalls, [{ sessionID: "ses_a" }])
})

test("drops below trigger then rises again: requests again", async () => {
  const h = harness({ trigger: 95, providerIDs: ["oneapi"], cooldownMs: 30_000 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const over = Array.from({ length: 95 }, () => assistant(text()))
  const under = Array.from({ length: 10 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: over })
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: under })
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: over })
  assert.equal(h.compactCalls.length, 2)
})

test("hard cap: trims oldest outbound messages to fit the trigger", async () => {
  const h = harness({ trigger: 95, hardCap: 100, providerIDs: ["oneapi"] })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = [user("old")]
  for (let i = 0; i < 50; i += 1) messages.push(assistant(call(`a${i}`), call(`b${i}`)))
  messages.push(user("recent"), assistant(text("last")))
  assert.equal(replyCount(messages), 101)

  await h.fire({ sessionID: "ses_a", model: MODEL, messages })

  assert.ok(replyCount(messages) < 95)
  assert.equal(messages[messages.length - 1].role, "assistant")
  assert.ok(messages.some((row) => row.role === "user"))
  assert.equal(h.compactCalls.length, 1)
})

test("hard cap with guard off: leaves messages alone", async () => {
  const h = harness({ trigger: 95, hardCap: 100, guard: "off", providerIDs: ["oneapi"] })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = [user("old")]
  for (let i = 0; i < 50; i += 1) messages.push(assistant(call(`a${i}`), call(`b${i}`)))
  messages.push(user("recent"), assistant(text("last")))
  const before = replyCount(messages)

  await h.fire({ sessionID: "ses_a", model: MODEL, messages })

  assert.equal(replyCount(messages), before)
  assert.equal(h.compactCalls.length, 1)
})

test("provider filter: unpoliced routes are untouched", async () => {
  const h = harness({ trigger: 95, providerIDs: ["oneapi"] })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = Array.from({ length: 100 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: { providerID: "kimi-1", id: "kimi-for-coding" }, messages })
  assert.equal(h.compactCalls.length, 0)
  assert.equal(replyCount(messages), 100)
})

test("unpoliced route clears stale session state", async () => {
  const h = harness({ trigger: 95, providerIDs: ["oneapi"], cooldownMs: 30_000 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const over = Array.from({ length: 95 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: over })
  await h.fire({ sessionID: "ses_a", model: { providerID: "kimi-1", id: "kimi-for-coding" }, messages: over })
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: over })
  assert.equal(h.compactCalls.length, 2)
})

test("missing model with an allowlist stays policed", async () => {
  const h = harness({ trigger: 95, providerIDs: ["oneapi"] })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = Array.from({ length: 95 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", messages })
  assert.equal(h.compactCalls.length, 1)
})

test("disabled: registers no hook", async () => {
  const h = harness({ enabled: false })
  await registerTurnCap(h.ctx, undefined, h.logger)
  assert.equal(h.hasHandler(), false)
  assert.equal(h.compactCalls.length, 0)
})

test("no allowlist: stays idle and warns", async () => {
  const h = harness({ trigger: 95 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  assert.equal(h.hasHandler(), false)
  assert.ok(h.logs.some((line) => line.includes("stays idle")))
})

test("blocked trim: leaves messages untouched and logs a warning", async () => {
  const h = harness({ trigger: 95, hardCap: 100, providerIDs: ["oneapi"] })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const calls = Array.from({ length: 100 }, (_, i) => call(`c${i}`))
  const messages = [user("only ask"), assistant(...calls)]
  const before = replyCount(messages)

  await h.fire({ sessionID: "ses_a", model: MODEL, messages })

  assert.equal(replyCount(messages), before)
  assert.ok(h.logs.some((line) => line.includes("cannot be trimmed")))
})

test("compact failure: warns, still trims, and retries on the next step", async () => {
  let fail = true
  const h = harness(
    { trigger: 95, hardCap: 100, providerIDs: ["oneapi"], cooldownMs: 30_000 },
    {
      compact: async () => {
        if (fail) throw new Error("compact unavailable")
        return { type: "compaction" }
      },
    },
  )
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = [user("old")]
  for (let i = 0; i < 50; i += 1) messages.push(assistant(call(`a${i}`), call(`b${i}`)))
  messages.push(user("recent"), assistant(text("last")))

  await h.fire({ sessionID: "ses_a", model: MODEL, messages })
  assert.ok(h.logs.some((line) => line.includes("compaction request failed")))
  assert.ok(replyCount(messages) < 95)

  fail = false
  const again = Array.from({ length: 95 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: again })
  assert.equal(h.compactCalls.length, 2)
})

test("dispose: forwards dispose and aborts the event stream", async () => {
  const h = harness({ trigger: 95, providerIDs: ["oneapi"] }, { events: [] })
  const registration = await registerTurnCap(h.ctx, undefined, h.logger)
  await registration.dispose()
  assert.equal(h.disposeCalls(), 1)
  assert.equal(h.hasHandler(), false)
  assert.equal(h.isAborted(), true)
})

test("trim log: repeated same cut logs once, resets after dropping below trigger", async () => {
  const h = harness({ trigger: 95, hardCap: 100, providerIDs: ["oneapi"], cooldownMs: 0 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const build = () => {
    const messages = [user("old")]
    for (let i = 0; i < 50; i += 1) messages.push(assistant(call(`a${i}`), call(`b${i}`)))
    messages.push(user("recent"), assistant(text("last")))
    return messages
  }
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: build() })
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: build() })
  assert.equal(h.logs.filter((line) => line.includes("trimmed")).length, 1)

  await h.fire({ sessionID: "ses_a", model: MODEL, messages: [user(), assistant(text())] })
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: build() })
  assert.equal(h.logs.filter((line) => line.includes("trimmed")).length, 2)
})

test("outer catch: malformed event does not throw and logs a warning", async () => {
  const h = harness({ trigger: 95, providerIDs: ["oneapi"] })
  await registerTurnCap(h.ctx, undefined, h.logger)
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: null })
  assert.ok(h.logs.some((line) => line.includes("context hook failed")))
})

test("session.deleted event clears session state", async () => {
  const h = harness({ trigger: 95, providerIDs: ["oneapi"], cooldownMs: 30_000 }, { events: [] })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const over = Array.from({ length: 95 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: over })
  h.pushEvent({ type: "session.deleted", data: { sessionID: "ses_a" } })
  await new Promise((resolve) => setTimeout(resolve, 5))
  await h.fire({ sessionID: "ses_a", model: MODEL, messages: over })
  assert.equal(h.compactCalls.length, 2)
})

test("synthetic user rows do not anchor the trim", async () => {
  const h = harness({ trigger: 95, hardCap: 100, providerIDs: ["oneapi"] })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = [
    user("REAL HUMAN ASK"),
    ...Array.from({ length: 100 }, () => assistant(text())),
    syntheticUser("<conversation-checkpoint>\nsummary"),
  ]
  const before = replyCount(messages)
  await h.fire({ sessionID: "ses_a", model: MODEL, messages })
  assert.equal(replyCount(messages), before)
  assert.ok(h.logs.some((line) => line.includes("cannot be trimmed")))
})
