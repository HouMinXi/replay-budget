import { test } from "node:test"
import assert from "node:assert/strict"
import { registerTurnCap } from "../src/plugin.ts"
import { replyCount } from "../src/policy.ts"

const user = (text = "hi") => ({ role: "user", content: [{ type: "text", text }] })
const call = (id) => ({ type: "tool-call", id, name: "read", input: {} })
const text = (value = "ok") => ({ type: "text", text: value })
const assistant = (...parts) => ({ role: "assistant", content: parts })

function harness(options) {
  const compactCalls = []
  const logs = []
  let handler
  const ctx = {
    options,
    session: {
      async hook(name, callback) {
        assert.equal(name, "context")
        handler = callback
        return { dispose: async () => { handler = undefined } }
      },
      async compact(input) {
        compactCalls.push(input)
        return { type: "compaction" }
      },
    },
  }
  const logger = { info: (...args) => logs.push(args.join(" ")), warn: (...args) => logs.push(args.join(" ")) }
  return { ctx, compactCalls, logs, logger, fire: (event) => handler(event), hasHandler: () => Boolean(handler) }
}

test("below trigger: no compaction request", async () => {
  const h = harness({ trigger: 95 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = Array.from({ length: 94 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: { providerID: "oneapi", id: "yinhe-thinking" }, messages })
  assert.equal(h.compactCalls.length, 0)
})

test("at trigger: requests compaction once per cooldown", async () => {
  const h = harness({ trigger: 95, cooldownMs: 30_000 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = Array.from({ length: 95 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: { providerID: "oneapi", id: "yinhe-thinking" }, messages })
  await h.fire({ sessionID: "ses_a", model: { providerID: "oneapi", id: "yinhe-thinking" }, messages })
  assert.deepEqual(h.compactCalls, [{ sessionID: "ses_a" }])
})

test("drops below trigger then rises again: requests again", async () => {
  const h = harness({ trigger: 95, cooldownMs: 30_000 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const over = Array.from({ length: 95 }, () => assistant(text()))
  const under = Array.from({ length: 10 }, () => assistant(text()))
  await h.fire({ sessionID: "ses_a", model: { providerID: "oneapi", id: "yinhe-thinking" }, messages: over })
  await h.fire({ sessionID: "ses_a", model: { providerID: "oneapi", id: "yinhe-thinking" }, messages: under })
  await h.fire({ sessionID: "ses_a", model: { providerID: "oneapi", id: "yinhe-thinking" }, messages: over })
  assert.equal(h.compactCalls.length, 2)
})

test("hard cap: trims oldest outbound messages to fit the trigger", async () => {
  const h = harness({ trigger: 95, hardCap: 100 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = [user("old")]
  for (let i = 0; i < 50; i += 1) messages.push(assistant(call(`a${i}`), call(`b${i}`)))
  messages.push(user("recent"), assistant(text("last")))
  assert.equal(replyCount(messages), 101)

  await h.fire({ sessionID: "ses_a", model: { providerID: "oneapi", id: "yinhe-thinking" }, messages })

  assert.ok(replyCount(messages) < 95)
  assert.equal(messages[messages.length - 1].role, "assistant")
  assert.ok(messages.some((row) => row.role === "user"))
  assert.equal(h.compactCalls.length, 1)
})

test("hard cap with guard off: leaves messages alone", async () => {
  const h = harness({ trigger: 95, hardCap: 100, guard: "off" })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const messages = [user("old")]
  for (let i = 0; i < 50; i += 1) messages.push(assistant(call(`a${i}`), call(`b${i}`)))
  messages.push(user("recent"), assistant(text("last")))
  const before = replyCount(messages)

  await h.fire({ sessionID: "ses_a", model: { providerID: "oneapi", id: "yinhe-thinking" }, messages })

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

test("disabled: registers no hook", async () => {
  const h = harness({ enabled: false })
  await registerTurnCap(h.ctx, undefined, h.logger)
  assert.equal(h.hasHandler(), false)
  assert.equal(h.compactCalls.length, 0)
})

test("blocked trim: leaves messages untouched and logs a warning", async () => {
  const h = harness({ trigger: 95, hardCap: 100 })
  await registerTurnCap(h.ctx, undefined, h.logger)
  const calls = Array.from({ length: 100 }, (_, i) => call(`c${i}`))
  const messages = [user("only ask"), assistant(...calls)]
  const before = replyCount(messages)

  await h.fire({ sessionID: "ses_a", model: { providerID: "oneapi", id: "yinhe-thinking" }, messages })

  assert.equal(replyCount(messages), before)
  assert.ok(h.logs.some((line) => line.includes("cannot be trimmed")))
})
