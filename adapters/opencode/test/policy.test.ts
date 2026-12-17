import { test } from "node:test"
import assert from "node:assert/strict"
import { isOverBudget, replyCount, trimToBudget } from "../src/policy.ts"

const user = (text = "hi") => ({ role: "user", content: [{ type: "text", text }] })
const text = (value = "ok") => ({ type: "text", text: value })
const call = (id) => ({ type: "tool-call", id, name: "read", input: {} })
const result = (id) => ({ role: "tool", content: [{ type: "tool-result", id }] })
const assistant = (...parts) => ({ role: "assistant", content: parts })

test("replyCount: empty session is zero", () => {
  assert.equal(replyCount([]), 0)
})

test("replyCount: plain assistant message is one reply", () => {
  assert.equal(replyCount([assistant(text())]), 1)
})

test("replyCount: assistant with empty content is one reply", () => {
  assert.equal(replyCount([assistant()]), 1)
})

test("replyCount: parallel tool calls fan out", () => {
  assert.equal(replyCount([assistant(text(), call("a"), call("b"), call("c"))]), 3)
})

test("replyCount: tool results and user rows are not replies", () => {
  const messages = [user(), assistant(call("a"), call("b")), result("a"), result("b"), assistant(text())]
  assert.equal(replyCount(messages), 3)
})

test("replyCount: bare function_call row costs one", () => {
  assert.equal(replyCount([{ type: "function_call" }, { type: "function_call" }]), 2)
})

test("isOverBudget: boundary is inclusive", () => {
  assert.equal(isOverBudget(94, 95), false)
  assert.equal(isOverBudget(95, 95), true)
  assert.equal(isOverBudget(96, 95), true)
})

test("trimToBudget: under trigger leaves messages alone", () => {
  const messages = [user(), assistant(text())]
  assert.deepEqual(trimToBudget(messages, 95), { cut: 0, blocked: false })
})

test("trimToBudget: drops the oldest prefix until the tail fits", () => {
  // Each assistant costs 2 replies: 5 assistants = 10 replies.
  const messages = [
    user("start"),
    assistant(call("a"), call("b")),
    result("a"),
    result("b"),
    user("second"),
    assistant(call("c"), call("d")),
    result("c"),
    result("d"),
    assistant(text("done")),
  ]
  const trimmed = trimToBudget(messages, 4)
  assert.equal(trimmed.blocked, false)
  assert.ok(trimmed.cut > 0)
  const tail = messages.slice(trimmed.cut)
  assert.ok(replyCount(tail) < 4)
  assert.notEqual(tail[0].role, "tool")
  assert.ok(tail.some((row) => row.role === "user"))
  assert.equal(tail[tail.length - 1].role, "assistant")
})

test("trimToBudget: never drops the latest user instruction", () => {
  const messages = [user("only ask"), assistant(call("a"), call("b")), result("a"), result("b")]
  const trimmed = trimToBudget(messages, 2)
  assert.deepEqual(trimmed, { cut: 0, blocked: true })
})

test("trimToBudget: blocked when one reply alone exceeds the trigger", () => {
  const calls = Array.from({ length: 100 }, (_, i) => call(`c${i}`))
  const messages = [user(), assistant(...calls)]
  assert.deepEqual(trimToBudget(messages, 95), { cut: 0, blocked: true })
})

test("trimToBudget: can trim when there is no user row", () => {
  const messages = [
    assistant(call("a"), call("b")),
    result("a"),
    result("b"),
    assistant(text("last")),
  ]
  const trimmed = trimToBudget(messages, 2)
  assert.equal(trimmed.blocked, false)
  assert.equal(replyCount(messages.slice(trimmed.cut)), 1)
})
