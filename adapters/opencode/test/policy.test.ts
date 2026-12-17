import { test } from "node:test"
import assert from "node:assert/strict"
import { isHumanUserRow, isOverBudget, replyCount, trimToBudget } from "../src/policy.ts"
import { assistant, call, result, syntheticUser, text, user } from "./fixtures.ts"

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

test("isOverBudget: default trigger applies when omitted", () => {
  assert.equal(isOverBudget(94), false)
  assert.equal(isOverBudget(95), true)
})

test("isHumanUserRow: plain user text is human", () => {
  assert.equal(isHumanUserRow(user("please fix the bug")), true)
})

test("isHumanUserRow: attachment-only user row stays an anchor", () => {
  assert.equal(isHumanUserRow({ role: "user", content: [{ type: "image" }] }), true)
})

test("isHumanUserRow: known synthetic projections are not human", () => {
  assert.equal(isHumanUserRow(syntheticUser("<conversation-checkpoint>\nsummary")), false)
  assert.equal(isHumanUserRow(syntheticUser('<background-result kind="shell">\nbody')), false)
  assert.equal(isHumanUserRow(syntheticUser('<skill_content name="demo">\nbody')), false)
  assert.equal(
    isHumanUserRow(syntheticUser("The following shell command was executed by the user:\n\nCommand:\nls")),
    false,
  )
  assert.equal(isHumanUserRow(syntheticUser("The working directory has been changed to /tmp")), false)
  assert.equal(isHumanUserRow(syntheticUser("User shell command failed to start:\nls")), false)
})

test("trimToBudget: under trigger leaves messages alone", () => {
  const messages = [user(), assistant(text())]
  assert.deepEqual(trimToBudget(messages, 95), { cut: 0, blocked: false })
})

test("trimToBudget: default trigger applies when omitted", () => {
  const messages = [user("only ask"), ...Array.from({ length: 95 }, () => assistant(text()))]
  assert.equal(trimToBudget(messages).blocked, true)
})

test("trimToBudget: drops the oldest prefix until the tail fits", () => {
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

test("trimToBudget: a trailing synthetic user row does not become the human anchor", () => {
  const messages = [
    user("REAL HUMAN ASK"),
    ...Array.from({ length: 100 }, () => assistant(text())),
    syntheticUser("<conversation-checkpoint>\nsummary"),
  ]
  assert.deepEqual(trimToBudget(messages, 95), { cut: 0, blocked: true })
})

test("trimToBudget: keeps the human ask when it is recent", () => {
  const messages = [
    ...Array.from({ length: 60 }, () => assistant(text())),
    user("REAL HUMAN ASK"),
    ...Array.from({ length: 40 }, () => assistant(text())),
  ]
  const trimmed = trimToBudget(messages, 95)
  assert.equal(trimmed.blocked, false)
  assert.ok(trimmed.cut > 0)
  const tail = messages.slice(trimmed.cut)
  assert.ok(replyCount(tail) < 95)
  assert.ok(tail.some((row) => isHumanUserRow(row)))
})
