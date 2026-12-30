import test from "node:test"
import assert from "node:assert/strict"
import { shrinkInputToBodyBudget } from "../src/fold.mjs"

function makeTurn(i, outputSize = 20_000) {
  return [
    { type: "reasoning", content: [{ type: "text", text: "think " + i }] },
    { type: "function_call", name: "exec_command", arguments: JSON.stringify({ cmd: "cat f" + i }), call_id: "c" + i },
    { type: "function_call_output", call_id: "c" + i, output: "line" + i + " content\n".repeat(Math.floor(outputSize / 14)) + "END_OF_" + i },
  ]
}

function buildConversation(turns, outputSize = 20_000) {
  return [
    { type: "additional_tools", role: "developer", tools: [{ name: "exec_command" }] },
    { type: "message", role: "developer", content: [{ type: "input_text", text: "system dev rules" }] },
    { type: "message", role: "user", content: [{ type: "input_text", text: "initial task instruction" }] },
    ...Array.from({ length: turns }, (_, i) => makeTurn(i + 1, outputSize)).flat(),
  ]
}

function oldRegionEndIndex(input, keepRecentTurns) {
  const total = input.length
  // Compute protectFrom using the same external rule (position of start of K-th-from-end model block):
  // find indices of model blocks via reasoning/run start markers from makeTurn
  const reasoningIdxs = input.map((it, idx) => (it && it.type === "reasoning" ? idx : -1)).filter((x) => x !== -1)
  if (reasoningIdxs.length <= keepRecentTurns) return 0
  return reasoningIdxs[reasoningIdxs.length - keepRecentTurns]
}

test("returns null when input serialized size is already within budget", () => {
  const input = buildConversation(5, 1000)
  assert.equal(shrinkInputToBodyBudget(input, { budgetBytes: 200_000, itemCapBytes: 4096, keepRecentTurns: 8 }) === null, true)
})

test("shrinks every eligible older output above cap while preserving pairing, structure and recent turns verbatim", () => {
  const input = buildConversation(30, 14_000)
  const budgetBytes = 180 * 1024
  const beforeBytes = Buffer.byteLength(JSON.stringify(input), "utf8")
  assert.ok(beforeBytes > budgetBytes)

  const r = shrinkInputToBodyBudget(input, { budgetBytes, itemCapBytes: 4096, keepRecentTurns: 4 })
  assert.ok(r, "expected non-null shrink result")
  assert.ok(r.truncatedCount > 0)
  assert.equal(r.beforeBytes, beforeBytes)
  const afterBytes = Buffer.byteLength(JSON.stringify(r.input), "utf8")
  assert.equal(r.afterBytes, afterBytes)
  assert.ok(afterBytes < beforeBytes)

  // Original input never mutated
  assert.ok(input.find((x) => x.type === "function_call_output").output.includes("line1 content"))

  // Same length and call pairing, order untouched
  assert.equal(r.input.length, input.length)
  const calls = r.input.filter((x) => x.type === "function_call")
  const outs = r.input.filter((x) => x.type === "function_call_output")
  assert.equal(calls.length, outs.length)
  for (let i = 0; i < calls.length; i++) assert.equal(calls[i].call_id, outs[i].call_id)

  // Head items verbatim
  assert.deepEqual(r.input[0], input[0])
  assert.deepEqual(r.input[1], input[1])
  assert.deepEqual(r.input[2], input[2])

  // Last 4 model turns (27..30) untouched verbatim
  for (let t = 27; t <= 30; t++) {
    const orig = input.find((x) => x.type === "function_call_output" && x.call_id === "c" + t)
    const got = r.input.find((x) => x.type === "function_call_output" && x.call_id === "c" + t)
    assert.equal(got.output, orig.output, `recent turn ${t} must be untouched`)
  }

  // ALL older turns 1..26 outputs (>cap) are now strictly below itemCapBytes with marker present
  for (let t = 1; t <= 26; t++) {
    const got = r.input.find((x) => x.type === "function_call_output" && x.call_id === "c" + t)
    assert.ok(Buffer.byteLength(got.output, "utf8") < 4096, `older turn ${t} below cap`)
    assert.ok(got.output.includes("shortened from"), `older turn ${t} has marker`)
    assert.ok(got.output.includes("re-read the file"), `older turn ${t} actionable marker`)
  }

  // Identical input+options re-run on result returns null (strict idempotency)
  assert.equal(shrinkInputToBodyBudget(r.input, { budgetBytes, itemCapBytes: 4096, keepRecentTurns: 4 }) === null, true)
})

test("cross-turn prefix stability: appending new turns only changes the boundary band near tail, never the older prefix", () => {
  const opts = { budgetBytes: 180 * 1024, itemCapBytes: 4096, keepRecentTurns: 6 }
  const turn1 = buildConversation(40, 16_000)
  const r1 = shrinkInputToBodyBudget(turn1, opts)
  assert.ok(r1, "r1 must be non-null")

  // Simulate next turns appended by the client on top of r1.input:
  // Add 4 NEW large tool turns (ids 1001..1004) to push length and trigger budget again.
  const appended = []
  for (let k = 1; k <= 4; k++) {
    const base = makeTurn(1000 + k, 18_000)
    appended.push(...base)
  }
  const extended = [...r1.input, ...appended]
  assert.ok(Buffer.byteLength(JSON.stringify(extended), "utf8") > opts.budgetBytes, "extended must be over budget")

  const r2 = shrinkInputToBodyBudget(extended, opts)
  assert.ok(r2, "r2 must be non-null (never skip assertion on falsy)")

  // Prefix before r1's protected tail (older boundary of r1) must be byte-identical in r2!
  const r1ProtectFrom = oldRegionEndIndex(r1.input, opts.keepRecentTurns)
  assert.ok(r1ProtectFrom > 20, "r1 should have a substantial older prefix")
  for (let i = 0; i < r1ProtectFrom; i++) {
    assert.deepEqual(r2.input[i], r1.input[i], `item ${i} in older prefix must be byte-identical across turns`)
  }
  // In particular, EVERY item that was shrunk in r1 has the exact same output in r2
  for (const it of r1.input) {
    if (it.type === "function_call_output" && Buffer.byteLength(it.output, "utf8") < opts.itemCapBytes) {
      const match = r2.input.find((x) => x.type === "function_call_output" && x.call_id === it.call_id)
      assert.equal(match.output, it.output, `previously shrunk output ${it.call_id} never rewritten`)
    }
  }
})

test("UTF-8 multibyte boundaries stay valid and below itemCapBytes including minimum 1024 cap", () => {
  const item = { type: "function_call_output", call_id: "u1", output: "\u6c49\u5b57\u6d4b\u8bd5abc\u{1F680}".repeat(4000) }
  for (const cap of [1024, 4096]) {
    const input = [item, ...buildConversation(20, 15_000)]
    const r = shrinkInputToBodyBudget(input, { budgetBytes: 180 * 1024, itemCapBytes: cap, keepRecentTurns: 4 })
    assert.ok(r)
    const out = r.input[0].output
    assert.ok(!out.includes("\uFFFD"), "no replacement character from broken UTF-8 slice")
    assert.ok(Buffer.byteLength(out, "utf8") < cap)
    assert.ok(out.includes("shortened from"), `marker survives at cap ${cap}`)
  }
})

test("parameter validation throws consistently for invalid budgetBytes, itemCapBytes and keepRecentTurns", () => {
  const input = buildConversation(30, 20_000)
  assert.equal(shrinkInputToBodyBudget("not-array", { budgetBytes: 1000 }) === null, true)
  assert.equal(shrinkInputToBodyBudget([], { budgetBytes: 1000 }) === null, true)
  assert.throws(() => shrinkInputToBodyBudget(input, { budgetBytes: 0 }), /budgetBytes must be a positive integer/)
  assert.throws(() => shrinkInputToBodyBudget(input, { budgetBytes: -5 }), /budgetBytes must be a positive integer/)
  assert.throws(() => shrinkInputToBodyBudget(input, { budgetBytes: 1000, itemCapBytes: 512 }), /itemCapBytes must be an integer >= 1024/)
  assert.throws(() => shrinkInputToBodyBudget(input, { budgetBytes: 1000, itemCapBytes: 4096, keepRecentTurns: -1 }), /keepRecentTurns must be a non-negative integer/)

  // Large itemCapBytes above every item's size -> no eligible candidates -> returns null
  assert.equal(shrinkInputToBodyBudget(buildConversation(30, 20_000), { budgetBytes: 10_000, itemCapBytes: 1024 * 1024, keepRecentTurns: 8 }) === null, true)

  // Non-string outputs are left untouched
  const arrOut = Array.from({ length: 30 }, (_, i) => [
    { type: "function_call", name: "t", arguments: "{}", call_id: "k" + i },
    { type: "function_call_output", call_id: "k" + i, output: [{ type: "input_text", text: "big text " + "x".repeat(9000) }] },
  ]).flat()
  assert.equal(shrinkInputToBodyBudget(arrOut, { budgetBytes: 180 * 1024, itemCapBytes: 4096, keepRecentTurns: 8 }) === null, true)
})

test("handles conversations with no model blocks (pure messages) without crashing", () => {
  const input = Array.from({ length: 50 }, (_, i) => ({
    type: "message",
    role: "user",
    content: [{ type: "input_text", text: "user message " + i + " " + "z".repeat(10_000) }],
  }))
  assert.equal(shrinkInputToBodyBudget(input, { budgetBytes: 50_000, itemCapBytes: 4096, keepRecentTurns: 8 }) === null, true)
})

test("never touches protected recent turns even when they alone exceed budget", () => {
  const input = buildConversation(20, 20_000)
  const opts = { budgetBytes: 120 * 1024, itemCapBytes: 4096, keepRecentTurns: 12 }
  const r = shrinkInputToBodyBudget(input, opts)
  assert.ok(r && r.truncatedCount > 0)
  for (let t = 9; t <= 20; t++) {
    const orig = input.find((x) => x.type === "function_call_output" && x.call_id === "c" + t)
    const got = r.input.find((x) => x.type === "function_call_output" && x.call_id === "c" + t)
    assert.equal(got.output, orig.output, `protected turn ${t} must stay verbatim even when tail is large`)
  }
  assert.equal(shrinkInputToBodyBudget(r.input, opts) === null, true, "already-shrunk old items never re-truncated -> null")
})

test("keepRecentTurns: 0 and custom_tool_call_output shrink correctly", () => {
  const input = [
    { type: "message", role: "user", content: [{ type: "input_text", text: "task" }] },
  ]
  for (let i = 1; i <= 20; i++) {
    input.push({ type: "custom_tool_call", name: "apply", input: "{}", call_id: "ct" + i })
    input.push({ type: "custom_tool_call_output", call_id: "ct" + i, output: "patch " + "y".repeat(12_000) })
  }
  const r = shrinkInputToBodyBudget(input, { budgetBytes: 80 * 1024, itemCapBytes: 4096, keepRecentTurns: 0 })
  assert.ok(r)
  const outs = r.input.filter((x) => x.type === "custom_tool_call_output")
  assert.equal(outs.length, 20)
  for (const o of outs) assert.ok(Buffer.byteLength(o.output, "utf8") < 4096, "all old custom outputs shrink when keepRecentTurns=0")
  // Custom call items preserved
  assert.equal(r.input.filter((x) => x.type === "custom_tool_call").length, 20)
  assert.equal(shrinkInputToBodyBudget(r.input, { budgetBytes: 80 * 1024, itemCapBytes: 4096, keepRecentTurns: 0 }) === null, true)
})

test("below budgetBytes returns null even when old blocks and itemCap conditions are met (BM1 gate)", () => {
  const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "task" }] }]
  for (let i = 1; i <= 5; i++) {
    input.push({ type: "function_call", name: "exec", arguments: "{}", call_id: "k" + i })
    input.push({ type: "function_call_output", call_id: "k" + i, output: i === 1 ? "Q".repeat(2000) : "R".repeat(400) })
  }
  assert.ok(Buffer.byteLength(JSON.stringify(input), "utf8") < 50_000)
  assert.equal(shrinkInputToBodyBudget(input, { budgetBytes: 50_000, itemCapBytes: 1024, keepRecentTurns: 2 }) === null, true)
})

test("when totalBlocks < keepRecentTurns all outputs are protected even if huge (BM2 guard)", () => {
  const input = buildConversation(3, 20_000)
  assert.equal(shrinkInputToBodyBudget(input, { budgetBytes: 40_000, itemCapBytes: 4096, keepRecentTurns: 8 }) === null, true)
})

test("outputs below itemCapBytes are never touched even when conversation is over budget", () => {
  const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "task" }] }]
  for (let i = 1; i <= 30; i++) {
    input.push({ type: "function_call", name: "exec", arguments: "{}", call_id: "s" + i })
    // Small outputs (1,500 bytes each) < itemCapBytes 4KB, but 30 of them exceed budget 40KB
    input.push({ type: "function_call_output", call_id: "s" + i, output: "small " + "w".repeat(1_500) })
  }
  assert.ok(Buffer.byteLength(JSON.stringify(input), "utf8") > 40_000)
  assert.equal(shrinkInputToBodyBudget(input, { budgetBytes: 40_000, itemCapBytes: 4096, keepRecentTurns: 2 }) === null, true)
})
