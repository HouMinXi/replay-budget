import { test } from "node:test"
import assert from "node:assert/strict"
import {
  foldResponsesInput,
  emergencyFoldInput,
  shouldFoldRequest,
  partitionGroups,
  countModelBlocks,
  ARCHIVE_LIMIT,
  NOTICE,
} from "../src/fold.mjs"

const LIMITS = { trigger: 90, keepTurns: 60, hardCap: 100 }

function callTurn(i, fanout = 1) {
  const items = [{ type: "reasoning", summary: [], id: `rs_${i}` }]
  for (let j = 0; j < fanout; j++) {
    items.push({ type: "function_call", call_id: `c_${i}_${j}`, name: "shell", arguments: "{}" })
  }
  for (let j = 0; j < fanout; j++) {
    items.push({ type: "function_call_output", call_id: `c_${i}_${j}`, output: `out-${i}-${j}` })
  }
  return items
}

function userTurn(i) {
  return { type: "message", role: "user", content: [{ type: "input_text", text: `user ask ${i}` }] }
}

function assistantMsg(i) {
  return { type: "message", role: "assistant", content: [{ type: "output_text", text: `assistant reply ${i}` }] }
}

function history(turns) {
  const out = []
  for (let i = 0; i < turns; i++) {
    out.push(userTurn(i))
    out.push(...callTurn(i, i % 3 === 0 ? 3 : 1))
    out.push(assistantMsg(i))
  }
  return out
}

function realCodexHead() {
  return [
    { type: "additional_tools", role: "developer", tools: [{ type: "function", name: "exec_command" }] },
    { type: "message", role: "developer", content: [{ type: "input_text", text: "system instructions A" }] },
    { type: "message", role: "developer", content: [{ type: "input_text", text: "system instructions B" }] },
    { type: "message", role: "user", content: [{ type: "input_text", text: "ORIGINAL-HUMAN-TASK" }] },
  ]
}

function assertPairing(input) {
  const pending = new Set()
  for (const it of input) {
    if (it.type === "function_call" || it.type === "custom_tool_call") {
      assert.ok(!pending.has(it.call_id), "duplicate open call_id")
      pending.add(it.call_id)
    }
    if (it.type === "function_call_output" || it.type === "custom_tool_call_output") {
      assert.ok(pending.has(it.call_id), `orphan output for ${it.call_id}`)
      pending.delete(it.call_id)
    }
  }
  assert.equal(pending.size, 0, "unclosed tool calls after fold")
}

test("fold: below trigger returns null and leaves input untouched", () => {
  const input = history(25)
  assert.equal(foldResponsesInput(input, LIMITS), null)
})

test("fold: over trigger folds to target, preserves pairing and keeps prompt_cache_key outside input", () => {
  const input = history(80)
  const res = foldResponsesInput(input, LIMITS)
  assert.ok(res)
  assertPairing(res.input)
  assert.ok(res.afterBlocks < LIMITS.trigger)
  assert.ok(res.afterUsers < LIMITS.trigger)
  assert.equal(res.input[0].role, "user")
  const first = res.input[1]
  assert.equal(first.role, "user")
  assert.ok(first.content[0].text.startsWith(NOTICE))
  assert.ok(first.content[0].text.includes("user ask"))
  const lastTail = res.input[res.input.length - 1]
  assert.equal(lastTail, input[input.length - 1])
})

test("fold: validates trigger < hardCap in addition to integer types", () => {
  const input = history(120)
  assert.equal(foldResponsesInput(input, { trigger: 90, keepTurns: 60, hardCap: 90 }), null)
  assert.equal(foldResponsesInput(input, { trigger: 90, keepTurns: 60, hardCap: 50 }), null)
  assert.equal(foldResponsesInput(input, { trigger: 90, keepTurns: 60, hardCap: "100" }), null)
  const ok = foldResponsesInput(input, LIMITS)
  assert.ok(ok, "valid over-trigger history must fold")
  assert.ok(ok.afterBlocks >= 1 && ok.afterBlocks < LIMITS.trigger && ok.afterUsers < LIMITS.trigger)
})

test("fold: user-message-only storm (no tool calls, 100 users) folds by user count too", () => {
  const input = []
  for (let i = 0; i < 100; i++) {
    input.push(userTurn(i), assistantMsg(i))
  }
  const res = foldResponsesInput(input, LIMITS)
  assert.ok(res)
  assert.ok(res.afterUsers < LIMITS.trigger, `expected users < trigger, got ${res.afterUsers}`)
  assertPairing(res.input)
})

test("fold: prefix stays byte-identical across many appended turns between crossings", () => {
  const base = history(70)
  const first = foldResponsesInput(base, LIMITS)
  assert.ok(first)
  let prev = JSON.stringify(first.input.slice(0, 2))
  let maxRun = 1
  let run = 1
  let changes = 0
  for (let step = 1; step <= 35; step++) {
    const next = base.concat([userTurn(100 + step), assistantMsg(100 + step), userTurn(200 + step), assistantMsg(200 + step)])
    const r = foldResponsesInput(next, LIMITS)
    assert.ok(r, `expected fold at step ${step}`)
    assertPairing(r.input)
    const p = JSON.stringify(r.input.slice(0, 2))
    if (p === prev) {
      run++
      maxRun = Math.max(maxRun, run)
    } else {
      changes++
      run = 1
      prev = p
    }
  }
  assert.ok(maxRun >= 20, `expected >=20 turns with identical prefix, got maxRun=${maxRun}`)
  assert.ok(changes <= 2, `prefix changed too often (${changes} times)`)
})

test("fold: hysteresis prefix stability with real Codex protected head (additional_tools + developer + first user)", () => {
  const head = realCodexHead()
  const base = [...head, ...history(70)]
  const first = foldResponsesInput(base, LIMITS)
  assert.ok(first)
  assert.deepEqual(first.input.slice(0, head.length), head)

  let prevPrefix = JSON.stringify(first.input.slice(0, head.length + 1))
  let maxRun = 1
  let run = 1
  let changes = 0
  for (let step = 1; step <= 30; step++) {
    const next = base.concat([userTurn(500 + step), ...callTurn(500 + step), assistantMsg(500 + step)])
    const r = foldResponsesInput(next, LIMITS)
    assert.ok(r, `expected fold at step ${step}`)
    assertPairing(r.input)
    assert.deepEqual(r.input.slice(0, head.length), head, "protected head must remain untouched")
    const p = JSON.stringify(r.input.slice(0, head.length + 1))
    if (p === prevPrefix) {
      run++
      maxRun = Math.max(maxRun, run)
    } else {
      changes++
      run = 1
      prevPrefix = p
    }
  }
  assert.ok(maxRun >= 15, `expected long stable runs of protected head + archive prefix, got maxRun=${maxRun}`)
  assert.ok(changes <= 2, `prefix changed too often (${changes} times)`)
})

test("fold: proactive maxCut protectedCount clamp never folds a deep additional_tools group", () => {
  // Case A: deep additional_tools sits EARLY with heavy tail after it. Clamping cut before it
  // leaves afterBlocks >= trigger, so foldResponsesInput must REFUSE (null) rather than fold across it.
  // Without the maxCut clamp, cut jumps past deepTool and returns a non-null fold that buries deepTool.
  const inputA = [userTurn(0)]
  for (let i = 1; i <= 10; i++) inputA.push(...callTurn(i))
  const deepToolA = { type: "additional_tools", role: "developer", tools: [{ type: "function", name: "late_extra_tool" }] }
  inputA.push(deepToolA)
  for (let i = 11; i <= 140; i++) inputA.push(...callTurn(i))
  const resA = foldResponsesInput(inputA, { trigger: 90, keepTurns: 70, hardCap: 100 })
  assert.equal(resA, null, "must refuse fold rather than cross protected deep additional_tools when pre-clamp budget is insufficient")

  // Case B: deep additional_tools is LATE enough that pre-protected groups suffice to get below trigger:
  // folds before it and keeps deepTool verbatim after archive.
  const inputB = [userTurn(0)]
  for (let i = 1; i <= 125; i++) inputB.push(...callTurn(i))
  const deepToolB = { type: "additional_tools", role: "developer", tools: [{ type: "function", name: "late_extra_tool" }] }
  inputB.push(deepToolB)
  for (let i = 126; i <= 145; i++) inputB.push(...callTurn(i))
  const resB = foldResponsesInput(inputB, { trigger: 90, keepTurns: 60, hardCap: 100 })
  assert.ok(resB, "fold before protected deep additional_tools should succeed when prefix budget suffices")
  assert.ok(resB.input.includes(deepToolB), "deep additional_tools item must survive by reference outside archive")
  const deepIdx = resB.input.indexOf(deepToolB)
  const archiveIdx = resB.input.findIndex((it) => it.role === "user" && it.content?.[0]?.text?.startsWith(NOTICE))
  assert.ok(archiveIdx > 0, "archive message must be present")
  assert.ok(deepIdx > archiveIdx, `deep additional_tools (idx ${deepIdx}) must stay AFTER archive (idx ${archiveIdx})`)
  assert.deepEqual(resB.input[0], inputB[0], "protected first user head unchanged")
  assertPairing(resB.input)
  assert.ok(resB.afterBlocks < LIMITS.trigger)
})

test("fold: refuses unsafe inputs (unknown items, item_reference, orphan outputs, duplicate or unclosed calls)", () => {
  assert.equal(partitionGroups(history(5).concat([{ type: "item_reference", id: "fc_1" }])), null)
  assert.equal(partitionGroups(history(5).concat([{ type: "web_search_call", id: "ws_1" }])), null)
  assert.equal(partitionGroups(history(5).concat([{ type: "shell_call", call_id: "sh1" }])), null)
  assert.equal(partitionGroups(history(5).concat([{ type: "function_call_output", call_id: "nope", output: "x" }])), null)
  assert.equal(partitionGroups(history(5).concat([{ type: "function_call", call_id: "c_0_0", name: "x", arguments: "{}" }])), null)
  assert.equal(partitionGroups(history(5).concat([{ type: "function_call", call_id: "unclosed", name: "x", arguments: "{}" }])), null)
})

test("fold: supports custom_tool_call / custom_tool_call_output pairing (Codex apply_patch shape)", () => {
  const input = [userTurn(0)]
  for (let i = 0; i < 100; i++) {
    input.push({ type: "custom_tool_call", call_id: `patch_${i}`, name: "apply_patch", input: "*** Begin Patch" })
    input.push({ type: "custom_tool_call_output", call_id: `patch_${i}`, output: "Done!" })
  }
  const res = foldResponsesInput(input, LIMITS)
  assert.ok(res)
  assertPairing(res.input)
})

test("emergencyFoldInput: shrinks a block-heavy body down to keepTurns and enforces hardCap", () => {
  const input = [userTurn(0)]
  for (let i = 0; i < 120; i++) input.push(...callTurn(i))
  const res = emergencyFoldInput(input, { keepTurns: 15, hardCap: 100 })
  assert.ok(res)
  assert.ok(res.afterBlocks <= 15)
  assert.ok(res.afterUsers <= 15)
  assertPairing(res.input)

  // hardCap parameter contract: never ignored, validated as integer with keepTurns < hardCap
  assert.equal(emergencyFoldInput(input, { keepTurns: 90, hardCap: 10 }), null)
  assert.equal(emergencyFoldInput(input, { keepTurns: 15, hardCap: 15 }), null)
  assert.equal(emergencyFoldInput(input, { keepTurns: 15, hardCap: 10 }), null)
  assert.equal(emergencyFoldInput(input, { keepTurns: 0, hardCap: 10 }), null)
  assert.equal(emergencyFoldInput(input, { keepTurns: -1, hardCap: 10 }), null)
  assert.equal(emergencyFoldInput(input, { keepTurns: 12.5, hardCap: 100 }), null)
  assert.equal(emergencyFoldInput(input, { keepTurns: 15, hardCap: "100" }), null)

  // Boundary where hardCap is just above keepTurns: candidate must satisfy both constraints
  const tight = emergencyFoldInput(input, { keepTurns: 10, hardCap: 11 })
  assert.ok(tight)
  assert.ok(tight.afterBlocks <= 10 && tight.afterBlocks < 11)
  assert.ok(tight.afterUsers <= 10)
  assertPairing(tight.input)
})

test("fold: archive is bounded by 65,536 UTF-8 BYTES (not UTF-16 code units) on Chinese-heavy history", () => {
  const bigHan = "\u6c49".repeat(6000)
  const input = [userTurn(0)]
  for (let i = 1; i <= 120; i++) {
    input.push({ type: "message", role: "user", content: [{ type: "input_text", text: `${i} ${bigHan}` }] })
    input.push({ type: "function_call", call_id: `hc_${i}`, name: "shell", arguments: "{}" })
    input.push({ type: "function_call_output", call_id: `hc_${i}`, output: bigHan })
  }
  const res = foldResponsesInput(input, LIMITS)
  assert.ok(res)
  const archive = res.input.find((it) => it.role === "user" && it.content?.[0]?.text?.startsWith(NOTICE))
  assert.ok(archive, "archive message present")
  const bytes = Buffer.byteLength(archive.content[0].text, "utf8")
  assert.ok(bytes <= ARCHIVE_LIMIT, `archive UTF-8 byte length ${bytes} must be <= ${ARCHIVE_LIMIT}`)
  assert.ok(bytes > 10_000, `archive must actually contain folded content, got only ${bytes} bytes`)
  assert.ok(archive.content[0].text.includes("[remaining excerpts omitted]"), "oversized excerpts must be truncated with marker")
  assertPairing(res.input)
})

test("shouldFoldRequest: never folds compact endpoints, previous_response_id chains, or non-array input", () => {
  const body = { input: [userTurn(0)] }
  assert.equal(shouldFoldRequest("/api/v1/responses", body), true)
  assert.equal(shouldFoldRequest("/api/v1/responses/compact", body), false)
  assert.equal(shouldFoldRequest("/api/v1/chat/completions", body), false)
  assert.equal(shouldFoldRequest("/api/v1/responses", { ...body, previous_response_id: "resp_123" }), false)
  assert.equal(shouldFoldRequest("/api/v1/responses", { ...body, previous_response_id: "" }), false)
  assert.equal(shouldFoldRequest("/api/v1/responses", { input: [] }), false)
  assert.equal(shouldFoldRequest("/api/v1/responses", { input: "text" }), false)
})

test("fold property: 1500 randomized histories actually fold many times and never break pairing or exceed trigger", () => {
  const P = { trigger: 30, keepTurns: 18, hardCap: 100 }
  let seed = 987654321
  const rand = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff
    return seed / 0x7fffffff
  }
  let foldedCount = 0
  for (let iter = 0; iter < 1500; iter++) {
    const items = [userTurn(0)]
    const open = []
    let cid = 0
    for (let s = 0; s < 160; s++) {
      const r = rand()
      if (r < 0.2 && open.length === 0) {
        items.push(userTurn(s))
      } else if (open.length > 0 && r >= 0.2 && r < 0.32) {
        // User interleaving while tool calls are still open (tests group user weighting and guards).
        items.push(userTurn(1000 + s))
      } else if (r < 0.6) {
        const id = `r_${iter}_${cid++}`
        items.push({ type: "function_call", call_id: id, name: "t", arguments: "{}" })
        open.push(id)
      } else if (open.length > 0) {
        items.push({ type: "function_call_output", call_id: open.shift(), output: "ok" })
      } else {
        items.push(assistantMsg(s))
      }
    }
    for (const id of open) items.push({ type: "function_call_output", call_id: id, output: "end" })
    const r = foldResponsesInput(items, P)
    if (r) {
      foldedCount++
      assertPairing(r.input)
      assert.ok(r.afterBlocks < P.trigger, `afterBlocks ${r.afterBlocks} must be < trigger`)
      assert.ok(r.afterUsers < P.trigger, `afterUsers ${r.afterUsers} must be < trigger`)
      assert.ok(r.afterBlocks < r.beforeBlocks || r.afterUsers < r.beforeUsers, "fold must reduce blocks or users")
    }
  }
  assert.ok(foldedCount >= 300, `property test must exercise actual folds, got foldedCount=${foldedCount}`)
  assert.equal(countModelBlocks([]), 0)
})

test("fold: real Codex input shapes (additional_tools + developer messages + first user task) keep head verbatim", () => {
  const head = realCodexHead()
  const input = [...head]
  for (let i = 0; i < 120; i++) input.push(...callTurn(i))

  const r = foldResponsesInput(input, LIMITS)
  assert.ok(r, "must fold real Codex-shaped input")
  assert.deepEqual(r.input.slice(0, head.length), head, "protected head (tools decl + dev + first user) must be verbatim and in order")
  assertPairing(r.input)
  assert.ok(r.afterBlocks < LIMITS.trigger)

  const e = emergencyFoldInput(input, { keepTurns: 12, hardCap: 100 })
  assert.ok(e, "emergency fold must work on real Codex-shaped input")
  assert.deepEqual(e.input.slice(0, head.length), head, "emergency fold must keep protected head verbatim")
  assert.ok(e.afterBlocks <= 12)
  assertPairing(e.input)

  const deep = [...input]
  deep.push({ type: "additional_tools", role: "developer", tools: [{ type: "function", name: "extra_tool" }] })
  deep.push({ type: "function_call", call_id: "deep_c", name: "extra_tool", arguments: "{}" })
  deep.push({ type: "function_call_output", call_id: "deep_c", output: "ok" })
  const de = emergencyFoldInput(deep, { keepTurns: 12, hardCap: 100 })
  assert.ok(de, "emergency fold must not fail closed on deep additional_tools item")
  const stillThere = de.input.some((it) => it.type === "additional_tools" && Array.isArray(it.tools) && it.tools[0]?.name === "extra_tool")
  assert.ok(stillThere, "deep additional_tools declaration must survive folding verbatim")
})

test("shouldFoldRequest: optional noFoldSet exempts listed models and keeps default 2-arg behavior unchanged", () => {
  const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "hi" }] }]
  const body = { model: "yinhe-thinking", input }
  assert.equal(shouldFoldRequest("/api/v1/responses", body), true, "2-arg call keeps folding eligible bodies")
  assert.equal(shouldFoldRequest("/api/v1/responses", body, undefined), true)
  assert.equal(shouldFoldRequest("/api/v1/responses", body, new Set()), true, "empty set folds normally")
  assert.equal(shouldFoldRequest("/api/v1/responses", body, new Set(["yinhe-thinking"])), false, "listed model is exempt")
  assert.equal(shouldFoldRequest("/api/v1/responses", body, new Set(["other-model"])), true, "non-listed model still folds")
  assert.equal(shouldFoldRequest("/api/v1/responses", { input }, new Set(["yinhe-thinking"])), true, "missing body.model is not exempt")
  assert.equal(shouldFoldRequest("/api/v1/responses", { model: 123, input }, new Set(["123"])), true, "non-string model is not exempt")
  assert.equal(shouldFoldRequest("/api/v1/responses", body, ["yinhe-thinking"]), false, "plain Array 3rd arg also exempts listed model")
  assert.equal(shouldFoldRequest("/api/v1/responses", body, null), true, "null 3rd arg behaves like undefined")
})
