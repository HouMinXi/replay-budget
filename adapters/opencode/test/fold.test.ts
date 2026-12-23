import { test } from "node:test"
import assert from "node:assert/strict"
import { registerTurnCap } from "../src/plugin.ts"
import { assistant, call, text, user } from "./fixtures.ts"

const model = { providerID: "relay", id: "limited" }
const options = { guard: "fold", providerIDs: [model.providerID], modelIDs: [model.id] }

async function setup(overrides = {}) {
  let fire
  let compactions = 0
  await registerTurnCap(
    {
      session: {
        async hook(name, callback) {
          assert.equal(name, "context")
          fire = callback
          return { async dispose() {} }
        },
        async compact() {
          compactions++
        },
      },
    },
    { ...options, ...overrides },
  )
  return async (messages, route = model) => {
    await fire({ sessionID: "test", messages, model: route })
    assert.equal(compactions, 0)
  }
}

function batch(start, n) {
  const calls = Array.from({ length: n }, (_, i) => call(`id${start + i}`))
  return [
    assistant(...calls),
    ...calls.map(({ id }) => ({
      role: "tool",
      content: [{ type: "tool-result", id, name: "read", result: { type: "text", value: `evidence-${id}` } }],
    })),
  ]
}

// `count` separate assistant turns, each with `fanout` parallel tool calls.
function turns(startId, count, fanout = 1) {
  const rows = []
  let id = startId
  for (let t = 0; t < count; t++) {
    rows.push(...batch(id, fanout))
    id += fanout
  }
  return rows
}

// Independent oracle for the relay's rule: maximal runs of consecutive
// assistant messages are one turn; user, tool and system rows separate turns.
function relayTurns(rows) {
  let count = 0
  let prevAssistant = false
  for (const r of rows) {
    if (r && typeof r === "object" && r.role === "assistant") {
      if (!prevAssistant) count++
      prevAssistant = true
    } else if (r && typeof r === "object" && r.type === "function_call") {
      count++
      prevAssistant = false
    } else {
      prevAssistant = false
    }
  }
  return count
}

function check(rows) {
  const parts = (m) => (Array.isArray(m.content) ? m.content : [])
  const calls = rows.flatMap((m) => parts(m).filter((p) => p.type === "tool-call").map((p) => p.id))
  const results = rows.flatMap((m) => parts(m).filter((p) => p.type === "tool-result").map((p) => p.id))
  assert.deepEqual(calls, results)
  return relayTurns(rows)
}

// Non-throwing fold leaves between TARGET - 1 (64) and TRIGGER - 1 (89) turns:
// planCut keeps 64 units for uncut groups from cut onward plus one record unit,
// and the assistant record can merge with at most one following assistant row.
const MIN_FOLDED_TURNS = 64

test("fold: crossing 90 real turns folds toward 65 while parallel fan-out does not inflate turns", async () => {
  const fire = await setup()
  const head = [{ ...user("memory"), id: "__magic_context_v2_m0__" }, user("task")]
  const source = [...head]
  let nextId = 2
  for (const n of [20, 20, 20, 20, 20, 20, 20, 20]) {
    const latest = turns(nextId, n, 3)
    nextId += n * 3
    source.push(...latest)
    const sourceTurns = relayTurns(source)
    const snapshot = structuredClone(source)
    const rows = source.slice()
    await fire(rows)
    const count = check(rows)
    if (sourceTurns >= 90) {
      assert.ok(count < 90, `expected folded turns < 90, got ${count}`)
      assert.ok(count >= MIN_FOLDED_TURNS && count < sourceTurns, `expected fold toward target from ${sourceTurns}, got ${count}`)
    } else {
      assert.equal(count, sourceTurns)
      assert.deepEqual(rows, snapshot)
    }
    assert.deepEqual(rows.slice(0, 2), head)
    assert.deepEqual(rows.slice(-latest.length), latest)
    assert.match(JSON.stringify(rows), /evidence-id2\b/)
    assert.deepEqual(source, snapshot)
  }
})

test("fold: partial allowlists cannot widen the guarded route", async () => {
  await assert.rejects(setup({ providerIDs: [], modelIDs: [] }), /both/)
  await assert.rejects(setup({ modelIDs: [null] }), /both/)
  await assert.rejects(setup({ providerIDs: [] }), /both/)
})

test("fold: does not fold 89 real turns even with heavy parallel fan-out", async () => {
  const fire = await setup()
  const rows = [user("task"), ...turns(0, 89, 4)]
  const snapshot = structuredClone(rows)
  await fire(rows)
  assert.equal(check(rows), 89)
  assert.deepEqual(rows, snapshot)
})

test("fold: text alongside tool calls and adjacent assistant rows count as one turn", async () => {
  const fire = await setup()
  // 50 turns with text + tool call: relay counts 50, not 100.
  const mixed = [user("task")]
  for (let i = 0; i < 50; i++) {
    mixed.push(...turns(i * 10, 1, 1))
    mixed[1 + i * 2].content.unshift(text(`progress-${i}`))
  }
  const mixedSnapshot = structuredClone(mixed)
  await fire(mixed)
  assert.equal(check(mixed), 50)
  assert.deepEqual(mixed, mixedSnapshot)

  // 60 pairs of adjacent assistant messages separated by user rows: 120 assistant
  // rows, but only 60 assistant turn runs.
  const adjacent = []
  for (let i = 0; i < 60; i++) {
    adjacent.push(user(`ask ${i}`), assistant(text(`a ${i}`)), assistant(text(`b ${i}`)))
  }
  const adjacentSnapshot = structuredClone(adjacent)
  await fire(adjacent)
  assert.equal(check(adjacent), 60)
  assert.deepEqual(adjacent, adjacentSnapshot)
})

test("fold: multiple instructions, grouped results, metadata and large output", async () => {
  const fire = await setup()
  const [calls, ...results] = batch(0, 45)
  const first = user("first"),
    second = user("second"),
    head = { role: "system", content: [text("rules")] }
  calls.content.unshift({ type: "reasoning", text: "private reasoning" })
  calls.content[1].input = { secret: "private input" }
  const content = results.flatMap((row) => row.content)
  content[0].result = { type: "content", value: [{ type: "file", uri: "private file" }, text("unique result")] }
  for (const part of content.slice(1)) part.result = { type: "error", value: "z".repeat(4000) }
  // Turn 1 has 45 parallel calls (1 turn); turns 2..92 are single-call turns.
  const rows = [head, first, calls, { role: "tool", content }, second, ...turns(1000, 91, 1)]
  const before = check(rows)
  assert.equal(before, 92)
  await fire(rows)
  const after = check(rows)
  assert.ok(after >= MIN_FOLDED_TURNS && after < 90 && after < before, `expected folded turns in [${MIN_FOLDED_TURNS}, 90), got ${after} from ${before}`)
  assert.deepEqual(
    rows.filter((r) => r.role !== "assistant" && r.role !== "tool"),
    [head, first, second],
  )
  const summaryRow = rows.find(
    (r) => r.role === "assistant" && typeof r.content[0]?.text === "string" && r.content[0].text.startsWith("Earlier history"),
  )
  assert.ok(summaryRow, "expected one folded summary row")
  const summary = summaryRow.content[0].text
  const lines = summary.split("\n")
  const errorLine = lines.map((l) => { try { return JSON.parse(l) } catch { return null } }).find((o) => o && o.error === true)
  assert.ok(errorLine, "expected an error excerpt in summary")
  assert.equal(errorLine.tool, "read")
  assert.ok(errorLine.output.length <= 512)
  assert.match(errorLine.output, /\[truncated\]$/)
  assert.ok(summary.length <= 16384)
  assert.match(summary, /unique result/)
  assert.match(summary, /remaining excerpts omitted/)
  assert.doesNotMatch(summary, /private/)
  assert.equal(lines.filter((l) => l.startsWith("Earlier history")).length, 1)
  const saved = structuredClone(rows)
  await fire(rows)
  assert.deepEqual(rows, saved)
})

test("fold: mixed single and adjacent-assistant runs fold by runs, not raw rows", async () => {
  const fire = await setup()
  const rows = []
  for (let i = 0; i < 50; i++) rows.push(user(`u${i}`), assistant(text(`single-${i}`)))
  for (let i = 0; i < 50; i++) rows.push(user(`p${i}`), assistant(text(`pA${i}`)), assistant(text(`pB${i}`)))
  const before = check(rows)
  assert.equal(before, 100)
  await fire(rows)
  const count = check(rows)
  assert.ok(count >= MIN_FOLDED_TURNS && count < 90, `expected runs-based cut in [${MIN_FOLDED_TURNS}, 90), got ${count} from ${before}`)
})

test("fold: summary keeps array text excerpts from normal and adjacent zero-unit groups", async () => {
  const fire = await setup()
  const rows = []
  // Each block has 1 user row and 2 adjacent assistant rows: 1 turn per block (25 turns).
  // The second assistant row of each block forms a units=0 group.
  for (let i = 0; i < 25; i++) {
    rows.push(user(`u${i}`), assistant(text(`first-evidence-${i}`)), assistant(text(`adjacent-evidence-${i}`)))
  }
  // 70 tool turns, first one merges with block 24 second assistant: 25 + 69 = 94 turns total.
  rows.push(...turns(0, 70, 1))
  assert.equal(rows.length, 25 * 3 + 70 * 2)
  const usersBefore = rows.filter((r) => r.role === "user")
  await fire(rows)
  assert.ok(check(rows) >= MIN_FOLDED_TURNS && check(rows) < 90, `expected folded turns in [${MIN_FOLDED_TURNS}, 90), got ${check(rows)}`)
  assert.deepEqual(
    rows.filter((r) => r.role === "user"),
    usersBefore,
  )

  const summaryRow = rows.find(
    (r) => r.role === "assistant" && typeof r.content[0]?.text === "string" && r.content[0].text.startsWith("Earlier history"),
  )
  assert.ok(summaryRow, "expected a summary record")
  const lines = summaryRow.content[0].text.split("\n").slice(1)
  const records = lines
    .map((l) => {
      try {
        return JSON.parse(l)
      } catch {
        return null
      }
    })
    .filter((o) => o && typeof o === "object")
  // All folded assistant rows above use array text parts (never string content).
  const replies = records.filter((o) => typeof o.reply === "string").map((o) => o.reply)
  assert.ok(replies.includes("first-evidence-0"), "expected array text excerpt from a normal folded group")
  assert.ok(replies.includes("adjacent-evidence-0"), "expected array text excerpt from a units=0 adjacent folded group")
})

test("fold: long plain conversation preserves the latest reply and every user row", async () => {
  const fire = await setup()
  const rows = Array.from({ length: 105 }, (_, i) => [user(`ask ${i}`), assistant(text(`reply ${i}`))]).flat()
  const users = rows.filter((r) => r.role === "user")
  await fire(rows)
  assert.deepEqual(
    rows.filter((r) => r.role === "user"),
    users,
  )
  const count = check(rows)
  assert.ok(count >= MIN_FOLDED_TURNS && count < 90, `expected folded turns in [${MIN_FOLDED_TURNS}, 90), got ${count}`)
  assert.equal(rows.at(-1).role, "assistant")
  assert.match(rows.at(-1).content[0].text, /reply 104/)
})

test("fold: 89 is unchanged; a mixed text and call reply costs one turn", async () => {
  const fire = await setup()
  const rows = [user(), ...turns(0, 89, 1)]
  const snapshot = structuredClone(rows)
  await fire(rows)
  assert.deepEqual(rows, snapshot)
  rows[1].content.unshift(text("progress"))
  await fire(rows)
  assert.equal(check(rows), 89)
  assert.deepEqual(rows, snapshot.map((r, i) => (i === 1 ? rows[1] : r)))
})

test("fold: no changes to other providers, other models or unidentified routes", async () => {
  const fire = await setup()
  for (const route of [{ ...model, id: "other" }, { ...model, providerID: "other" }, {}]) {
    const rows = [user(), ...turns(0, 95, 4)]
    const snapshot = structuredClone(rows)
    await fire(rows, route)
    assert.deepEqual(rows, snapshot)
  }
})

test("fold: bare function_call rows count and end assistant runs at exact 89 vs 90 boundary", async () => {
  const fire = await setup()
  const fc = (id) => ({ type: "function_call", id, name: "read", arguments: "{}" })

  // 89 bare function_call rows: 89 turns, below trigger, draft untouched.
  const underBare = Array.from({ length: 89 }, (_, i) => fc(`b${i}`))
  const underBareSnap = structuredClone(underBare)
  await fire(underBare)
  assert.deepEqual(underBare, underBareSnap)

  // 90 bare function_call rows: 90 turns, must refuse and leave draft untouched.
  const atBare = Array.from({ length: 90 }, (_, i) => fc(`a${i}`))
  const atBareSnap = structuredClone(atBare)
  await assert.rejects(fire(atBare), /turn-cap/)
  assert.deepEqual(atBare, atBareSnap)

  // Each block [user, assistant, function_call, assistant] costs 3 turns:
  // assistant (+1) + function_call (+1, ends the run) + assistant (+1).
  // 29 blocks (87 turns) + 2 pairs = 89 turns (untouched); +1 more pair = 90 (refused).
  const block = (i) => [user(`u${i}`), assistant(text(`a${i}`)), fc(`f${i}`), assistant(text(`b${i}`))]
  const mixed = []
  for (let i = 0; i < 29; i++) mixed.push(...block(i))
  mixed.push(user("x1"), assistant(text("y1")), user("x2"), assistant(text("y2")))
  const underMixedSnap = structuredClone(mixed)
  await fire(mixed)
  assert.deepEqual(mixed, underMixedSnap)

  mixed.push(user("x3"), assistant(text("y3")))
  const atMixedSnap = structuredClone(mixed)
  await assert.rejects(fire(mixed), /turn-cap/)
  assert.deepEqual(mixed, atMixedSnap)

  // 45 user/assistant pairs (45 turns) + 45 bare function_call rows (45 turns) = 90 turns.
  const mixedBare = []
  for (let i = 0; i < 45; i++) mixedBare.push(user(`p${i}`), assistant(text(`q${i}`)))
  for (let i = 0; i < 45; i++) mixedBare.push(fc(`c${i}`))
  const mixedBareSnap = structuredClone(mixedBare)
  await assert.rejects(fire(mixedBare), /turn-cap/)
  assert.deepEqual(mixedBare, mixedBareSnap)
})

test("fold: refuses malformed tool pairing at high turn counts without touching the draft", async () => {
  const fire = await setup()
  const missing = turns(0, 45).slice(0, -1)
  const duplicate = turns(0, 45)
  duplicate[1].content[0].id = "id1"
  for (const rows of [
    ...[null, { type: "function_call" }, { role: "tool", content: [] }].map((row) => [
      row,
      ...turns(0, 45),
      ...turns(1000, 50),
    ]),
    ...[[], null, [text("not a result")]].map((content) => [
      assistant(),
      { role: "tool", content },
      ...turns(0, 45),
      ...turns(1000, 50),
    ]),
    [assistant(call("same"), call("same")), batch(1, 1)[1], ...turns(2000, 49), ...turns(3000, 45)],
    [assistant(call("")), ...turns(0, 45), ...turns(1000, 50)],
    [user(), ...missing, ...turns(1000, 50)],
    [user(), ...duplicate, ...turns(1000, 50)],
  ]) {
    const snapshot = structuredClone(rows)
    assert.ok(relayTurns(rows) >= 90)
    await assert.rejects(fire(rows), /turn-cap/)
    assert.deepEqual(rows, snapshot)
  }
})

test("fold: extending a folded draft keeps earlier evidence without nested records", async () => {
  const fire = await setup()
  const rows = [user(), ...turns(0, 45), ...turns(1000, 50)]
  await fire(rows)
  rows.push(...turns(2000, 30))
  await fire(rows)
  const summary = rows[1].content[0].text
  assert.match(summary, /evidence-id0\b/)
  assert.equal(summary.split("Earlier history").length, 2)
})

test("fold: string replies and empty assistant messages count; keep the latest group", async () => {
  const fire = await setup()
  const rows = [
    { role: "assistant", content: "original" },
    assistant(),
    ...Array.from({ length: 88 }, (_, i) => [user(`u${i}`), assistant(text(`r${i}`))]).flat(),
  ]
  const snapshot = structuredClone(rows)
  // Two adjacent leading assistant rows form 1 turn plus 88 separated turns = 89.
  await fire(rows)
  assert.equal(check(rows), 89)
  assert.deepEqual(rows, snapshot)

  rows.push(user("u-last"), assistant(text("last-reply")))
  await fire(rows)
  assert.ok(check(rows) < 90)
  assert.match(JSON.stringify(rows), /original/)
  assert.deepEqual(rows.at(-1), assistant(text("last-reply")))
})

test("fold: ctx.options, registration disposal and disable switch", async () => {
  let hooks = 0,
    disposed = 0
  const ctx = {
    options,
    session: {
      async hook() {
        hooks++
        return {
          async dispose() {
            disposed++
          },
        }
      },
    },
  }
  await (await registerTurnCap(ctx)).dispose()
  await (await registerTurnCap(ctx, { ...options, enabled: false })).dispose()
  assert.deepEqual([hooks, disposed], [1, 1])
})
