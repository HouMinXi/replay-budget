import { test } from "node:test"
import assert from "node:assert/strict"
import { registerTurnCap } from "../src/plugin.ts"
import { foldReplay } from "../src/fold.ts"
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
          assert.ok(name === "context" || name === "http.response" || name === "retry")
          if (name === "context") fire = callback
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

// For tests below where derived target is 65 (triggers 90 and 95 where MIN_FOLDED_TURNS
// is used), non-throwing fold leaves between target - 1 (64) and trigger - 1 turns:
// planCut's budget INCLUDING one record unit stays <= target, and the assistant
// record can merge with at most one following assistant row. Smaller derived targets
// shift that lower bound down equally (for example 33 when target is 34).
const MIN_FOLDED_TURNS = 64

test("fold: configured trigger 90 folds toward 65 on crossing while parallel fan-out does not inflate turns", async () => {
  const fire = await setup({ trigger: 90 })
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
  const fire = await setup({ trigger: 90 })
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
  assert.ok(count >= MIN_FOLDED_TURNS && count < 95, `expected runs-based cut in [${MIN_FOLDED_TURNS}, 95), got ${count} from ${before}`)
})

test("fold: summary keeps all folded array text excerpts in order from normal and zero-unit groups", async () => {
  const fire = await setup({ trigger: 90 })
  const rows = []
  // Each block has 1 user row and 2 adjacent assistant rows: 1 turn per block (25 turns).
  // The second assistant row of each block forms a units=0 group.
  for (let i = 0; i < 25; i++) {
    rows.push(user(`u${i}`), assistant(text(`first-evidence-${i}`)), assistant(text(`adjacent-evidence-${i}`)))
  }
  // 150 tool turns, first one merges with block 24 second assistant: 25 + 149 = 174 turns.
  rows.push(...turns(0, 150, 1))
  assert.equal(rows.length, 25 * 3 + 150 * 2)
  const usersBefore = rows.filter((r) => r.role === "user")
  assert.equal(check(rows), 174)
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
  const replies = records.filter((o) => typeof o.reply === "string").map((o) => o.reply)
  // All 25 blocks sit before the first crossing at 90 units (they hold only 25 units),
  // and reaching target 65 removes >= 26 units (> 25), so every block is folded regardless
  // of exact cut. Every reply excerpt must therefore appear once, in original order.
  const expectedReplies = []
  for (let i = 0; i < 25; i++) expectedReplies.push(`first-evidence-${i}`, `adjacent-evidence-${i}`)
  assert.deepEqual(replies, expectedReplies)

  // Tool-result excerpts must also be complete and ordered: tool groups after the
  // first one are consecutive single-unit groups, so their outputs must form an
  // unbroken run starting at evidence-id0 regardless of exact cut position.
  const tools = records.filter((o) => typeof o.tool === "string")
  assert.ok(tools.length >= 50, `expected at least 50 folded tool excerpts, got ${tools.length}`)
  for (let j = 0; j < tools.length; j++) {
    assert.deepEqual(tools[j], { tool: "read", error: false, output: `evidence-id${j}` }, `tool excerpt mismatch at index ${j}`)
  }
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
  assert.ok(count >= MIN_FOLDED_TURNS && count < 95, `expected folded turns in [${MIN_FOLDED_TURNS}, 95), got ${count}`)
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
  const fire = await setup({ trigger: 90 })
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
    [user(), ...missing, user("boundary"), ...turns(1000, 50)],
    [user(), ...duplicate, ...turns(1000, 50)],
  ]) {
    const snapshot = structuredClone(rows)
    assert.ok(relayTurns(rows) >= 95)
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
  const fire = await setup({ trigger: 90 })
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

const userTurns = (n, prefix = "") => Array.from({ length: n }, (_, i) => [user(`${prefix}u${i}`), assistant(text(`${prefix}r${i}`))]).flat()

test("fold: default trigger is 95 when trigger option is omitted (94 unchanged, 95 folds)", async () => {
  const fire = await setup()
  for (const fanout of [1, 4]) {
    const under = userTurns(94)
    const underSnap = structuredClone(under)
    await fire(under)
    assert.deepEqual(under, underSnap)

    const fan = [user("task"), ...turns(0, 94, fanout)]
    const fanSnap = structuredClone(fan)
    await fire(fan)
    assert.deepEqual(fan, fanSnap)
  }

  const at = userTurns(95)
  await fire(at)
  assert.equal(check(at), 65)

  const heavy = [user("task"), ...turns(0, 95, 4)]
  await fire(heavy)
  const heavyCount = check(heavy)
  assert.ok(heavyCount >= MIN_FOLDED_TURNS && heavyCount < 95, `expected heavy 95 turns folded into [64, 95), got ${heavyCount}`)
})

test("fold: explicit trigger and hardCap options change the fold point", async () => {
  for (const trigger of [90, 92]) {
    const fire = await setup({ trigger, hardCap: 100 })
    const under = userTurns(trigger - 1)
    const underSnap = structuredClone(under)
    await fire(under)
    assert.deepEqual(under, underSnap, `trigger ${trigger}: ${trigger - 1} turns must not fold`)

    const at = userTurns(trigger)
    await fire(at)
    assert.equal(check(at), 65, `trigger ${trigger}: derived target must cap at exact 65`)
  }

  // A relay with a 120-turn cap: trigger 100 is above Xingchi's 100, must be allowed and honored.
  const bigFire = await setup({ trigger: 100, hardCap: 120 })
  const underBig = userTurns(99)
  const underBigSnap = structuredClone(underBig)
  await bigFire(underBig)
  assert.deepEqual(underBig, underBigSnap)
  const atBig = userTurns(100)
  await bigFire(atBig)
  assert.equal(check(atBig), 65, `trigger 100 must still cap derived target at exact 65`)
})

test("fold: trigger and hardCap supplied via ctx.options are honored", async () => {
  let fire
  await registerTurnCap({
    options: { guard: "fold", trigger: 92, hardCap: 100, providerIDs: [model.providerID], modelIDs: [model.id] },
    session: {
      async hook(name, callback) {
        if (name === "context") fire = callback
        return { async dispose() {} }
      },
    },
  })
  const under = userTurns(91)
  const snap = structuredClone(under)
  await fire({ sessionID: "s", messages: under, model })
  assert.deepEqual(under, snap)
  const at = userTurns(92)
  await fire({ sessionID: "s", messages: at, model })
  assert.ok(check(at) < 92)
})

test("fold: invalid trigger or hardCap values fail closed at registration", async () => {
  const invalid = [
    { trigger: 100 }, // equals default hardCap 100
    { trigger: 95, hardCap: 95 }, // equals hardCap
    { trigger: 96, hardCap: 90 }, // exceeds hardCap
    { trigger: 9 }, // below minimum 10
    { trigger: 0 },
    { trigger: -1 },
    { trigger: 94.5 }, // non-integer
    { trigger: "95" }, // string
    { trigger: true },
    { trigger: null },
    { hardCap: 11 }, // below minimum 12
    { hardCap: 100.5 }, // non-integer hardCap
    { hardCap: "100" }, // string hardCap
    { hardCap: null },
  ]
  for (const opts of invalid) {
    await assert.rejects(setup(opts), /turn-cap/, `expected registration rejection for ${JSON.stringify(opts)}`)
  }
  // Disabled plugin skips option validation just like it skips allowlist checks.
  await (await registerTurnCap(
    { session: { async hook() { throw new Error("should not register") } } },
    { ...options, enabled: false, trigger: "bad" },
  )).dispose()
})

test("fold: exact minimum trigger/hardCap boundaries and default hardCap 100 are accepted", async () => {
  // The exact minimums are valid configuration boundaries.
  const minFire = await setup({ trigger: 10, hardCap: 12 })
  const minAt = userTurns(10)
  await minFire(minAt)
  // Derived target = floor(0.75 * 10) = 7; user-separated turns fold to exact target 7.
  assert.equal(check(minAt), 7)

  // The default hardCap accepts trigger 99; the existing invalid-options case
  // separately rejects trigger 100, pinning the default at exactly 100.
  await setup({ trigger: 99 })
})

test("fold: derived target scales for smaller relays and stays below trigger", async () => {
  // trigger=46 -> derived target = min(65, floor(0.75*46)) = 34 (< trigger).
  const smallFire = await setup({ trigger: 46, hardCap: 50 })
  const under = userTurns(45)
  const underSnap = structuredClone(under)
  await smallFire(under)
  assert.deepEqual(under, underSnap)

  const at = userTurns(46)
  await smallFire(at)
  const c = check(at)
  const expectedTarget = Math.min(65, Math.floor(0.75 * 46))
  assert.equal(expectedTarget, 34)
  assert.ok(c <= expectedTarget && c >= expectedTarget - 1 && c < 46, `expected derived target ~${expectedTarget}, got ${c}`)

  // Boundary of the 0.75 ratio: trigger=86 -> floor(64.5)=64; trigger=87 -> min(65,65)=65.
  const b86 = userTurns(86)
  await (await setup({ trigger: 86, hardCap: 100 }))(b86)
  assert.ok(check(b86) >= 63 && check(b86) <= 64 && check(b86) < 86, `trigger 86 derived target expected ~64, got ${check(b86)}`)
  const b87 = userTurns(87)
  await (await setup({ trigger: 87, hardCap: 100 }))(b87)
  assert.ok(check(b87) >= 64 && check(b87) <= 65 && check(b87) < 87, `trigger 87 derived target expected ~65, got ${check(b87)}`)
})

test("fold: ctx.options, registration disposal and disable switch", async () => {
  const run = async (opts, expectHooks) => {
    let hooks = 0,
      disposed = 0
    const ctx = {
      options: opts,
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
    assert.deepEqual([hooks, disposed], expectHooks)
  }
  await run(options, [3, 3])
  await run({ ...options, fallbackOnTurnLimit: false }, [1, 1])

  let disabledHooks = 0
  await (await registerTurnCap(
    {
      session: {
        async hook() {
          disabledHooks++
          return { async dispose() {} }
        },
      },
    },
    { ...options, enabled: false },
  )).dispose()
  assert.equal(disabledHooks, 0)
})

test("fold: structure refusal names pairing/row cause and never advises switching models", async () => {
  const fire = await setup()

  // Unclosed tool call inside a draft above trigger
  const missingResult = [...turns(0, 95, 1)].slice(0, -1)
  const snap1 = structuredClone(missingResult)
  await assert.rejects(fire(missingResult), (err) => {
    const msg = String(err?.message ?? err)
    assert.match(msg, /turn-cap: fold refused \(invalid tool pairing or malformed row\)/)
    assert.doesNotMatch(msg, /switch models/i)
    assert.doesNotMatch(msg, /Summarize the session/i)
    return true
  })
  assert.deepEqual(missingResult, snap1)

  // Bare function_call row above trigger is refused as unsupported row shape too
  const bare = [
    ...Array.from({ length: 95 }, (_, i) => ({ type: "function_call", id: `f${i}`, name: "read", arguments: "{}" })),
  ]
  const snap2 = structuredClone(bare)
  await assert.rejects(fire(bare), (err) => {
    const msg = String(err?.message ?? err)
    assert.match(msg, /turn-cap: fold refused \(invalid tool pairing or malformed row\)/)
    assert.doesNotMatch(msg, /switch models/i)
    assert.doesNotMatch(msg, /Summarize the session/i)
    return true
  })
  assert.deepEqual(bare, snap2)
})

test("fold: unknown non-tool roles are not mislabeled as malformed rows", async () => {
  const fire = await setup()
  // groupsOf skips rows that are neither assistant nor tool; refusal cause text says
  // pairing/malformed row specifically because unknown role values pass through.
  const custom = [...userTurns(30), { role: "note", content: [{ type: "text", text: "meta" }] }, ...userTurns(60, "tail-")]
  const snap = structuredClone(custom)
  await fire(custom)
  // 30 + 60 = 90 turns (< 95 trigger): untouched; no pairing error thrown for unknown role
  assert.deepEqual(custom, snap)
})

test("fold: convergence guard refusal is distinct from pairing refusal and leaves draft untouched", () => {
  // Direct foldReplay callers can pass limits where hardCap < derived target (bypassing parseOptions).
  // The convergence guard catches it and must explain convergence, not pairing.
  const rows = userTurns(40)
  const snap = structuredClone(rows)
  assert.throws(() => foldReplay(rows, { trigger: 30, hardCap: 20 }), (err) => {
    const msg = String(err?.message ?? err)
    assert.match(msg, /turn-cap: fold refused \(replay turns still over trigger\)/)
    assert.doesNotMatch(msg, /switch models/i)
    assert.doesNotMatch(msg, /Summarize the session/i)
    return true
  })
  assert.deepEqual(rows, snap)
})

test("fold options: fallbackOnTurnLimit and emergencyKeepTurns validated strictly", async () => {
  const ok = await setup({ fallbackOnTurnLimit: true, emergencyKeepTurns: 20 })
  assert.equal(typeof ok, "function")
  const ok2 = await setup({ emergencyKeepTurns: 1, trigger: 10, hardCap: 12 })
  assert.equal(typeof ok2, "function")

  for (const bad of [
    { fallbackOnTurnLimit: "yes" },
    { fallbackOnTurnLimit: null },
    { emergencyKeepTurns: 0 },
    { emergencyKeepTurns: -1 },
    { emergencyKeepTurns: null },
    { emergencyKeepTurns: 2.5 },
    { emergencyKeepTurns: "12" },
  ]) {
    await assert.rejects(
      async () => registerTurnCap({ session: { async hook() { return { async dispose() {} } } } }, { ...options, ...bad }),
      /turn-cap: fold/,
    )
  }
})

test("fold prefix stability: byte-identical outgoing prefix across epochs after fold (cache protection)", () => {
  // Rebuild fresh row objects each turn, simulating OpenCode projecting history from DB
  // (WeakMap object identity does NOT carry over, so stability must come from deterministic cut).
  const limit = { trigger: 95, hardCap: 100 }
  const baseRows = () => {
    const rows: unknown[] = [user("initial task")]
    for (let i = 0; i < 120; i++) {
      rows.push(...batch(i * 10, 1))
    }
    return rows
  }

  const first = baseRows()
  foldReplay(first, limit)
  const prefixOf = (rows: unknown[]) => JSON.stringify(rows.slice(0, 10))

  const p0 = prefixOf(first)
  assert.ok(p0.includes("Earlier history"), "expected a fold record to exist at first fold")

  let stableRun = 1
  let maxStableRun = 1
  let changedCount = 0
  let prevPrefix = p0
  for (let step = 1; step <= 30; step++) {
    const next = baseRows()
    for (let extra = 0; extra < step; extra++) next.push(assistant(text(`tail-${extra}`)))
    foldReplay(next, limit)
    const p = prefixOf(next)
    if (p === prevPrefix) {
      stableRun++
      maxStableRun = Math.max(maxStableRun, stableRun)
    } else {
      changedCount++
      stableRun = 1
      prevPrefix = p
    }
  }
  assert.ok(maxStableRun >= 20, `fold prefix must stay byte-identical for >=20 appended turns, max run ${maxStableRun}`)
  assert.ok(changedCount <= 1, `prefix must not churn on every turn (changed ${changedCount} times over 30 turns)`)
})
