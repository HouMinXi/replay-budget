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

function check(rows) {
  const calls = rows.flatMap((m) => m.content.filter((p) => p.type === "tool-call").map((p) => p.id))
  const results = rows.flatMap((m) => m.content.filter((p) => p.type === "tool-result").map((p) => p.id))
  assert.deepEqual(calls, results)
  return (
    calls.length +
    rows.filter(
      (m) =>
        m.role === "assistant" &&
        (!m.content.some((p) => p.type === "tool-call") || m.content.some((p) => p.type === "text" && p.text.trim())),
    ).length
  )
}

test("fold: one task crosses 90, stays folded until the next crossing, and keeps evidence", async () => {
  const fire = await setup()
  const head = [{ ...user("memory"), id: "__magic_context_v2_m0__" }, user("task")]
  const source = [...head]
  let nextId = 2
  let previous = 0,
    shifts = 0
  for (const n of [6, 9, 7, 6, 6, 6, 5, 6, 9, 7, 6, 6, 6, 5, ...Array(12).fill(12)]) {
    const latest = batch(nextId, n)
    nextId += n
    source.push(...latest)
    const snapshot = structuredClone(source)
    const rows = source.slice()
    await fire(rows)
    const count = check(rows)
    if (previous + n >= 90) {
      assert.ok(count <= 65)
      shifts++
    } else assert.equal(count, previous + n)
    assert.deepEqual(rows.slice(0, 2), head)
    assert.deepEqual(rows.slice(-latest.length), latest)
    assert.match(JSON.stringify(rows), /evidence-id2\b/)
    assert.deepEqual(source, snapshot)
    previous = count
  }
  assert.equal(shifts, 5)
})

test("fold: partial allowlists cannot widen the guarded route", async () => {
  await assert.rejects(setup({ providerIDs: [], modelIDs: [] }), /both/)
  await assert.rejects(setup({ modelIDs: [null] }), /both/)
  await assert.rejects(setup({ providerIDs: [] }), /both/)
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
  const rows = [head, first, calls, { role: "tool", content }, second, ...batch(45, 45)]
  await fire(rows)
  assert.equal(check(rows), 46)
  assert.deepEqual(
    rows.filter((r) => r.role !== "assistant" && r.role !== "tool"),
    [head, first, second],
  )
  const summary = rows[2].content[0].text
  assert.equal(rows[3], second)
  const error = JSON.parse(summary.split("\n")[2])
  assert.equal(error.tool, "read")
  assert.equal(error.error, true)
  assert.ok(error.output.length <= 512)
  assert.match(error.output, /\[truncated\]$/)
  assert.ok(summary.length <= 16384)
  assert.match(summary, /unique result/)
  assert.match(summary, /remaining excerpts omitted/)
  assert.doesNotMatch(summary, /private/)
  const saved = structuredClone(rows)
  await fire(rows)
  assert.deepEqual(rows, saved)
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
  assert.equal(check(rows), 80)
  assert.deepEqual(rows.at(-1), assistant(text("reply 104")))
})

test("fold: 89 is unchanged; a mixed text and call reply costs both", async () => {
  const fire = await setup()
  const rows = [user(), ...batch(0, 40), ...batch(40, 49)]
  const snapshot = structuredClone(rows)
  await fire(rows)
  assert.deepEqual(rows, snapshot)
  rows[1].content.unshift(text("progress"))
  await fire(rows)
  assert.equal(check(rows), 50)
  assert.match(JSON.stringify(rows), /progress/)
})

test("fold: no changes to other providers, other models or unidentified routes", async () => {
  const fire = await setup()
  for (const route of [{ ...model, id: "other" }, { ...model, providerID: "other" }, {}]) {
    const rows = [user(), ...batch(0, 60), ...batch(60, 45)]
    const snapshot = structuredClone(rows)
    await fire(rows, route)
    assert.deepEqual(rows, snapshot)
  }
})

test("fold: never forward an oversized latest reply or orphan half a group", async () => {
  const fire = await setup()
  const missing = batch(0, 50).slice(0, -1)
  const duplicate = batch(0, 50)
  duplicate[1].content[0].id = "id1"
  for (const rows of [
    ...[null, { type: "function_call" }, { role: "tool", content: [] }].map((row) => [
      row,
      ...batch(0, 50),
      ...batch(50, 50),
    ]),
    ...[[], null, [text("not a result")]].map((content) => [
      assistant(),
      { role: "tool", content },
      ...batch(0, 50),
      ...batch(50, 50),
    ]),
    [assistant(call("same"), call("same")), batch(1, 1)[1], ...batch(2, 50), ...batch(52, 50)],
    [assistant(call("")), ...batch(0, 50), ...batch(50, 50)],
    [user(), ...batch(0, 105)],
    [user(), ...missing, ...batch(50, 55)],
    [user(), ...duplicate, ...batch(50, 55)],
  ]) {
    const snapshot = structuredClone(rows)
    await assert.rejects(fire(rows), /turn-cap/)
    assert.deepEqual(rows, snapshot)
  }
})

test("fold: extending a folded draft keeps earlier evidence without nested records", async () => {
  const fire = await setup()
  const rows = [user(), ...batch(0, 30), ...batch(30, 60)]
  await fire(rows)
  rows.push(...batch(90, 30))
  await fire(rows)
  const summary = rows[1].content[0].text
  assert.match(summary, /evidence-id29/)
  assert.equal(summary.split("Earlier history").length, 2)
})

test("fold: string replies and empty assistant messages count; keep the latest group", async () => {
  const fire = await setup()
  const rows = [{ role: "assistant", content: "original" }, assistant(), ...batch(0, 88)]
  await fire(rows)
  assert.equal(check(rows), 89)
  assert.match(rows[0].content[0].text, /original/)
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
