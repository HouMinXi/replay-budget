import { test } from "node:test"
import assert from "node:assert/strict"
import { shouldRequestCompaction } from "../src/state.ts"
import { isPoliced, parseOptions } from "../src/options.ts"

test("shouldRequestCompaction: below trigger never requests", () => {
  assert.equal(shouldRequestCompaction(undefined, 94, 95, 1000, 30000), false)
})

test("shouldRequestCompaction: first request at trigger", () => {
  assert.equal(shouldRequestCompaction(undefined, 95, 95, 1000, 30000), true)
})

test("shouldRequestCompaction: waits out the cooldown", () => {
  const last = { at: 1000, count: 95 }
  assert.equal(shouldRequestCompaction(last, 96, 95, 1000 + 29999, 30000), false)
  assert.equal(shouldRequestCompaction(last, 96, 95, 1000 + 30000, 30000), true)
})

test("parseOptions: defaults", () => {
  assert.deepEqual(parseOptions(undefined), {
    enabled: true,
    trigger: 95,
    hardCap: 100,
    cooldownMs: 30000,
    guard: "trim",
    providerIDs: [],
    modelIDs: [],
  })
})

test("parseOptions: rejects bad numbers and keeps valid ones", () => {
  const options = parseOptions({ trigger: 0, hardCap: -1, cooldownMs: "x", guard: "off", enabled: false })
  assert.equal(options.trigger, 95)
  assert.equal(options.hardCap, 100)
  assert.equal(options.cooldownMs, 30000)
  assert.equal(options.guard, "off")
  assert.equal(options.enabled, false)
})

test("isPoliced: empty lists police everything", () => {
  const options = parseOptions({})
  assert.equal(isPoliced({ providerID: "oneapi", id: "yinhe-thinking" }, options), true)
})

test("isPoliced: provider and model filters narrow the route", () => {
  const options = parseOptions({ providerIDs: ["oneapi"], modelIDs: ["yinhe-thinking"] })
  assert.equal(isPoliced({ providerID: "oneapi", id: "yinhe-thinking" }, options), true)
  assert.equal(isPoliced({ providerID: "kimi-1", id: "yinhe-thinking" }, options), false)
  assert.equal(isPoliced({ providerID: "oneapi", id: "other" }, options), false)
})
