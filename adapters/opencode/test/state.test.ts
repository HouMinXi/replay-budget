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
  const last = { at: 1000 }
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
    fallbackOnTurnLimit: false,
    emergencyKeepTurns: 12,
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

test("parseOptions: rejects decimals, NaN and Infinity", () => {
  const options = parseOptions({ trigger: 1.5, hardCap: Number.NaN, cooldownMs: Number.POSITIVE_INFINITY })
  assert.equal(options.trigger, 95)
  assert.equal(options.hardCap, 100)
  assert.equal(options.cooldownMs, 30000)
})

test("parseOptions: drops non-string allowlist entries", () => {
  const options = parseOptions({ providerIDs: ["oneapi", 7, null], modelIDs: ["yinhe-thinking", {}] })
  assert.deepEqual(options.providerIDs, ["oneapi"])
  assert.deepEqual(options.modelIDs, ["yinhe-thinking"])
})

test("parseOptions: clamps hardCap up to trigger", () => {
  const options = parseOptions({ trigger: 95, hardCap: 50 })
  assert.equal(options.hardCap, 95)
})

test("parseOptions: allows cooldownMs 0", () => {
  assert.equal(parseOptions({ cooldownMs: 0 }).cooldownMs, 0)
})

test("isPoliced: no allowlist means idle", () => {
  const options = parseOptions({})
  assert.equal(isPoliced({ providerID: "oneapi", id: "yinhe-thinking" }, options), false)
})

test("isPoliced: provider and model filters narrow the route", () => {
  const options = parseOptions({ providerIDs: ["oneapi"], modelIDs: ["yinhe-thinking"] })
  assert.equal(isPoliced({ providerID: "oneapi", id: "yinhe-thinking" }, options), true)
  assert.equal(isPoliced({ providerID: "kimi-1", id: "yinhe-thinking" }, options), false)
  assert.equal(isPoliced({ providerID: "oneapi", id: "other" }, options), false)
})

test("isPoliced: unresolved model identity stays policed", () => {
  const options = parseOptions({ providerIDs: ["oneapi"], modelIDs: ["yinhe-thinking"] })
  assert.equal(isPoliced(undefined, options), true)
  assert.equal(isPoliced({}, options), true)
  assert.equal(isPoliced({ providerID: "oneapi" }, options), true)
})
