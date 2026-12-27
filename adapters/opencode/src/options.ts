import { DEFAULT_HARD_CAP, DEFAULT_TRIGGER } from "./policy.ts"

export interface TurnCapOptions {
  readonly enabled: boolean
  readonly trigger: number
  readonly hardCap: number
  readonly cooldownMs: number
  readonly guard: "trim" | "off" | "fold"
  readonly providerIDs: readonly string[]
  readonly modelIDs: readonly string[]
  readonly fallbackOnTurnLimit: boolean
  readonly emergencyKeepTurns: number
}

export const DEFAULT_COOLDOWN_MS = 30_000
export const DEFAULT_EMERGENCY_KEEP_TURNS = 12

function positiveInt(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isInteger(value) && value > 0 ? value : fallback
}

function foldIntOption(value: unknown, fallback: number, name: string): number {
  if (value === undefined) return fallback
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new Error(`turn-cap: fold ${name} must be an integer`)
  }
  return value
}

function nonNegativeInt(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 ? value : fallback
}

function foldBoolOption(value: unknown, fallback: boolean, name: string): boolean {
  if (value === undefined) return fallback
  if (typeof value !== "boolean") {
    throw new Error(`turn-cap: fold ${name} must be a boolean`)
  }
  return value
}

function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : []
}

export function parseOptions(raw: unknown): TurnCapOptions {
  const input = typeof raw === "object" && raw !== null ? (raw as Record<string, unknown>) : {}
  const fold = input.guard === "fold"
  const providerIDs = stringList(input.providerIDs)
  const modelIDs = stringList(input.modelIDs)
  if (fold && input.enabled !== false && ![providerIDs, modelIDs].every((list) => list.some((id) => id.trim()))) {
    throw new Error("turn-cap: fold requires both providerIDs and modelIDs")
  }
  let trigger: number
  let hardCap: number
  let emergencyKeepTurns = DEFAULT_EMERGENCY_KEEP_TURNS
  if (fold && input.enabled !== false) {
    trigger = foldIntOption(input.trigger, DEFAULT_TRIGGER, "trigger")
    hardCap = foldIntOption(input.hardCap, DEFAULT_HARD_CAP, "hardCap")
    if (trigger < 10 || hardCap < 12 || trigger >= hardCap) {
      throw new Error("turn-cap: fold requires 10 <= trigger < hardCap with hardCap >= 12")
    }
    emergencyKeepTurns = foldIntOption(input.emergencyKeepTurns, DEFAULT_EMERGENCY_KEEP_TURNS, "emergencyKeepTurns")
    if (emergencyKeepTurns < 1) {
      throw new Error("turn-cap: fold emergencyKeepTurns must be >= 1")
    }
  } else {
    trigger = positiveInt(input.trigger, DEFAULT_TRIGGER)
    hardCap = Math.max(positiveInt(input.hardCap, DEFAULT_HARD_CAP), trigger)
  }
  const fallbackOnTurnLimit =
    fold && input.enabled !== false
      ? foldBoolOption(input.fallbackOnTurnLimit, true, "fallbackOnTurnLimit")
      : false
  return {
    enabled: input.enabled !== false,
    trigger,
    hardCap,
    cooldownMs: nonNegativeInt(input.cooldownMs, DEFAULT_COOLDOWN_MS),
    guard: fold ? "fold" : input.guard === "off" ? "off" : "trim",
    providerIDs,
    modelIDs,
    fallbackOnTurnLimit,
    emergencyKeepTurns,
  }
}

/**
 * A route is policed only when at least one allowlist is configured and the
 * model matches it. Legacy guards police unresolved routes. Folding requires
 * an explicit provider and model;
 * without any allowlist the plugin stays idle so unrelated providers are not
 * compacted.
 */
export function isPoliced(model: { providerID?: string; id?: string } | undefined, options: TurnCapOptions): boolean {
  const hasAllowlist = options.providerIDs.length > 0 || options.modelIDs.length > 0
  if (!hasAllowlist) return false
  if (options.guard === "fold") {
    return (
      !!model?.providerID &&
      !!model.id &&
      options.providerIDs.includes(model.providerID) &&
      options.modelIDs.includes(model.id)
    )
  }
  if (!model) return true
  if (
    options.providerIDs.length > 0 &&
    typeof model.providerID === "string" &&
    model.providerID.length > 0 &&
    !options.providerIDs.includes(model.providerID)
  ) {
    return false
  }
  if (
    options.modelIDs.length > 0 &&
    typeof model.id === "string" &&
    model.id.length > 0 &&
    !options.modelIDs.includes(model.id)
  ) {
    return false
  }
  return true
}
