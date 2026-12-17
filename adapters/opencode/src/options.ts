import { DEFAULT_HARD_CAP, DEFAULT_TRIGGER } from "./policy.ts"

export interface TurnCapOptions {
  readonly enabled: boolean
  readonly trigger: number
  readonly hardCap: number
  readonly cooldownMs: number
  readonly guard: "trim" | "off"
  readonly providerIDs: readonly string[]
  readonly modelIDs: readonly string[]
}

export const DEFAULT_COOLDOWN_MS = 30_000

function positiveInt(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isInteger(value) && value > 0 ? value : fallback
}

function nonNegativeInt(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 ? value : fallback
}

function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : []
}

export function parseOptions(raw: unknown): TurnCapOptions {
  const input = typeof raw === "object" && raw !== null ? (raw as Record<string, unknown>) : {}
  const trigger = positiveInt(input.trigger, DEFAULT_TRIGGER)
  const hardCap = Math.max(positiveInt(input.hardCap, DEFAULT_HARD_CAP), trigger)
  return {
    enabled: input.enabled !== false,
    trigger,
    hardCap,
    cooldownMs: nonNegativeInt(input.cooldownMs, DEFAULT_COOLDOWN_MS),
    guard: input.guard === "off" ? "off" : "trim",
    providerIDs: stringList(input.providerIDs),
    modelIDs: stringList(input.modelIDs),
  }
}

/**
 * A route is policed only when at least one allowlist is configured and the
 * model matches it. An unresolved model identity stays policed (fail-closed);
 * without any allowlist the plugin stays idle so unrelated providers are not
 * compacted.
 */
export function isPoliced(
  model: { providerID?: string; id?: string } | undefined,
  options: TurnCapOptions,
): boolean {
  const hasAllowlist = options.providerIDs.length > 0 || options.modelIDs.length > 0
  if (!hasAllowlist) return false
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
