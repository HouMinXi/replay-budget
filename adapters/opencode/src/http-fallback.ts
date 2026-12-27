import { isPoliced, type TurnCapOptions } from "./options.ts"
import { isObject } from "./policy.ts"
import type {
  TurnCapContext,
  TurnCapHttpEvent,
  TurnCapLogger,
  TurnCapRegistration,
  TurnCapRetryEvent,
} from "./plugin.ts"

export interface HttpFallbackDeps {
  readonly controller?: TurnFallbackController
}

export interface TurnFallbackController {
  onHttpResponse(event: TurnCapHttpEvent): Promise<void>
  onRetry(event: TurnCapRetryEvent): void
  takeEmergencyLimits(
    sessionID: string | undefined,
    model: { providerID?: string; id?: string } | undefined,
  ): { trigger: number; hardCap: number } | null
}

const MAX_ERROR_BODY = 65_536
const MAX_TRACKED_KEYS = 256

// Codes and types that identify a non-turn-limit rejection class even if text mentions rounds.
const DENIED_CODES = new Set([
  "cyber_policy",
  "content_filter",
  "content_policy_violation",
  "content_moderation",
  "invalid_prompt",
  "rate_limit_exceeded",
  "insufficient_quota",
  "context_length_exceeded",
  "model_context_window_exceeded",
  "model_not_found",
  "invalid_api_key",
])

const DENIED_TYPES = new Set([
  "cyber_policy",
  "content_filter",
  "content_policy_violation",
  "rate_limit_error",
  "authentication_error",
  "permission_error",
  "not_found_error",
])

// Anchored to the start of the message field so echoed user/tool text mid-message never matches.
const TURN_LIMIT_MESSAGE_PATTERNS = [
  /^(?:\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b)?\u5df2\u56de\u590d\s*\d+\s*\u8f6e[\uff0c,]\s*\u8fbe\u5230\u4e0a\u9650/,
  /^\u5f53\u524d\u4f1a\u8bdd(?:\u5df2)?\u6ee1\s*\d+\s*\u8f6e/,
  /^(?:This conversation has reached|This session has reached)\s+\d+\s+(?:model\s+)?turns\b/i,
]

function messageMatchesTurnLimit(message: string): boolean {
  const text = message.trim().replace(/^\[400\]:\s*/, "")
  return TURN_LIMIT_MESSAGE_PATTERNS.some((re) => re.test(text))
}

/**
 * Match only a relay's conversation-turn cap rejection, never content policy or rate limits.
 * Matches structured error.code === session_turn_limit_exceeded (when type does not contradict),
 * or an anchored turn-limit sentence in error.message/message (or in a non-JSON body).
 */
export function isTurnLimitError(status: number, bodyText: string): boolean {
  if (status !== 400 || typeof bodyText !== "string") return false
  const raw = bodyText.slice(0, MAX_ERROR_BODY).trim()
  if (!raw) return false
  const unprefixed = raw.replace(/^\[400\]:\s*/, "")

  if (unprefixed.startsWith("{") || unprefixed.startsWith("[")) {
    let parsed: unknown
    try {
      parsed = JSON.parse(unprefixed)
    } catch {
      // Truncated or malformed JSON is never classified as a turn-limit error.
      return false
    }
    if (!isObject(parsed)) return false
    const err = isObject(parsed.error) ? parsed.error : parsed
    const code = typeof err.code === "string" ? err.code : typeof parsed.code === "string" ? parsed.code : undefined
    const type = typeof err.type === "string" ? err.type : undefined
    if (type !== undefined && DENIED_TYPES.has(type.toLowerCase())) return false
    if (code !== undefined) {
      const lc = code.toLowerCase()
      if (lc === "session_turn_limit_exceeded") return true
      if (DENIED_CODES.has(lc)) return false
    }
    const message = typeof err.message === "string" ? err.message : typeof parsed.message === "string" ? parsed.message : ""
    return message ? messageMatchesTurnLimit(message) : false
  }

  return messageMatchesTurnLimit(unprefixed)
}

function addBounded(set: Set<string>, key: string): void {
  set.delete(key)
  while (set.size >= MAX_TRACKED_KEYS) {
    const oldest = set.values().next().value
    if (oldest === undefined) break
    set.delete(oldest)
  }
  set.add(key)
}

function keyFor(sessionID: string | undefined, model: { providerID?: string; id?: string } | undefined): string {
  // JSON array encoding is injective for (sessionID, providerID, id), so slashes or
  // separators inside provider/model IDs cannot collide distinct model identities.
  return JSON.stringify([sessionID ?? null, model?.providerID ?? null, model?.id ?? null])
}

function isPrimaryKind(kind: string | undefined): boolean {
  return kind === undefined || kind === "primary"
}

/**
 * Coordinates at most one host-native retry per turn-limit episode.
 *
 * The plugin never performs a network request itself. On a verified turn-limit 400 it
 * leaves `event.response` untouched and marks the session/model armed. If the host's
 * own `retry` hook asks whether to retry, this controller authorizes exactly one retry
 * (`{ retry: true, delay: 0 }`) and asks the next `context` hook pass to fold tighter.
 * Because the host performs the retry, its provider transport, custom fetch/proxy,
 * TLS settings, redirect policy and post-hook headers all run unchanged.
 */
export function createTurnFallback(
  options: TurnCapOptions,
  logger: TurnCapLogger = console,
): TurnFallbackController {
  const armed = new Set<string>()
  const retried = new Set<string>()
  const tighten = new Set<string>()

  return {
    async onHttpResponse(event) {
      if (!isPoliced(event.model, options)) return
      if (!isPrimaryKind(event.kind)) return
      const key = keyFor(event.sessionID, event.model)

      // This is the response of the single retry we authorized: clear the marker and never re-arm.
      if (retried.has(key)) {
        retried.delete(key)
        return
      }

      const original = event.response
      if (!original || original.status !== 400 || typeof original.clone !== "function") return
      let text = ""
      try {
        text = await original.clone().text()
      } catch {
        return
      }
      if (!isTurnLimitError(original.status, text)) return
      addBounded(armed, key)
    },

    onRetry(event) {
      // `armed` keys were already model-policed when armed in onHttpResponse and
      // the key embeds provider/model, so only request-kind and attempt gates apply here.
      if (!isPrimaryKind(event.kind)) return
      if (event.error && typeof event.error.status === "number" && event.error.status !== 400) return
      if (event.attempt !== undefined && (!Number.isInteger(event.attempt) || event.attempt > 2)) return

      const key = keyFor(event.sessionID, event.model)
      if (!armed.delete(key)) return

      addBounded(retried, key)
      addBounded(tighten, key)
      event.decision = { retry: true, delay: 0 }
      logger.info?.("turn-cap: turn-limit 400 observed; authorizing one host-native refold retry")
    },

    takeEmergencyLimits(sessionID, model) {
      if (!isPoliced(model, options)) return null
      const key = keyFor(sessionID, model)
      if (tighten.delete(key)) {
        // Fold down to roughly emergencyKeepTurns while keeping target < trigger < hardCap.
        const tighterTrigger = Math.min(
          options.trigger - 1,
          Math.max(10, Math.ceil(options.emergencyKeepTurns / 0.75)),
        )
        return { trigger: tighterTrigger, hardCap: options.hardCap }
      }
      // Fresh non-retry turn: drop any stale arm or abandoned retry marker for this session/model.
      armed.delete(key)
      retried.delete(key)
      return null
    },
  }
}

/**
 * Registers `http.response` (read-only detection) and `retry` (one-shot decision) hooks.
 * If either registration fails, any hook that already registered is disposed before rejecting.
 */
export function registerHttpFallback(
  ctx: TurnCapContext,
  options: TurnCapOptions,
  logger: TurnCapLogger = console,
  deps: HttpFallbackDeps = {},
): Promise<TurnCapRegistration[]> {
  const controller = deps.controller ?? createTurnFallback(options, logger)

  const httpResponseHook = ctx.session.hook("http.response", async (event: TurnCapHttpEvent) => {
    try {
      await controller.onHttpResponse(event)
    } catch {
      logger.warn?.("turn-cap: turn-limit response observer failed locally; passing response through")
    }
  })
  const retryHook = ctx.session.hook("retry", async (event: TurnCapRetryEvent) => {
    try {
      controller.onRetry(event)
    } catch {
      logger.warn?.("turn-cap: turn-limit retry hook failed locally; keeping host retry decision")
    }
  })

  return Promise.allSettled([httpResponseHook, retryHook]).then(async (results) => {
    const failed = results.find((r): r is PromiseRejectedResult => r.status === "rejected")
    if (failed) {
      await Promise.allSettled(
        results
          .filter((r): r is PromiseFulfilledResult<TurnCapRegistration> => r.status === "fulfilled")
          .map((r) => r.value.dispose()),
      )
      throw failed.reason
    }
    return results.map((r) => (r as PromiseFulfilledResult<TurnCapRegistration>).value)
  })
}
