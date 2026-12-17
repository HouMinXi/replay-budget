import { isOverBudget, replyCount, trimToBudget } from "./policy.ts"
import { shouldRequestCompaction, type CompactionRequest } from "./state.ts"
import { isPoliced, parseOptions, type TurnCapOptions } from "./options.ts"

export interface TurnCapLogger {
  info?: (...args: unknown[]) => void
  warn?: (...args: unknown[]) => void
}

export interface TurnCapEvent {
  readonly sessionID: string
  readonly model?: { providerID?: string; id?: string }
  readonly messages: unknown[]
}

export interface TurnCapRegistration {
  dispose(): Promise<void>
}

export interface TurnCapContext {
  readonly options?: unknown
  readonly session: {
    hook(
      name: "context",
      callback: (event: TurnCapEvent) => Promise<void> | void,
      options?: { providerID?: string },
    ): Promise<TurnCapRegistration>
    compact(input: { sessionID: string }): Promise<unknown>
  }
}

/**
 * Register the turn-cap context hook on an OpenCode plugin context.
 *
 * On every agent-loop model call the hook counts replayed assistant replies.
 * At the trigger it asks OpenCode to compact; at the hard cap it trims the
 * oldest outbound messages so the request still fits, without touching the
 * persisted session history.
 */
export function registerTurnCap(
  ctx: TurnCapContext,
  rawOptions?: unknown,
  logger: TurnCapLogger = console,
): Promise<TurnCapRegistration> {
  const options: TurnCapOptions = parseOptions(rawOptions ?? ctx.options)
  if (!options.enabled) {
    return Promise.resolve({ dispose: async () => {} })
  }

  const requests = new Map<string, CompactionRequest>()
  const lastCut = new Map<string, number>()

  const handler = async (event: TurnCapEvent) => {
    try {
      if (!isPoliced(event.model, options)) return
      const replies = replyCount(event.messages)
      if (!isOverBudget(replies, options.trigger)) {
        requests.delete(event.sessionID)
        lastCut.delete(event.sessionID)
        return
      }

      const now = Date.now()
      if (shouldRequestCompaction(requests.get(event.sessionID), replies, options.trigger, now, options.cooldownMs)) {
        requests.set(event.sessionID, { at: now, count: replies })
        logger.info?.(
          `turn-cap: session ${event.sessionID} has ${replies} replies (trigger ${options.trigger}); requesting compaction`,
        )
        try {
          await ctx.session.compact({ sessionID: event.sessionID })
        } catch (error) {
          logger.warn?.(`turn-cap: compaction request failed for ${event.sessionID}: ${String(error)}`)
        }
      }

      if (options.guard === "trim" && replies >= options.hardCap) {
        const { cut, blocked } = trimToBudget(event.messages, options.trigger)
        if (blocked) {
          logger.warn?.(
            `turn-cap: session ${event.sessionID} has ${replies} replies (hard cap ${options.hardCap}) ` +
              "and cannot be trimmed without dropping the latest instruction or reply",
          )
        } else if (cut > 0) {
          event.messages.splice(0, cut)
          if (lastCut.get(event.sessionID) !== cut) {
            lastCut.set(event.sessionID, cut)
            logger.info?.(
              `turn-cap: trimmed ${cut} old message(s) from the outgoing request for ${event.sessionID} ` +
                `(${replies} -> ${replyCount(event.messages)} replies)`,
            )
          }
        }
      }
    } catch (error) {
      logger.warn?.(`turn-cap: context hook failed: ${String(error)}`)
    }
  }

  return ctx.session.hook("context", handler).then((registration) => ({
    dispose: async () => {
      requests.clear()
      lastCut.clear()
      await registration.dispose()
    },
  }))
}
