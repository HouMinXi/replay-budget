import { isOverBudget, replyCount, trimToBudget } from "./policy.ts"
import { shouldRequestCompaction, type CompactionRequest } from "./state.ts"
import { isPoliced, parseOptions, type TurnCapOptions } from "./options.ts"
import { foldReplay } from "./fold.ts"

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

export interface TurnCapEventStream {
  subscribe(options: {
    types?: string[]
    signal?: AbortSignal
  }): AsyncIterable<{ type: string; data?: { sessionID?: string } }>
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
  readonly event?: TurnCapEventStream
}

/**
 * Register the turn-cap context hook on an OpenCode plugin context.
 *
 * On every agent-loop model call the hook counts replayed assistant replies.
 * Fold mode works entirely on the outgoing draft. Otherwise, at the trigger
 * it asks OpenCode to compact; at the hard cap the trim guard trims the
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
  if (options.guard === "fold") {
    // Do not swallow a refusal: passing the original draft defeats the guard.
    return ctx.session.hook("context", async ({ model, messages }) => {
      if (isPoliced(model, options)) foldReplay(messages, { trigger: options.trigger, hardCap: options.hardCap })
    })
  }
  if (options.providerIDs.length === 0 && options.modelIDs.length === 0) {
    logger.warn?.("turn-cap: neither providerIDs nor modelIDs is configured; plugin stays idle")
    return Promise.resolve({ dispose: async () => {} })
  }

  const requests = new Map<string, CompactionRequest>()
  const lastCut = new Map<string, number>()
  const forget = (sessionID: string) => {
    requests.delete(sessionID)
    lastCut.delete(sessionID)
  }

  const handler = async (event: TurnCapEvent) => {
    try {
      if (!isPoliced(event.model, options)) {
        forget(event.sessionID)
        return
      }
      const replies = replyCount(event.messages)
      if (!isOverBudget(replies, options.trigger)) {
        forget(event.sessionID)
        return
      }

      const now = Date.now()
      if (shouldRequestCompaction(requests.get(event.sessionID), replies, options.trigger, now, options.cooldownMs)) {
        requests.set(event.sessionID, { at: now })
        logger.info?.(
          `turn-cap: session ${event.sessionID} has ${replies} replies (trigger ${options.trigger}); requesting compaction`,
        )
        try {
          await ctx.session.compact({ sessionID: event.sessionID })
        } catch (error) {
          requests.delete(event.sessionID)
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

  const controller = new AbortController()
  const eventStream = ctx.event
  if (eventStream?.subscribe) {
    void (async () => {
      try {
        for await (const event of eventStream.subscribe({
          types: ["session.deleted", "session.archived"],
          signal: controller.signal,
        })) {
          const sessionID = event.data?.sessionID
          if (sessionID) forget(sessionID)
        }
      } catch (error) {
        if (!controller.signal.aborted) logger.warn?.(`turn-cap: event stream ended: ${String(error)}`)
      }
    })()
  }

  return ctx.session.hook("context", handler).then((registration) => ({
    dispose: async () => {
      controller.abort()
      requests.clear()
      lastCut.clear()
      await registration.dispose()
    },
  }))
}
