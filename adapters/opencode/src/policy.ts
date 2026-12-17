/**
 * Pure replay-budget policy for OpenCode's message shape.
 *
 * Mirrors `replay_budget.reply_count` / `is_over_budget` for the rows OpenCode
 * sends to a model: assistant messages carry their parallel tool calls as
 * `{ type: "tool-call" }` content parts, and tool results are `role: "tool"`.
 */

export const DEFAULT_TRIGGER = 95
export const DEFAULT_HARD_CAP = 100

export interface MessageLike {
  readonly role?: unknown
  readonly type?: unknown
  readonly content?: unknown
}

export interface TrimResult {
  /** Number of leading messages to drop so the tail fits the trigger. */
  readonly cut: number
  /** True when no cut fits without dropping the latest human instruction or reply. */
  readonly blocked: boolean
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null
}

function toolCallCount(row: MessageLike): number {
  const content = row.content
  if (!Array.isArray(content)) return 1
  let calls = 0
  for (const part of content) {
    if (isObject(part) && part.type === "tool-call") calls += 1
  }
  return Math.max(1, calls)
}

/**
 * Count replayed replies the way the relay counts them.
 *
 * An assistant message costs one reply, or one per parallel tool call when it
 * fans out. A bare `function_call` row costs one. Tool results, user rows and
 * system rows are not replies.
 */
export function replyCount(messages: readonly unknown[]): number {
  let total = 0
  for (const row of messages) {
    if (!isObject(row)) continue
    if (row.role === "assistant") total += toolCallCount(row)
    else if (row.type === "function_call") total += 1
  }
  return total
}

export function isOverBudget(replies: number, trigger: number = DEFAULT_TRIGGER): boolean {
  return replies >= trigger
}

function lastIndexWhere(messages: readonly unknown[], predicate: (row: MessageLike) => boolean): number {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const row = messages[i]
    if (isObject(row) && predicate(row)) return i
  }
  return -1
}

/**
 * Find the smallest prefix cut that brings the retained tail under `trigger`.
 *
 * Two rows must stay in the tail: the newest human instruction and the newest
 * assistant reply. A cut may not start the tail on a tool result, because that
 * would orphan a result whose call was dropped. When no cut satisfies all of
 * that, the result is `blocked` and the caller must leave the request alone.
 */
export function trimToBudget(messages: readonly unknown[], trigger: number = DEFAULT_TRIGGER): TrimResult {
  if (replyCount(messages) < trigger) return { cut: 0, blocked: false }

  const lastUser = lastIndexWhere(messages, (row) => row.role === "user")
  const lastAssistant = lastIndexWhere(messages, (row) => row.role === "assistant")
  if (lastAssistant < 0) return { cut: 0, blocked: true }
  const maxCut = lastUser >= 0 ? Math.min(lastUser, lastAssistant) : lastAssistant

  for (let i = 0; i <= maxCut; i += 1) {
    const row = messages[i]
    if (isObject(row) && row.role === "tool") continue
    if (replyCount(messages.slice(i)) < trigger) return { cut: i, blocked: false }
  }
  return { cut: 0, blocked: true }
}
