/**
 * Pure replay-budget policy for OpenCode's message shape.
 *
 * `replyCount` / `isOverBudget` mirror `replay_budget.reply_count` /
 * `is_over_budget` for the rows OpenCode sends to a model: assistant messages
 * carry their parallel tool calls as `{ type: "tool-call" }` content parts, and
 * tool results are `role: "tool"`.
 *
 * This reply metric belongs to `trim`/`compact` modes; `fold` mode counts
 * relay turn runs via `replayTurnCount` in `fold.ts` instead.
 *
 * `trimToBudget` is an independent, simpler outbound trim for OpenCode's
 * context hook, not a port of `replay_budget.advance_cut`: it drops a prefix of
 * the outgoing array, has no summary-row concept, and anchors on the newest
 * human user row rather than on host-supplied summary markers.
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

export function isObject(value: unknown): value is Record<string, unknown> {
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

export function rowReplyCount(row: unknown): number {
  if (!isObject(row)) return 0
  if (row.role === "assistant") return toolCallCount(row)
  if (row.type === "function_call") return 1
  return 0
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
  for (const row of messages) total += rowReplyCount(row)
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
 * OpenCode projects synthetic, skill, shell, location-switched and compaction
 * rows as `role: "user"`. Recognise the projections whose text has a stable
 * prefix so the trim anchor does not land on one of them; arbitrary synthetic
 * text is indistinguishable from a human message here.
 */
const SYNTHETIC_USER_PREFIXES = [
  "<conversation-checkpoint>",
  "<background-result ",
  "<skill_content ",
  "The following shell command was executed by the user:",
  "The working directory has been changed to ",
  "User shell command failed to start:",
  "The available skills have changed",
  "The available project references have changed",
  "The following skills have changed",
  "The following project references have changed",
]

function textOf(row: MessageLike): string {
  const content = row.content
  if (typeof content === "string") return content
  if (!Array.isArray(content)) return ""
  const parts: string[] = []
  for (const part of content) {
    if (isObject(part) && typeof part.text === "string") parts.push(part.text)
  }
  return parts.join("\n")
}

export function isHumanUserRow(row: MessageLike): boolean {
  if (row.role !== "user") return false
  const text = textOf(row).trimStart()
  // An attachment-only human message has no text; keep it as an anchor.
  if (text.length === 0) return true
  return !SYNTHETIC_USER_PREFIXES.some((prefix) => text.startsWith(prefix))
}

/**
 * Find the smallest prefix cut that brings the retained tail under `trigger`.
 *
 * The tail must keep the newest human user row and the newest assistant reply,
 * and may not start on a tool result (that would orphan a result whose call was
 * dropped). When no cut satisfies all of that, the result is `blocked` and the
 * caller must leave the request alone.
 */
export function trimToBudget(messages: readonly unknown[], trigger: number = DEFAULT_TRIGGER): TrimResult {
  const total = replyCount(messages)
  if (total < trigger) return { cut: 0, blocked: false }

  const lastUser = lastIndexWhere(messages, isHumanUserRow)
  const lastAssistant = lastIndexWhere(messages, (row) => row.role === "assistant")
  if (lastAssistant < 0) return { cut: 0, blocked: true }
  const maxCut = lastUser >= 0 ? Math.min(lastUser, lastAssistant) : lastAssistant

  let remaining = total
  for (let i = 0; i <= maxCut; i += 1) {
    const row = messages[i]
    if (remaining < trigger && !(isObject(row) && row.role === "tool")) {
      return { cut: i, blocked: false }
    }
    remaining -= rowReplyCount(row)
  }
  return { cut: 0, blocked: true }
}
