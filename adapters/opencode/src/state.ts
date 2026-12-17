/** Per-session compaction request bookkeeping. */

export interface CompactionRequest {
  /** Epoch milliseconds when the last compaction was requested. */
  readonly at: number
  /** Reply count that triggered that request. */
  readonly count: number
}

/**
 * Decide whether to ask OpenCode to compact.
 *
 * Below the trigger nothing is requested. At or above it, the first pass
 * requests once; further requests wait out the cooldown so a step that grows
 * the history one reply at a time cannot queue a compaction per step. The
 * caller clears the stored request once the count drops below the trigger.
 */
export function shouldRequestCompaction(
  last: CompactionRequest | undefined,
  replies: number,
  trigger: number,
  now: number,
  cooldownMs: number,
): boolean {
  if (replies < trigger) return false
  if (!last) return true
  return now - last.at >= cooldownMs
}
