#!/usr/bin/env node
import { realpathSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { createTurnFoldProxy } from "./server.mjs"

const HELP_TEXT = [
  "Usage: node cli.mjs --listen 127.0.0.1 --port 18795 --upstream http://127.0.0.1:20128",
  "",
  "Options (env vars in parentheses):",
  "  --listen HOST                 Loopback bind host only (TURN_FOLD_LISTEN, default 127.0.0.1)",
  "  --port PORT                   Listen port, 0 for ephemeral (TURN_FOLD_PORT, default 18795)",
  "  --upstream URL                Required. Origin-only URL of your existing gateway (e.g. OmniRoute), no path or credentials",
  "                                (TURN_FOLD_UPSTREAM). Client base_url carries the path prefix (e.g. /api/v1).",
  "  --trigger N                   Proactive fold trigger, default 90 (TURN_FOLD_TRIGGER)",
  "  --keep N                      Proactive keep target, default 60 (TURN_FOLD_KEEP)",
  "  --hard-cap N                  Hard cap guard, default 100 (TURN_FOLD_HARD_CAP)",
  "  --emergency-keep N            Emergency 400 refold target, default 15 (TURN_FOLD_EMERGENCY_KEEP)",
  "  --compaction-upstream URL     Optional base URL for Codex compaction requests (may include /v1 path,",
  "                                e.g. https://oneapi.yhroot.com/v1). When unset, compaction uses main upstream.",
  "                                (TURN_FOLD_COMPACTION_UPSTREAM)",
  "  --compaction-model NAME       Model for compaction requests, default yinhe-flash (TURN_FOLD_COMPACTION_MODEL)",
  "  --compaction-api-key-env NAME Env var holding compaction API key, default ONEAPI_API_KEY",
  "                                (TURN_FOLD_COMPACTION_API_KEY_ENV). Missing key fails closed with 503.",
  "  --no-fold-models A,B         Comma-separated model names exempt from proactive fold, body-budget",
  "                                shrink and 400 fold refold (TURN_FOLD_NO_FOLD_MODELS, default empty).",
  "  --body-budget-kb N           Offline shrink of older large tool outputs when request input exceeds",
  "                                N KiB (TURN_FOLD_BODY_BUDGET_KB, default 180, 0 disables). Keeps recent",
  "                                turns and original item structure intact without calling a model.",
  "  --body-item-cap-kb N         Max KiB per truncated older tool output when body budget triggers",
  "                                (TURN_FOLD_BODY_ITEM_CAP_KB, default 4).",
  "  --help, -h                    Print this help and exit",
  "",
].join("\n")

const VALUE_FLAGS = new Set([
  "listen",
  "port",
  "upstream",
  "trigger",
  "keep",
  "hard-cap",
  "emergency-keep",
  "compaction-upstream",
  "compaction-model",
  "compaction-api-key-env",
  "no-fold-models",
  "body-budget-kb",
  "body-item-cap-kb",
])

export function parseArgs(argv) {
  const out = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === "--help" || a === "-h") {
      out.help = true
      continue
    }
    if (!a.startsWith("--") || a.length <= 2) {
      throw new Error(`turn-fold: unexpected argument ${a}`)
    }
    const body = a.slice(2)
    const eq = body.indexOf("=")
    let key
    let value
    if (eq !== -1) {
      key = body.slice(0, eq)
      value = body.slice(eq + 1)
      if (!VALUE_FLAGS.has(key)) throw new Error(`turn-fold: unknown option --${key}`)
      if (value === "") throw new Error(`turn-fold: option --${key} requires a value`)
    } else {
      key = body
      if (!VALUE_FLAGS.has(key)) throw new Error(`turn-fold: unknown option --${key}`)
      if (i + 1 >= argv.length || argv[i + 1].startsWith("--")) {
        throw new Error(`turn-fold: option --${key} requires a value`)
      }
      value = argv[++i]
    }
    out[key] = value
  }
  return out
}

function positiveIntArg(val, envName, fallback, label) {
  const raw = val !== undefined ? val : envName ? process.env[envName] : undefined
  if (raw === undefined) return fallback
  if (typeof raw !== "string" && typeof raw !== "number") {
    throw new Error(`turn-fold: ${label} must be a positive integer, got ${String(raw)}`)
  }
  const str = String(raw).trim()
  if (!/^[0-9]+$/.test(str)) {
    throw new Error(`turn-fold: ${label} must be a positive integer, got ${str}`)
  }
  const n = Number(str)
  if (!Number.isInteger(n) || n <= 0) {
    throw new Error(`turn-fold: ${label} must be a positive integer, got ${str}`)
  }
  return n
}

export function modelListArg(raw) {
  if (raw === undefined || raw === null) return []
  if (typeof raw !== "string") {
    throw new Error(`turn-fold: --no-fold-models must be a comma-separated string, got ${typeof raw}`)
  }
  const seen = new Set()
  for (const part of raw.split(",")) {
    const m = part.trim()
    if (m) seen.add(m)
  }
  return Array.from(seen)
}

export async function main(argv = process.argv.slice(2)) {
  let args
  try {
    args = parseArgs(argv)
    if (args.help) {
      process.stdout.write(HELP_TEXT)
      return 0
    }

    const upstream = args.upstream ?? process.env.TURN_FOLD_UPSTREAM
    if (!upstream) {
      throw new Error("turn-fold: --upstream (or TURN_FOLD_UPSTREAM) is required")
    }

    const portRaw = args.port ?? process.env.TURN_FOLD_PORT ?? "18795"
    if (!/^[0-9]+$/.test(String(portRaw).trim())) {
      throw new Error(`turn-fold: invalid port ${portRaw}`)
    }
    const portNum = Number(portRaw)
    if (!Number.isInteger(portNum) || portNum < 0 || portNum > 65535) {
      throw new Error(`turn-fold: invalid port ${portRaw}`)
    }

    const compUpstreamRaw = String(args["compaction-upstream"] ?? process.env.TURN_FOLD_COMPACTION_UPSTREAM ?? "").trim()
    const compModel = args["compaction-model"] || process.env.TURN_FOLD_COMPACTION_MODEL || "yinhe-flash"
    const compEnv = args["compaction-api-key-env"] || process.env.TURN_FOLD_COMPACTION_API_KEY_ENV || "ONEAPI_API_KEY"
    const noFoldRaw = args["no-fold-models"] ?? process.env.TURN_FOLD_NO_FOLD_MODELS
    const noFoldModels = modelListArg(noFoldRaw)
    const bodyBudgetKbRaw = args["body-budget-kb"] ?? process.env.TURN_FOLD_BODY_BUDGET_KB ?? "180"
    const bodyBudgetKbStr = String(bodyBudgetKbRaw).trim()
    if (!/^[0-9]+$/.test(bodyBudgetKbStr) || !Number.isInteger(Number(bodyBudgetKbStr))) {
      throw new Error(`turn-fold: --body-budget-kb must be a non-negative integer, got ${String(bodyBudgetKbRaw)}`)
    }
    const bodyBudgetKb = Number(bodyBudgetKbStr)
    const bodyItemCapKb = positiveIntArg(args["body-item-cap-kb"], "TURN_FOLD_BODY_ITEM_CAP_KB", 4, "--body-item-cap-kb")
    const proxy = createTurnFoldProxy({
      listenHost: args.listen || process.env.TURN_FOLD_LISTEN || "127.0.0.1",
      port: portNum,
      upstreamUrl: upstream,
      trigger: positiveIntArg(args.trigger, "TURN_FOLD_TRIGGER", 90, "--trigger"),
      keepTurns: positiveIntArg(args.keep, "TURN_FOLD_KEEP", 60, "--keep"),
      hardCap: positiveIntArg(args["hard-cap"], "TURN_FOLD_HARD_CAP", 100, "--hard-cap"),
      emergencyKeepTurns: positiveIntArg(args["emergency-keep"], "TURN_FOLD_EMERGENCY_KEEP", 15, "--emergency-keep"),
      compactionUpstreamUrl: compUpstreamRaw || undefined,
      compactionModel: compModel,
      compactionApiKeyEnv: compEnv,
      noFoldModels,
      bodyBudgetBytes: bodyBudgetKb * 1024,
      bodyBudgetItemCapBytes: bodyItemCapKb * 1024,
    })

    const addr = await proxy.listen()
    const bindHost = addr.address
    const bindPort = addr.port
    const upstreamOrigin = new URL(upstream).origin
    process.stdout.write(`turn-fold: listening on http://${bindHost}:${bindPort} -> ${upstreamOrigin}\n`)
    if (noFoldModels.length > 0) {
      process.stdout.write(`turn-fold: no-fold models (bypass proactive and 400 fold): ${proxy.noFoldModels.join(",")}\n`)
    }
    if (bodyBudgetKb > 0) {
      process.stdout.write(`turn-fold: body budget shrink enabled above ${bodyBudgetKb} KiB (item cap ${bodyItemCapKb} KiB)\n`)
    }
    if (compUpstreamRaw) {
      const cu = new URL(compUpstreamRaw)
      process.stdout.write(`turn-fold: compaction route -> ${cu.origin} model=${compModel} key_env=${compEnv}\n`)
    }

    await new Promise((resolve) => {
      let closing = false
      const cleanupListeners = () => {
        process.off("SIGINT", shutdown)
        process.off("SIGTERM", shutdown)
        proxy.server.off("close", onServerClose)
      }
      const shutdown = async () => {
        if (closing) return
        closing = true
        await proxy.close()
        cleanupListeners()
        resolve()
      }
      const onServerClose = () => {
        if (!closing) {
          cleanupListeners()
          resolve()
        }
      }
      for (const sig of ["SIGINT", "SIGTERM"]) {
        process.once(sig, shutdown)
      }
      proxy.server.once("close", onServerClose)
    })
    return 0
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err)
    process.stderr.write(`${msg}\n`)
    return 2
  }
}

function isMainModule(argvPath = process.argv[1]) {
  if (!argvPath) return false
  try {
    // Resolve symlinks so invoking via a symlinked bin path still runs main().
    return realpathSync(argvPath) === fileURLToPath(import.meta.url)
  } catch {
    return false
  }
}

export { isMainModule }

if (isMainModule()) {
  main().then(
    (code) => process.exit(code),
    (err) => {
      process.stderr.write(`${err instanceof Error ? err.message : String(err)}\n`)
      process.exit(2)
    },
  )
}
