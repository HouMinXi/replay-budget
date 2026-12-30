import http from "node:http"
import net from "node:net"
import { Readable } from "node:stream"
import {
  foldResponsesInput,
  emergencyFoldInput,
  shouldFoldRequest,
  shrinkInputToBodyBudget,
} from "./fold.mjs"

const MAX_BODY_BYTES = 64 * 1024 * 1024
const MAX_ERR_BUFFER = 256 * 1024

const HOP_BY_HOP = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
  "proxy-connection",
])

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
  /^(?:\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b)?\u5df2\u56de\u590d\s*\d+\s*\u8f6e/,
  /^\u5f53\u524d\u4f1a\u8bdd(?:\u5df2)?\u6ee1\s*\d+\s*\u8f6e/,
  /^(?:this conversation has |this session has )?reached\s+\d+\s+(?:model\s+)?turns\b/i,
]

function messageMatchesTurnLimit(message) {
  const text = message.trim().replace(/^\[400\]:\s*/, "")
  return TURN_LIMIT_MESSAGE_PATTERNS.some((re) => re.test(text))
}

/** Match only a relay's conversation-turn cap 400, never policy, rate-limit or echoed text. */
export function isTurnLimitError(status, bodyText) {
  if (status !== 400 || typeof bodyText !== "string") return false
  const raw = bodyText.slice(0, MAX_ERR_BUFFER).trim()
  if (!raw) return false
  const unprefixed = raw.replace(/^\[400\]:\s*/, "")

  if (unprefixed.startsWith("{") || unprefixed.startsWith("[")) {
    let parsed
    try {
      parsed = JSON.parse(unprefixed)
    } catch {
      return false
    }
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) return false
    const err = parsed.error && typeof parsed.error === "object" && !Array.isArray(parsed.error)
      ? parsed.error
      : parsed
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

function ipv4TailBytes(tail) {
  if (typeof tail !== "string" || !tail) return null
  if (net.isIP(tail) === 4) return tail.split(".").map(Number)
  const parts = tail.split(":")
  if (parts.length < 1 || parts.length > 2) return null
  if (!parts.every((p) => /^[0-9a-f]{1,4}$/.test(p))) return null
  if (parts.length === 1) {
    const n = parseInt(parts[0], 16)
    return [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255]
  }
  const hi = parseInt(parts[0], 16)
  const lo = parseInt(parts[1], 16)
  return [(hi >>> 8) & 255, hi & 255, (lo >>> 8) & 255, lo & 255]
}

export function isLoopbackHost(host) {
  if (typeof host !== "string") return false
  let h = host.trim().toLowerCase()
  if (h.startsWith("[") && h.endsWith("]")) h = h.slice(1, -1)
  if (h === "localhost" || h === "localhost.") return true
  if (net.isIP(h) === 6) {
    if (h === "::1") return true
    // WHATWG URL normalizes IPv4-mapped IPv6 to hex form such as ::ffff:7f00:1
    if (h.startsWith("::ffff:")) {
      const b = ipv4TailBytes(h.slice(7))
      return b !== null && b[0] === 127
    }
    // Also cover IPv4-compatible shorthand such as ::7f00:1 (top 96 bits all zero)
    if (h.startsWith("::") && !h.slice(2).includes("::")) {
      const b = ipv4TailBytes(h.slice(2))
      if (b !== null && b[0] === 127) return true
    }
    return false
  }
  if (net.isIP(h) === 4) return h.startsWith("127.")
  return false
}

function metadataRequestKind(value) {
  if (typeof value !== "string" || !value.trim()) return undefined
  let obj
  try {
    obj = JSON.parse(value)
  } catch {
    return undefined
  }
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return undefined
  return typeof obj.request_kind === "string" ? obj.request_kind : undefined
}

// True only for explicit Codex compaction markers (request_kind === "compaction").
// Prose mentioning compaction in user prompts never matches.
export function isCompactionRequest(inHeaders, body) {
  if (inHeaders && typeof inHeaders === "object") {
    for (const [k, v] of Object.entries(inHeaders)) {
      if (k.toLowerCase() !== "x-codex-turn-metadata") continue
      const raw = Array.isArray(v) ? v[0] : v
      if (metadataRequestKind(raw) === "compaction") return true
    }
  }
  if (body && typeof body === "object" && !Array.isArray(body)) {
    const cm = body.client_metadata
    if (cm && typeof cm === "object" && !Array.isArray(cm)) {
      if (cm.request_kind === "compaction") return true
      if (metadataRequestKind(cm["x-codex-turn-metadata"]) === "compaction") return true
    }
  }
  return false
}

export function sanitizeCompactionInput(input) {
  if (!Array.isArray(input)) return input
  return input.filter((it) => !(it && typeof it === "object" && (it.type === "reasoning" || it.type === "additional_tools")))
}

export function forwardHeaders(inHeaders, bodyBuffer) {
  const out = {}
  for (const [k, v] of Object.entries(inHeaders)) {
    if (v === undefined) continue
    const key = k.toLowerCase()
    if (HOP_BY_HOP.has(key) || key === "host" || key === "content-length") continue
    out[key] = Array.isArray(v) ? v.join(key === "cookie" ? "; " : ", ") : v
  }
  if (bodyBuffer !== null) {
    out["content-length"] = String(bodyBuffer.byteLength)
  }
  return out
}

// Build client-facing headers from an upstream fetch Headers object.
// Never forward stale content-encoding/content-length, never pass cross-origin
// Location values (client-side redirect following must not leak credentials off
// origin), and preserve all set-cookie entries via getSetCookie().
function buildClientHeaderMap(upstreamHeaders, targetOrigin) {
  const headers = {}
  upstreamHeaders.forEach((value, key) => {
    const lk = key.toLowerCase()
    if (HOP_BY_HOP.has(lk) || lk === "content-length" || lk === "content-encoding" || lk === "set-cookie") return
    if (lk === "location") {
      try {
        if (new URL(value, targetOrigin).origin !== targetOrigin) return
      } catch {
        return
      }
    }
    headers[lk] = value
  })
  const cookies = typeof upstreamHeaders.getSetCookie === "function" ? upstreamHeaders.getSetCookie() : []
  if (cookies.length) headers["set-cookie"] = cookies
  return headers
}

function writeBufferedUpstreamResponse(res, upstream, targetOrigin, buf) {
  const headers = buildClientHeaderMap(upstream.headers, targetOrigin)
  headers["content-length"] = String(buf.byteLength)
  res.writeHead(upstream.status, headers)
  res.end(buf)
}

function writeUpstreamResponse(res, upstream, targetOrigin) {
  const headers = buildClientHeaderMap(upstream.headers, targetOrigin)
  res.writeHead(upstream.status, headers)
  if (!upstream.body) {
    res.end()
    return
  }
  const stream = Readable.fromWeb(upstream.body)
  stream.on("error", () => {
    res.destroy()
  })
  res.on("close", () => {
    if (!res.writableEnded) stream.destroy()
  })
  stream.pipe(res)
}

function readBody(req, maxBytes) {
  return new Promise((resolve, reject) => {
    const chunks = []
    let size = 0
    let settled = false
    req.on("data", (chunk) => {
      if (settled) return
      size += chunk.length
      if (size > maxBytes) {
        settled = true
        req.pause()
        reject(Object.assign(new Error("request body too large"), { code: "BODY_TOO_LARGE" }))
        return
      }
      chunks.push(chunk)
    })
    req.on("end", () => {
      if (settled) return
      settled = true
      resolve(Buffer.concat(chunks))
    })
    req.on("error", (err) => {
      if (settled) return
      settled = true
      reject(err)
    })
  })
}

function sendJsonAndClose(req, res, status, payload) {
  if (res.headersSent || res.writableEnded) return
  res.writeHead(status, { "content-type": "application/json", connection: "close" })
  res.end(JSON.stringify(payload), () => {
    req.destroy()
  })
}

export function createTurnFoldProxy(opts) {
  let listenHost = opts.listenHost || "127.0.0.1"
  if (listenHost.startsWith("[") && listenHost.endsWith("]")) listenHost = listenHost.slice(1, -1)
  if (!isLoopbackHost(listenHost)) {
    throw new Error(`turn-fold: listen host must be loopback, got ${listenHost}`)
  }
  if (!opts.upstreamUrl) throw new Error("turn-fold: upstreamUrl is required")

  let upstreamBase
  try {
    upstreamBase = new URL(opts.upstreamUrl)
  } catch {
    throw new Error("turn-fold: upstreamUrl is not a valid URL")
  }
  if (upstreamBase.protocol !== "http:" && upstreamBase.protocol !== "https:") {
    throw new Error("turn-fold: upstreamUrl must use http or https")
  }
  if (upstreamBase.username || upstreamBase.password) {
    throw new Error("turn-fold: upstreamUrl must not contain embedded credentials (send auth via client headers)")
  }
  if ((upstreamBase.pathname !== "/" && upstreamBase.pathname !== "") || upstreamBase.search || upstreamBase.hash) {
    throw new Error("turn-fold: upstreamUrl must be origin-only (no path/query/hash); configure path prefix in client base_url")
  }

  // Optional dedicated upstream for Codex compaction requests (e.g. OneAPI yinhe-flash).
  // Unlike upstreamUrl, compactionUpstreamUrl may carry a base path prefix such as /v1.
  let compactionBase = null
  let compactionBasePath = ""
  const rawCompUpstream = typeof opts.compactionUpstreamUrl === "string" ? opts.compactionUpstreamUrl.trim() : ""
  if (rawCompUpstream) {
    try {
      compactionBase = new URL(rawCompUpstream)
    } catch {
      throw new Error("turn-fold: compactionUpstreamUrl is not a valid URL")
    }
    if (compactionBase.protocol !== "http:" && compactionBase.protocol !== "https:") {
      throw new Error("turn-fold: compactionUpstreamUrl must use http or https")
    }
    if (compactionBase.username || compactionBase.password) {
      throw new Error("turn-fold: compactionUpstreamUrl must not contain credentials")
    }
    if (compactionBase.search || compactionBase.hash) {
      throw new Error("turn-fold: compactionUpstreamUrl must not contain query or hash")
    }
    compactionBasePath = compactionBase.pathname.replace(/\/+$/, "")
  }
  const compactionModel =
    typeof opts.compactionModel === "string" && opts.compactionModel.trim()
      ? opts.compactionModel.trim()
      : "yinhe-flash"
  const compactionApiKeyEnv =
    typeof opts.compactionApiKeyEnv === "string" && opts.compactionApiKeyEnv.trim()
      ? opts.compactionApiKeyEnv.trim()
      : "ONEAPI_API_KEY"
  const compactionApiKeyOption = typeof opts.compactionApiKey === "string" ? opts.compactionApiKey : undefined
  const compactionTimeoutMs =
    Number.isFinite(opts.compactionTimeoutMs) && opts.compactionTimeoutMs > 0 ? opts.compactionTimeoutMs : 180_000
  const maxDrainBytes =
    Number.isInteger(opts.maxDrainBytes) && opts.maxDrainBytes > 0 ? opts.maxDrainBytes : MAX_BODY_BYTES
  const shutdownDrainMs =
    Number.isFinite(opts.shutdownDrainMs) && opts.shutdownDrainMs >= 0 ? opts.shutdownDrainMs : 3_000
  const setTimeoutImpl = opts.setTimeoutImpl || setTimeout
  const clearTimeoutImpl = opts.clearTimeoutImpl || clearTimeout

  const trigger = Number.isInteger(opts.trigger) ? opts.trigger : 90
  const keepTurns = Number.isInteger(opts.keepTurns) ? opts.keepTurns : 60
  const hardCap = Number.isInteger(opts.hardCap) ? opts.hardCap : 100
  const emergencyKeepTurns = Number.isInteger(opts.emergencyKeepTurns) ? opts.emergencyKeepTurns : 15
  if (!(trigger > keepTurns && keepTurns >= 1 && trigger < hardCap)) {
    throw new Error("turn-fold: require 1 <= keepTurns < trigger < hardCap")
  }
  if (!(emergencyKeepTurns >= 1 && emergencyKeepTurns < trigger)) {
    throw new Error("turn-fold: require 1 <= emergencyKeepTurns < trigger")
  }
  if (opts.noFoldModels != null && !Array.isArray(opts.noFoldModels) && !(opts.noFoldModels instanceof Set)) {
    throw new Error("turn-fold: noFoldModels must be an array or Set of model names")
  }
  const rawNoFold = opts.noFoldModels != null ? Array.from(opts.noFoldModels) : []
  for (const m of rawNoFold) {
    if (typeof m !== "string") throw new Error("turn-fold: noFoldModels entries must be strings")
  }
  const noFoldSet = new Set(rawNoFold.map((m) => m.trim()).filter(Boolean))
  const bodyBudgetBytes =
    opts.bodyBudgetBytes !== undefined
      ? Number.isInteger(opts.bodyBudgetBytes) && opts.bodyBudgetBytes >= 0
        ? opts.bodyBudgetBytes
        : (() => { throw new Error("turn-fold: bodyBudgetBytes must be a non-negative integer (0 disables)") })()
      : 180 * 1024
  if (opts.bodyBudgetItemCapBytes !== undefined && (!Number.isInteger(opts.bodyBudgetItemCapBytes) || opts.bodyBudgetItemCapBytes < 1024)) {
    throw new Error("turn-fold: bodyBudgetItemCapBytes must be an integer >= 1024")
  }
  if (opts.bodyBudgetKeepRecentTurns !== undefined && (!Number.isInteger(opts.bodyBudgetKeepRecentTurns) || opts.bodyBudgetKeepRecentTurns < 0)) {
    throw new Error("turn-fold: bodyBudgetKeepRecentTurns must be a non-negative integer")
  }
  const bodyBudgetItemCapBytes = opts.bodyBudgetItemCapBytes !== undefined ? opts.bodyBudgetItemCapBytes : 4 * 1024
  const bodyBudgetKeepRecentTurns = opts.bodyBudgetKeepRecentTurns !== undefined ? opts.bodyBudgetKeepRecentTurns : 8
  const upstreamTimeoutMs = Number.isFinite(opts.upstreamTimeoutMs) ? opts.upstreamTimeoutMs : 1_800_000
  const maxBodyBytes = Number.isInteger(opts.maxBodyBytes) && opts.maxBodyBytes > 0 ? opts.maxBodyBytes : MAX_BODY_BYTES
  const fetchImpl = opts.fetchImpl || globalThis.fetch
  const logger = opts.logger || console

  let boundPort = opts.port ?? 0

  const server = http.createServer(async (req, res) => {
    const clientAbort = new AbortController()
    const onClientClose = () => {
      if (!res.writableEnded) clientAbort.abort()
    }
    res.on("close", onClientClose)
    req.on("aborted", onClientClose)

    // Accept only origin-form request targets; never resolve //host or absolute-form URLs
    // into a foreign origin, and never let URL parsing throw outside a catch.
    const rawUrl = typeof req.url === "string" ? req.url : ""
    if (!rawUrl.startsWith("/") || rawUrl.startsWith("//") || rawUrl.startsWith("/\\")) {
      sendJsonAndClose(req, res, 400, { error: { message: "turn-fold: invalid request target (must be origin-form path)" } })
      return
    }
    let targetUrl
    try {
      targetUrl = new URL(upstreamBase.origin + rawUrl)
    } catch {
      sendJsonAndClose(req, res, 400, { error: { message: "turn-fold: invalid request URL" } })
      return
    }
    if (targetUrl.origin !== upstreamBase.origin) {
      sendJsonAndClose(req, res, 400, { error: { message: "turn-fold: target origin mismatch" } })
      return
    }

    const upPort = Number(targetUrl.port || (targetUrl.protocol === "https:" ? 443 : 80))
    if (isLoopbackHost(targetUrl.hostname) && upPort === boundPort) {
      sendJsonAndClose(req, res, 503, { error: { message: "turn-fold: upstream resolves to this proxy port (self-loop refused)" } })
      return
    }

    let rawBody
    try {
      rawBody = req.method === "GET" || req.method === "HEAD" ? null : await readBody(req, maxBodyBytes)
    } catch {
      sendJsonAndClose(req, res, 413, { error: { message: "turn-fold: request body too large" } })
      return
    }

    try {
      const pathname = targetUrl.pathname
      const contentEncoding = String(req.headers["content-encoding"] || "identity").toLowerCase()
      const canInspectBody =
        req.method === "POST" &&
        rawBody !== null &&
        rawBody.length > 0 &&
        (contentEncoding === "identity" || contentEncoding === "") &&
        pathname.endsWith("/responses")

      let parsedBody = null
      if (canInspectBody) {
        try {
          parsedBody = JSON.parse(rawBody.toString("utf8"))
        } catch {
          parsedBody = null
        }
      }

      const isCompReq =
        req.method === "POST" &&
        pathname.endsWith("/responses") &&
        isCompactionRequest(req.headers, parsedBody)
      const routeCompaction = compactionBase !== null && isCompReq

      if (routeCompaction) {
        // Never forward an unparsed body to the compaction upstream with main model settings.
        if (!parsedBody || typeof parsedBody !== "object" || Array.isArray(parsedBody)) {
          sendJsonAndClose(req, res, 400, {
            error: { message: "turn-fold: compaction request body must be a JSON object" },
          })
          return
        }

        const keyRaw =
          compactionApiKeyOption !== undefined ? compactionApiKeyOption : process.env[compactionApiKeyEnv]
        const key = typeof keyRaw === "string" ? keyRaw.trim() : ""
        if (!key) {
          sendJsonAndClose(req, res, 503, {
            error: {
              message: `turn-fold: compaction credential unavailable (compactionApiKey empty or env ${compactionApiKeyEnv} unset); request not sent to any upstream`,
            },
          })
          return
        }

        const compTargetUrl = new URL(compactionBase.origin + compactionBasePath + "/responses" + targetUrl.search)
        const compPort = Number(compTargetUrl.port || (compTargetUrl.protocol === "https:" ? 443 : 80))
        if (isLoopbackHost(compTargetUrl.hostname) && compPort === boundPort) {
          sendJsonAndClose(req, res, 503, { error: { message: "turn-fold: compaction upstream resolves to this proxy port (self-loop refused)" } })
          return
        }

        const compObj = { ...parsedBody, model: compactionModel, store: false }
        compObj.input = sanitizeCompactionInput(parsedBody.input)
        delete compObj.tools
        delete compObj.tool_choice
        delete compObj.parallel_tool_calls
        delete compObj.reasoning
        delete compObj.text
        delete compObj.include
        const compBodyToSend = Buffer.from(JSON.stringify(compObj), "utf8")

        // Forward only an explicit allowlist of safe headers; never pass gateway keys, cookies or custom tokens.
        const compHeaders = {
          "content-type": "application/json",
          "content-length": String(compBodyToSend.length),
          authorization: "Bearer " + key,
        }
        for (const safeName of ["user-agent", "accept", "originator", "openai-beta"]) {
          const val = req.headers[safeName]
          if (typeof val === "string" && val) compHeaders[safeName] = val
        }

        const { signal: compSignal } = makeSignalWithTimeout(clientAbort.signal, compactionTimeoutMs, res)
        const compUpstream = await fetchImpl(compTargetUrl, {
          method: "POST",
          headers: compHeaders,
          body: compBodyToSend,
          signal: compSignal,
          redirect: "manual",
        })
        logger.info?.(
          `turn-fold: routed compaction to ${compactionModel} (${compTargetUrl.origin}) status ${compUpstream.status}`,
        )
        writeUpstreamResponse(res, compUpstream, compTargetUrl.origin)
        return
      }

      let bodyToSend = rawBody
      if (!isCompReq && canInspectBody && parsedBody && typeof parsedBody === "object" && shouldFoldRequest(pathname, parsedBody, noFoldSet)) {
        const folded = foldResponsesInput(parsedBody.input, { trigger, keepTurns, hardCap })
        let baseInput = parsedBody.input
        if (folded) {
          baseInput = folded.input
          logger.info?.(
            `turn-fold: proactive fold blocks ${folded.beforeBlocks}->${folded.afterBlocks} users ${folded.beforeUsers}->${folded.afterUsers}`,
          )
        }
        let shrunk = null
        if (bodyBudgetBytes > 0) {
          shrunk = shrinkInputToBodyBudget(baseInput, {
            budgetBytes: bodyBudgetBytes,
            itemCapBytes: bodyBudgetItemCapBytes,
            keepRecentTurns: bodyBudgetKeepRecentTurns,
          })
        }
        if (shrunk) {
          bodyToSend = Buffer.from(JSON.stringify({ ...parsedBody, input: shrunk.input }), "utf8")
          logger.info?.(
            `turn-fold: body-budget shrink bytes ${shrunk.beforeBytes}->${shrunk.afterBytes} items=${shrunk.truncatedCount} model=${typeof parsedBody.model === "string" ? parsedBody.model : "?"}`,
          )
        } else if (folded) {
          bodyToSend = Buffer.from(JSON.stringify({ ...parsedBody, input: baseInput }), "utf8")
        }
      }

      const headers = forwardHeaders(req.headers, bodyToSend)

      const sendOnce = async (sendHeaders, sendBody) => {
        const { signal } = makeSignalWithTimeout(clientAbort.signal, upstreamTimeoutMs, res)
        return fetchImpl(targetUrl, {
          method: req.method || "POST",
          headers: sendHeaders,
          body: req.method === "GET" || req.method === "HEAD" ? undefined : sendBody,
          signal,
          redirect: "manual",
        })
      }

      let upstream = await sendOnce(headers, bodyToSend)

      if (
        upstream.status === 400 &&
        !isCompReq &&
        canInspectBody &&
        parsedBody &&
        shouldFoldRequest(pathname, parsedBody, noFoldSet) &&
        !clientAbort.signal.aborted
      ) {
        const chunks = []
        let total = 0
        let truncated = false
        if (upstream.body) {
          for await (const chunk of upstream.body) {
            total += chunk.length
            chunks.push(Buffer.from(chunk))
            if (total > maxDrainBytes) {
              truncated = true
              break
            }
          }
        }
        if (truncated) {
          await upstream.body?.cancel?.().catch(() => {})
          sendJsonAndClose(req, res, 502, {
            error: { message: "turn-fold: upstream 400 body exceeded drain limit" },
          })
          return
        }
        const errBuffer = Buffer.concat(chunks)
        let replaced = false
        if (!truncated && !clientAbort.signal.aborted && isTurnLimitError(400, errBuffer.toString("utf8"))) {
          const emergency = emergencyFoldInput(parsedBody.input, {
            keepTurns: emergencyKeepTurns,
            hardCap,
          })
          if (emergency && !clientAbort.signal.aborted) {
            let retryInput = emergency.input
            if (bodyBudgetBytes > 0) {
              const retryShrunk = shrinkInputToBodyBudget(retryInput, {
                budgetBytes: bodyBudgetBytes,
                itemCapBytes: bodyBudgetItemCapBytes,
                keepRecentTurns: bodyBudgetKeepRecentTurns,
              })
              if (retryShrunk) retryInput = retryShrunk.input
            }
            const retryBody = Buffer.from(JSON.stringify({ ...parsedBody, input: retryInput }), "utf8")
            const retryHeaders = forwardHeaders(req.headers, retryBody)
            try {
              const retryUpstream = await sendOnce(retryHeaders, retryBody)
              logger.info?.(
                `turn-fold: emergency 400 fold to blocks=${emergency.afterBlocks}; upstream retry status ${retryUpstream.status}`,
              )
              upstream = retryUpstream
              replaced = true
            } catch {
              logger.warn?.("turn-fold: emergency retry failed at transport; returning original upstream 400")
            }
          }
        }
        if (!replaced) {
          writeBufferedUpstreamResponse(res, upstream, targetUrl.origin, errBuffer)
          return
        }
      }

      writeUpstreamResponse(res, upstream, targetUrl.origin)
    } catch (err) {
      if (res.headersSent) {
        res.destroy()
        return
      }
      if (clientAbort.signal.aborted) {
        res.end()
        return
      }
      logger.warn?.(`turn-fold: upstream request failed (${err && err.name ? err.name : "error"})`)
      res.writeHead(502, { "content-type": "application/json" })
      res.end(JSON.stringify({ error: { message: "turn-fold: upstream connection failed" } }))
    }
  })

  const makeSignalWithTimeout = (clientSignal, timeoutMs, res) => {
    const ctrl = new AbortController()
    const timer = setTimeoutImpl(() => ctrl.abort(), timeoutMs)
    res.once("close", () => clearTimeoutImpl(timer))
    return { signal: AbortSignal.any([clientSignal, ctrl.signal]), timer }
  }

  return {
    server,
    noFoldModels: Array.from(noFoldSet),
    listen() {
      return new Promise((resolve, reject) => {
        const onError = (err) => reject(err)
        server.once("error", onError)
        server.listen(boundPort, listenHost, () => {
          server.off("error", onError)
          const addr = server.address()
          boundPort = addr.port
          resolve(addr)
        })
      })
    },
    close(closeOpts = {}) {
      const drainMs =
        Number.isFinite(closeOpts.drainMs) && closeOpts.drainMs >= 0 ? closeOpts.drainMs : shutdownDrainMs
      return new Promise((resolve) => {
        let settled = false
        let timer = null
        const done = () => {
          if (settled) return
          settled = true
          if (timer) clearTimeoutImpl(timer)
          resolve()
        }
        server.close(done)
        if (typeof server.closeIdleConnections === "function") server.closeIdleConnections()
        timer = setTimeoutImpl(() => {
          server.closeAllConnections?.()
          done()
        }, drainMs)
        if (timer && typeof timer.unref === "function") timer.unref()
      })
    },
  }
}
