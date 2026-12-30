import { test } from "node:test"
import assert from "node:assert/strict"
import http from "node:http"
import net from "node:net"
import zlib from "node:zlib"
import {
  createTurnFoldProxy,
  isTurnLimitError,
  isLoopbackHost,
  forwardHeaders,
  isCompactionRequest,
} from "../src/server.mjs"
import { NOTICE } from "../src/fold.mjs"

const SSE_BODY =
  'data: {"type":"response.output_text.delta","delta":"hello-stream"}\n\ndata: [DONE]\n\n'

function bigInput(turns) {
  const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "initial task" }] }]
  for (let i = 0; i < turns; i++) {
    input.push({ type: "function_call", call_id: `c_${i}`, name: "exec_command", arguments: '{"cmd":"echo 1"}' })
    input.push({ type: "function_call_output", call_id: `c_${i}`, output: "1" })
  }
  return input
}

async function startMock(handler) {
  const server = http.createServer(handler)
  await new Promise((r) => server.listen(0, "127.0.0.1", r))
  return {
    server,
    port: server.address().port,
    close: () => new Promise((r) => {
      server.closeAllConnections?.()
      server.close(r)
    }),
  }
}

async function startProxy(upstreamUrl, extra = {}) {
  const proxy = createTurnFoldProxy({
    listenHost: "127.0.0.1",
    port: 0,
    upstreamUrl,
    trigger: 90,
    keepTurns: 60,
    hardCap: 100,
    emergencyKeepTurns: 15,
    ...extra,
  })
  const addr = await proxy.listen()
  return { proxy, port: addr.port, url: `http://127.0.0.1:${addr.port}` }
}

function rawHttpRequest(options, bodyStr, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    const req = http.request(options, (res) => {
      const chunks = []
      res.on("data", (c) => chunks.push(c))
      res.on("end", () => resolve({ status: res.statusCode, headers: res.headers, body: Buffer.concat(chunks) }))
      res.on("error", reject)
    })
    req.setTimeout(timeoutMs, () => {
      req.destroy(new Error("rawHttpRequest timeout"))
    })
    req.on("error", reject)
    if (bodyStr !== undefined && bodyStr !== null) req.write(bodyStr)
    req.end()
  })
}

function rawTcpStatusLine(port, requestTarget) {
  return new Promise((resolve, reject) => {
    const sock = net.createConnection({ host: "127.0.0.1", port })
    let data = ""
    const timer = setTimeout(() => {
      sock.destroy()
      reject(new Error(`raw TCP timeout for target ${requestTarget}`))
    }, 4000)
    sock.on("connect", () => {
      sock.write(`POST ${requestTarget} HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nConnection: close\r\nContent-Length: 2\r\n\r\n{}`)
    })
    sock.on("data", (c) => {
      data += c.toString("latin1")
    })
    sock.on("close", () => {
      clearTimeout(timer)
      const m = /^HTTP\/1\.[01]\s+(\d{3})/.exec(data)
      resolve({ status: m ? Number(m[1]) : 0, raw: data })
    })
    sock.on("error", (e) => {
      clearTimeout(timer)
      reject(e)
    })
  })
}

test("pure helpers: isTurnLimitError, isLoopbackHost, forwardHeaders", () => {
  // Turn-limit positives (structured code or anchored message)
  assert.equal(isTurnLimitError(400, '{"error":{"code":"session_turn_limit_exceeded","message":"x"}}'), true)
  assert.equal(isTurnLimitError(400, '{"error":{"message":"\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 105 \u8f6e"}}'), true)
  assert.equal(isTurnLimitError(400, '{"error":{"message":"\u5df2\u6ee1 100 \u8f6e\uff0c\u8bf7\u65b0\u5f00\u4f1a\u8bdd"}}'), false) // requires full session-limit prefix
  assert.equal(isTurnLimitError(400, '{"error":{"message":"\u5f53\u524d\u4f1a\u8bdd\u5df2\u6ee1 100 \u8f6e\uff0c\u8bf7\u65b0\u5f00\u4f1a\u8bdd"}}'), true)
  assert.equal(isTurnLimitError(400, '{"error":{"message":"This conversation has reached 100 model turns."}}'), true)
  assert.equal(isTurnLimitError(400, '{"error":{"message":"reached 100 model turns"}}'), true)
  assert.equal(isTurnLimitError(400, '{"error":{"message":"reached 105 turns"}}'), true)

  // Turn-limit negatives: echoed strings, conflicting policy codes/types, malformed JSON, non-400
  assert.equal(isTurnLimitError(400, '{"error":{"code":"cyber_policy","message":"\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650"}}'), false)
  assert.equal(isTurnLimitError(400, '{"error":{"code":"invalid_request","message":"echo: session_turn_limit_exceeded in user text"}}'), false)
  assert.equal(isTurnLimitError(400, '{"error":{"code":"invalid_request","message":"prompt had This conversation has reached 100 model turns"}}'), false)
  assert.equal(isTurnLimitError(400, '{"error":{"code":"rate_limit_exceeded","message":"reached 100 model turns"}}'), false)
  assert.equal(isTurnLimitError(400, '{"detail":"session_turn_limit_exceeded","error":{"message":"other"}}'), false)
  assert.equal(isTurnLimitError(400, '{"error":{"code":"session_turn_limit_exceeded"'), false)
  assert.equal(isTurnLimitError(403, '{"error":{"code":"session_turn_limit_exceeded"}}'), false)
  assert.equal(isTurnLimitError(429, "reached 100 model turns"), false)

  // isLoopbackHost incl bracketed IPv6 and IPv4-mapped IPv6
  assert.equal(isLoopbackHost("127.0.0.1"), true)
  assert.equal(isLoopbackHost("localhost"), true)
  assert.equal(isLoopbackHost("localhost."), true)
  assert.equal(isLoopbackHost("::1"), true)
  assert.equal(isLoopbackHost("[::1]"), true)
  assert.equal(isLoopbackHost("[::ffff:127.0.0.1]"), true)
  assert.equal(isLoopbackHost("::2"), false)
  assert.equal(isLoopbackHost("[2001:db8::1]"), false)
  assert.equal(isLoopbackHost("192.168.1.1"), false)
  assert.equal(isLoopbackHost("0.0.0.0"), false)

  // forwardHeaders arrays and hop-by-hop stripping
  const fh = forwardHeaders(
    { cookie: ["a=1", "b=2"], "x-multi": ["a", "b"], host: "x", connection: "keep-alive", "content-length": "999" },
    Buffer.from("{}"),
  )
  assert.equal(fh["cookie"], "a=1; b=2")
  assert.equal(fh["x-multi"], "a, b")
  assert.equal(fh["host"], undefined)
  assert.equal(fh["connection"], undefined)
  assert.equal(fh["content-length"], "2")
})

test("proxy refuses non-loopback listen hosts and non-origin/credential upstream URLs at construction", () => {
  for (const bad of ["0.0.0.0", "192.168.1.10", "::", "[2001:db8::1]"]) {
    assert.throws(() => createTurnFoldProxy({ listenHost: bad, upstreamUrl: "http://127.0.0.1:1" }), /loopback/)
  }
  assert.throws(() => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: "http://127.0.0.1:20128/api/v1" }), /origin-only/)
  assert.throws(() => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: "http://127.0.0.1:20128?q=1" }), /origin-only/)
  assert.throws(() => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: "ftp://127.0.0.1:1" }), /http or https/)
  let credErr = ""
  try {
    createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: "http://user:supersecretpw@127.0.0.1:20128" })
  } catch (e) {
    credErr = e.message
  }
  assert.match(credErr, /credentials/)
  assert.ok(!credErr.includes("supersecretpw"), "error message must not echo secret from upstream URL")
  assert.doesNotThrow(() => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: "http://127.0.0.1:20128" }))
  assert.doesNotThrow(() => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: "http://127.0.0.1:20128/" }))
})

test("isCompactionRequest matches only explicit compaction metadata markers", () => {
  assert.equal(isCompactionRequest({ "x-codex-turn-metadata": '{"request_kind":"compaction"}' }, null), true)
  assert.equal(isCompactionRequest({ "X-Codex-Turn-Metadata": '{"request_kind":"compaction"}' }, {}), true)
  assert.equal(
    isCompactionRequest({}, { client_metadata: { "x-codex-turn-metadata": '{"request_kind":"compaction"}' } }),
    true,
  )
  assert.equal(isCompactionRequest({}, { client_metadata: { request_kind: "compaction" } }), true)

  assert.equal(isCompactionRequest({ "x-codex-turn-metadata": '{"request_kind":"turn"}' }, null), false)
  assert.equal(isCompactionRequest({}, { client_metadata: { request_kind: "memory" } }), false)
  assert.equal(isCompactionRequest({ "x-codex-turn-metadata": '{"request_kind":"prewarm"}' }, null), false)
  assert.equal(
    isCompactionRequest({ "x-codex-turn-metadata": "{not json" }, { input: [{ type: "message", content: "request_kind compaction" }] }),
    false,
  )
  assert.equal(isCompactionRequest({}, { input: [{ type: "message", content: "please compact this" }] }), false)
  assert.equal(isCompactionRequest({}, null), false)
  assert.equal(isCompactionRequest({}, { client_metadata: { "x-codex-turn-metadata": { request_kind: "compaction" } } }), false)
  assert.equal(isCompactionRequest({}, { client_metadata: { "x-codex-turn-metadata": ["compaction"] } }), false)
  assert.equal(isCompactionRequest({}, { client_metadata: 42 }), false)
  assert.equal(isCompactionRequest(null, [1, 2, 3]), false)
})

test("compaction routes to Flash model/upstream with its own credential and sanitized body; normal turns stay on main", async () => {
  const mainRequests = []
  const flashRequests = []
  const mainKey = "main-" + "test-key"
  const flashKey = "flash-" + "test-key"
  const makeHandler = (requests) => async (req, res) => {
    const chunks = []
    for await (const chunk of req) chunks.push(chunk)
    requests.push({
      path: req.url,
      body: JSON.parse(Buffer.concat(chunks).toString("utf8")),
      authHeader: req.headers.authorization || "",
      xApiKey: req.headers["x-api-key"] || "",
      apiKeyAlt: req.headers["api-key"] || "",
      cookie: req.headers.cookie || "",
    })
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  }
  const main = await startMock(makeHandler(mainRequests))
  const flash = await startMock(makeHandler(flashRequests))
  const envName = "TURN_FOLD_TEST_FLASH_KEY"
  const oldKey = process.env[envName]
  process.env[envName] = flashKey
  const p = await startProxy("http://127.0.0.1:" + main.port, {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port + "/v1",
    compactionModel: "yinhe-flash",
    compactionApiKeyEnv: envName,
  })
  try {
    const compact = await fetch(p.url + "/api/v1/responses", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: "Bearer " + mainKey,
        "x-api-key": mainKey,
        "api-key": "alt-main-key",
        cookie: "session=super-private-cookie",
        "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }),
      },
      body: JSON.stringify({
        model: "main-model",
        store: true,
        tools: [{ type: "function", name: "exec_command", parameters: { type: "object" } }],
        tool_choice: "auto",
        reasoning: { effort: "max" },
        input: [
          { type: "message", role: "user", content: [{ type: "input_text", text: "task BLUE-42" }] },
          { type: "reasoning", summary: [], encrypted_content: "opaque-blob" },
          { type: "function_call", call_id: "c1", name: "exec_command", arguments: "{}" },
          { type: "function_call_output", call_id: "c1", output: "ok" },
          { type: "message", role: "user", content: [{ type: "input_text", text: "summarize history" }] },
        ],
      }),
    })
    assert.equal(compact.status, 200)
    assert.equal(mainRequests.length, 0, "compaction must not hit main upstream")
    assert.equal(flashRequests.length, 1, "exactly one request to Flash")
    const fr = flashRequests[0]
    assert.equal(fr.path, "/v1/responses")
    assert.equal(fr.body.model, "yinhe-flash")
    assert.equal(fr.authHeader, "Bearer " + flashKey)
    assert.equal(fr.xApiKey, "", "main x-api-key must not be forwarded to Flash")
    assert.equal(fr.apiKeyAlt, "", "main api-key must not be forwarded to Flash")
    assert.equal(fr.cookie, "", "client cookie must not be forwarded to Flash")
    assert.equal(fr.body.store, false)
    assert.equal(fr.body.tools, undefined)
    assert.equal(fr.body.tool_choice, undefined)
    assert.equal(fr.body.reasoning, undefined)
    const types = fr.body.input.map((it) => it.type)
    assert.deepEqual(types, ["message", "function_call", "function_call_output", "message"])
    assert.ok(JSON.stringify(fr.body.input).includes("BLUE-42"), "task content preserved")

    // Ordinary turn with no metadata -> main upstream untouched
    const ordinary = await fetch(p.url + "/api/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json", authorization: "Bearer " + mainKey, "x-api-key": mainKey },
      body: JSON.stringify({ model: "main-model", input: [{ type: "message", role: "user", content: "task" }] }),
    })
    assert.equal(ordinary.status, 200)
    await ordinary.text()
    assert.equal(mainRequests.length, 1)
    assert.equal(mainRequests[0].path, "/api/v1/responses")
    assert.equal(mainRequests[0].body.model, "main-model")
    assert.equal(mainRequests[0].authHeader, "Bearer " + mainKey)
    assert.equal(mainRequests[0].xApiKey, mainKey, "normal turns keep client x-api-key on main upstream")
    assert.equal(flashRequests.length, 1)

    // Explicit turn metadata -> main upstream
    const turnMarked = await fetch(p.url + "/api/v1/responses", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: "Bearer " + mainKey,
        "x-codex-turn-metadata": JSON.stringify({ request_kind: "turn" }),
      },
      body: JSON.stringify({ model: "main-model", input: [{ type: "message", role: "user", content: "please compact text" }] }),
    })
    assert.equal(turnMarked.status, 200)
    assert.equal(mainRequests.length, 2)
    assert.equal(flashRequests.length, 1)
  } finally {
    await p.proxy.close()
    await main.close()
    await flash.close()
    if (oldKey === undefined) delete process.env[envName]
    else process.env[envName] = oldKey
  }
})

test("compaction body client_metadata markers also route, default ONEAPI_API_KEY env works, and fold is bypassed", async () => {
  const mainRequests = []
  const flashRequests = []
  const makeHandler = (requests) => async (req, res) => {
    const chunks = []
    for await (const chunk of req) chunks.push(chunk)
    requests.push({
      body: JSON.parse(Buffer.concat(chunks).toString("utf8")),
      authHeader: req.headers.authorization || "",
    })
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  }
  const main = await startMock(makeHandler(mainRequests))
  const flash = await startMock(makeHandler(flashRequests))
  const defaultEnv = "ONEAPI_API_KEY"
  const oldDefault = process.env[defaultEnv]
  process.env[defaultEnv] = "oneapi-default-test-key"
  // Tiny trigger: if fold erroneously ran on compaction it would collapse blocks
  const logs = []
  const loggerSpy = { info: (m) => logs.push(String(m)), warn: (m) => logs.push(String(m)) }
  const p = await startProxy("http://127.0.0.1:" + main.port, {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port,
    compactionModel: "yinhe-flash",
    trigger: 6,
    keepTurns: 3,
    emergencyKeepTurns: 2,
    hardCap: 20,
    logger: loggerSpy,
  })
  try {
    // Form 1: body client_metadata["x-codex-turn-metadata"] with many blocks
    const manyBlocks = bigInput(25)
    const r1 = await fetch(p.url + "/api/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json", authorization: "Bearer main-key" },
      body: JSON.stringify({
        model: "main-model",
        client_metadata: { "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }) },
        input: manyBlocks,
      }),
    })
    assert.equal(r1.status, 200)
    assert.equal(flashRequests.length, 1)
    assert.equal(flashRequests[0].authHeader, "Bearer oneapi-default-test-key")
    // 25 function_call blocks = 50 items + 1 initial user message = 51 items, none folded
    assert.equal(flashRequests[0].body.input.length, manyBlocks.length, "compaction input must not be folded")
    assert.ok(!JSON.stringify(flashRequests[0].body.input).includes(NOTICE), "no fold NOTICE injected")
    assert.ok(!logs.some((l) => l.includes("proactive fold")), "proactive fold must not run for compaction: " + JSON.stringify(logs))

    // Form 2: flat client_metadata.request_kind
    const r2 = await fetch(p.url + "/api/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "main-model",
        client_metadata: { request_kind: "compaction" },
        input: [{ type: "message", role: "user", content: "sum" }],
      }),
    })
    assert.equal(r2.status, 200)
    assert.equal(flashRequests.length, 2)
    assert.equal(mainRequests.length, 0)
  } finally {
    await p.proxy.close()
    await main.close()
    await flash.close()
    if (oldDefault === undefined) delete process.env[defaultEnv]
    else process.env[defaultEnv] = oldDefault
  }
})

test("compaction body omitting model and store gets compactionModel and store=false defaults", async () => {
  let got = null
  const flash = await startMock(async (req, res) => {
    const chunks = []
    for await (const c of req) chunks.push(c)
    got = JSON.parse(Buffer.concat(chunks).toString("utf8"))
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  })
  const p = await startProxy("http://127.0.0.1:9", {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port + "/v1",
    compactionApiKey: "default-model-test-key",
  })
  try {
    const res = await fetch(p.url + "/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json", "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }) },
      body: JSON.stringify({ input: [{ type: "message", role: "user", content: "summarize" }] }),
    })
    assert.equal(res.status, 200)
    await res.text()
    assert.ok(got !== null)
    assert.equal(got.model, "yinhe-flash")
    assert.equal(got.store, false)
  } finally {
    await p.proxy.close()
    await flash.close()
  }
})

test("compaction 400 from Flash is returned directly without emergency fold or fallback to main", async () => {
  let mainHits = 0
  let flashHits = 0
  const main = await startMock(async (req, res) => {
    mainHits++
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  })
  const flash = await startMock(async (req, res) => {
    flashHits++
    for await (const c of req) void c
    res.writeHead(400, { "content-type": "application/json" })
    res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "reached 100 model turns" } }))
  })
  const p = await startProxy("http://127.0.0.1:" + main.port, {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port + "/v1",
    compactionApiKey: "explicit-test-compaction-key",
  })
  try {
    const res = await fetch(p.url + "/v1/responses", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }),
      },
      body: JSON.stringify({ model: "main-model", input: bigInput(30) }),
    })
    assert.equal(res.status, 400)
    const j = await res.json()
    assert.equal(j.error.code, "session_turn_limit_exceeded")
    assert.equal(flashHits, 1, "compaction is attempted once on Flash, never retried into fold loop")
    assert.equal(mainHits, 0, "compaction failure must never fall back to main upstream")
  } finally {
    await p.proxy.close()
    await main.close()
    await flash.close()
  }
})

test("proxy fails closed with 503 and zero upstream calls when Flash compaction key is unavailable", async () => {
  let mainHits = 0
  let flashHits = 0
  const main = await startMock(async (req, res) => {
    mainHits++
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  })
  const flash = await startMock(async (req, res) => {
    flashHits++
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  })
  const envName = "TURN_FOLD_TEST_MISSING_FLASH_KEY"
  const old = process.env[envName]
  delete process.env[envName]
  const p = await startProxy("http://127.0.0.1:" + main.port, {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port + "/v1",
    compactionModel: "yinhe-flash",
    compactionApiKeyEnv: envName,
  })
  try {
    const response = await fetch(p.url + "/v1/responses", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: "Bearer main-key",
        "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }),
      },
      body: JSON.stringify({ model: "main-model", input: [{ type: "message", role: "user", content: "history" }] }),
    })
    assert.equal(response.status, 503)
    assert.match((await response.json()).error.message, /compaction credential/i)
    assert.equal(flashHits, 0)
    assert.equal(mainHits, 0)
  } finally {
    await p.proxy.close()
    await main.close()
    await flash.close()
    if (old !== undefined) process.env[envName] = old
  }
})

test("compaction upstream URL validation and self-loop refusal", async () => {
  let errMsg = ""
  try {
    createTurnFoldProxy({
      listenHost: "127.0.0.1",
      upstreamUrl: "http://127.0.0.1:9",
      compactionUpstreamUrl: "http://user:supersecretpw@127.0.0.1:1/v1",
    })
  } catch (e) {
    errMsg = e.message
  }
  assert.match(errMsg, /credentials/)
  assert.ok(!errMsg.includes("supersecretpw"))
  assert.throws(
    () => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: "http://127.0.0.1:9", compactionUpstreamUrl: "ftp://127.0.0.1/v1" }),
    /http or https/,
  )
  assert.throws(
    () => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: "http://127.0.0.1:9", compactionUpstreamUrl: "http://127.0.0.1:9/v1?x=1" }),
    /query or hash/,
  )

  // Reserve a free port and bind proxy + compactionUpstreamUrl to that same port to trigger self-loop guard
  const tmpSrv = net.createServer()
  await new Promise((r) => tmpSrv.listen(0, "127.0.0.1", r))
  const reservedPort = tmpSrv.address().port
  await new Promise((r) => tmpSrv.close(r))

  const proxy = createTurnFoldProxy({
    listenHost: "127.0.0.1",
    port: reservedPort,
    upstreamUrl: "http://127.0.0.1:9",
    compactionUpstreamUrl: `http://127.0.0.1:${reservedPort}/v1`,
    compactionApiKey: "k-test",
  })
  await proxy.listen()
  try {
    const res = await fetch(`http://127.0.0.1:${reservedPort}/api/v1/responses`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }),
      },
      body: JSON.stringify({ model: "m", input: [] }),
    })
    assert.equal(res.status, 503)
    assert.match((await res.json()).error.message, /self-loop/)
  } finally {
    await proxy.close()
  }
})

test("isCompactionRequest IPv4-mapped hex loopback and compaction self-loop via URL-normalized hostname are refused", async () => {
  const normalized = new URL("http://[::ffff:127.0.0.1]:1234").hostname
  assert.equal(isLoopbackHost(normalized), true, `normalized hostname ${normalized} must be loopback`)
  assert.equal(isLoopbackHost("[::ffff:7f00:1]"), true)
  assert.equal(isLoopbackHost("::ffff:7f00:0001"), true)
  assert.equal(isLoopbackHost("::7f00:1"), true)
  assert.equal(isLoopbackHost("[::ffff:8.8.8.8]"), false, "non-127 IPv4-mapped must be false")
  assert.equal(isLoopbackHost("::808:808"), false, "non-127 IPv4-compatible must be false")
  assert.equal(isLoopbackHost("::2"), false)

  const tmpSrv = net.createServer()
  await new Promise((r) => tmpSrv.listen(0, "127.0.0.1", r))
  const reservedPort = tmpSrv.address().port
  await new Promise((r) => tmpSrv.close(r))

  for (const hostPart of ["[::ffff:127.0.0.1]", "[::ffff:7f00:1]"]) {
    const proxy = createTurnFoldProxy({
      listenHost: "127.0.0.1",
      port: reservedPort,
      upstreamUrl: "http://127.0.0.1:9",
      compactionUpstreamUrl: `http://${hostPart}:${reservedPort}/v1`,
      compactionApiKey: "k-test",
    })
    await proxy.listen()
    try {
      const res = await fetch(`http://127.0.0.1:${reservedPort}/api/v1/responses`, {
        method: "POST",
        headers: { "content-type": "application/json", "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }) },
        body: JSON.stringify({ model: "m", input: [] }),
      })
      assert.equal(res.status, 503, `self-loop via ${hostPart} must be refused`)
      assert.match((await res.json()).error.message, /self-loop/)
    } finally {
      await proxy.close()
    }
  }
})

test("compaction header marker with non-JSON, gzip, empty or array body fails closed with 400 and zero upstream calls", async () => {
  let mainHits = 0
  let flashHits = 0
  const main = await startMock(async (req, res) => {
    mainHits++
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" }); res.end(SSE_BODY)
  })
  const flash = await startMock(async (req, res) => {
    flashHits++
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" }); res.end(SSE_BODY)
  })
  const p = await startProxy("http://127.0.0.1:" + main.port, {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port + "/v1",
    compactionApiKey: "explicit-compaction-key",
  })
  try {
    const cases = [
      { body: "plain text not json", headers: {} },
      { body: zlib.gzipSync(Buffer.from('{"model":"m"}')), headers: { "content-encoding": "gzip" } },
      { body: "", headers: {} },
      { body: "[1,2,3]", headers: {} },
      { body: "123", headers: {} },
    ]
    for (const c of cases) {
      const res = await fetch(p.url + "/api/v1/responses", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }),
          ...c.headers,
        },
        body: c.body,
      })
      assert.equal(res.status, 400, `non-object body must get 400 (got ${res.status})`)
      assert.match((await res.json()).error.message, /JSON object/)
    }
    assert.equal(flashHits, 0, "no unsanitized body may reach Flash")
    assert.equal(mainHits, 0, "failed compaction must not fall back to main")
  } finally {
    await p.proxy.close()
    await main.close()
    await flash.close()
  }
})

test("explicit empty compactionApiKey fails closed 503 even when env key is set", async () => {
  let flashHits = 0
  const flash = await startMock(async (req, res) => {
    flashHits++
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" }); res.end(SSE_BODY)
  })
  const envName = "TURN_FOLD_TEST_EMPTY_OPT_ENV"
  const old = process.env[envName]
  process.env[envName] = "env-key-should-not-be-used"
  const p = await startProxy("http://127.0.0.1:9", {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port + "/v1",
    compactionApiKey: "   ",
    compactionApiKeyEnv: envName,
  })
  try {
    const res = await fetch(p.url + "/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json", "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }) },
      body: JSON.stringify({ model: "m", input: [] }),
    })
    assert.equal(res.status, 503)
    assert.match((await res.json()).error.message, /compaction credential/i)
    assert.equal(flashHits, 0)
  } finally {
    await p.proxy.close()
    await flash.close()
    if (old === undefined) delete process.env[envName]
    else process.env[envName] = old
  }
})

test("compaction upstream 401/429/502 pass through unchanged; cross-origin 302 Location stripped and never followed", async () => {
  const statuses = [401, 429, 502]
  let mainHits = 0
  let flashHits = 0
  let decoyHits = 0
  const decoy = await startMock(async (req, res) => {
    decoyHits++
    res.writeHead(200); res.end("should never be hit")
  })
  const main = await startMock(async (req, res) => {
    mainHits++
    res.writeHead(200, { "content-type": "text/event-stream" }); res.end(SSE_BODY)
  })
  const flash = await startMock(async (req, res) => {
    flashHits++
    for await (const c of req) void c
    if (flashHits <= 3) {
      const st = statuses[flashHits - 1]
      res.writeHead(st, { "content-type": "application/json" })
      res.end(JSON.stringify({ error: { message: `flash error ${st}` } }))
      return
    }
    res.writeHead(302, { Location: `http://127.0.0.1:${decoy.port}/steal` })
    res.end()
  })
  const p = await startProxy("http://127.0.0.1:" + main.port, {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port + "/v1/",
    compactionApiKey: "comp-key",
  })
  try {
    for (const st of statuses) {
      const res = await fetch(p.url + "/v1/responses", {
        method: "POST",
        headers: { "content-type": "application/json", "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }) },
        body: JSON.stringify({ model: "m", input: [{ role: "user", type: "message", content: "x" }] }),
      })
      assert.equal(res.status, st)
      const j = await res.json()
      assert.equal(j.error.message, `flash error ${st}`)
    }
    const redir = await fetch(p.url + "/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json", "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }) },
      body: JSON.stringify({ model: "m", input: [] }),
    })
    assert.equal(redir.status, 302)
    assert.equal(redir.headers.get("location"), null, "cross-origin redirect Location must be stripped on compaction route")
    await redir.text()
    assert.equal(flashHits, 4, "each compaction call hits Flash exactly once, no retries")
    assert.equal(mainHits, 0)
    assert.equal(decoyHits, 0)
  } finally {
    await p.proxy.close()
    await main.close()
    await flash.close()
    await decoy.close()
  }
})

test("compaction client disconnect cancels in-flight Flash upstream fetch promptly", async () => {
  let flashSawRequest = false
  let flashSocketClosed = false
  let notifyClosed = null
  const closedPromise = new Promise((r) => { notifyClosed = r })
  let hangTimer = null
  const flash = await startMock(async (req, res) => {
    for await (const c of req) void c
    flashSawRequest = true
    res.on("close", () => {
      flashSocketClosed = true
      notifyClosed()
    })
    hangTimer = setTimeout(() => {
      if (!res.writableEnded) {
        res.writeHead(200, { "content-type": "application/json" })
        res.end("{}")
      }
    }, 8000)
  })
  const p = await startProxy("http://127.0.0.1:9", {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port + "/v1",
    compactionApiKey: "comp-key",
  })
  try {
    const body = JSON.stringify({ model: "m", input: [{ type: "message", role: "user", content: "hi" }] })
    const creq = http.request(
      {
        host: "127.0.0.1",
        port: p.port,
        path: "/api/v1/responses",
        method: "POST",
        headers: {
          "content-type": "application/json",
          "content-length": Buffer.byteLength(body),
          "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }),
        },
      },
      (res) => res.resume(),
    )
    creq.on("error", () => {})
    creq.end(body)
    // Wait until Flash mock received request and started hanging
    for (let i = 0; i < 50 && !flashSawRequest; i++) await new Promise((r) => setTimeout(r, 20))
    assert.equal(flashSawRequest, true)
    const t0 = Date.now()
    creq.destroy()
    await Promise.race([closedPromise, new Promise((r) => setTimeout(r, 3000))])
    const closedMs = Date.now() - t0
    assert.equal(flashSocketClosed, true, "Flash upstream socket must close after client disconnect")
    assert.ok(closedMs < 3000, `Flash upstream socket closed too slowly: ${closedMs}ms`)
  } finally {
    if (hangTimer) clearTimeout(hangTimer)
    await p.proxy.close()
    await flash.close()
  }
})

test("proxy origin-form enforcement: absolute-form, //host, /\\host, ///host and //[ rejected with 400, zero off-origin hits, no crash", async () => {
  let decoyHits = 0
  const decoy = await startMock(async (req, res) => {
    decoyHits++
    for await (const c of req) void c
    res.writeHead(200)
    res.end("DECOY")
  })
  let realHits = 0
  const mock = await startMock(async (req, res) => {
    realHits++
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const badTargets = [
      `http://127.0.0.1:${decoy.port}/v1/responses`,
      `//127.0.0.1:${decoy.port}/v1/responses`,
      `/\\127.0.0.1:${decoy.port}/v1/responses`,
      "///evil.example/v1/responses",
      "//[",
      "https://evil.example/x",
    ]
    for (const t of badTargets) {
      const r = await rawTcpStatusLine(p.port, t)
      assert.equal(r.status, 400, `target ${t} must get HTTP 400, got ${r.status}`)
    }
    assert.equal(decoyHits, 0, "off-origin decoy server must receive 0 requests")

    // Proxy still alive and serving normal origin-form traffic
    const ok = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ input: bigInput(2) }),
    })
    assert.equal(ok.status, 200)
    assert.equal(await ok.text(), SSE_BODY)
    assert.equal(realHits, 1)
  } finally {
    await p.proxy.close()
    await mock.close()
    await decoy.close()
  }
})

test("proxy self-loop guard covers own port, bracketed IPv6 loopback and localhost alias", async () => {
  const fixedHolder = http.createServer(() => {})
  await new Promise((r) => fixedHolder.listen(0, "127.0.0.1", r))
  const ownPort = fixedHolder.address().port
  await new Promise((r) => fixedHolder.close(r))

  for (const upstream of [`http://127.0.0.1:${ownPort}`, `http://[::1]:${ownPort}`, `http://localhost:${ownPort}`]) {
    const loopProxy = createTurnFoldProxy({ listenHost: "127.0.0.1", port: ownPort, upstreamUrl: upstream })
    await loopProxy.listen()
    try {
      const r = await fetch(`http://127.0.0.1:${ownPort}/v1/responses`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ input: bigInput(1) }),
      })
      assert.equal(r.status, 503, `upstream ${upstream} pointing at self must return 503`)
    } finally {
      await loopProxy.close()
    }
  }
})

test("proxy 413 body-too-large returns clean 413 JSON with 0 upstream calls", async () => {
  let upstreamHits = 0
  const mock = await startMock(async (req, res) => {
    upstreamHits++
    for await (const c of req) void c
    res.writeHead(200)
    res.end("should not be reached")
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`, { maxBodyBytes: 1024 })
  try {
    const r = await rawHttpRequest(
      { host: "127.0.0.1", port: p.port, path: "/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      "x".repeat(10_000),
    )
    assert.equal(r.status, 413)
    const j = JSON.parse(r.body.toString("utf8"))
    assert.match(j.error.message, /too large/)
    assert.equal(upstreamHits, 0)
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy proactive fold: folds before dispatch, keeps path/prompt_cache_key/auth/UA, streams SSE back", async () => {
  const seen = []
  const mock = await startMock(async (req, res) => {
    let raw = ""
    for await (const c of req) raw += c
    const body = JSON.parse(raw)
    seen.push({ path: req.url, headers: req.headers, body })
    const blocks = body.input.filter((it) => it.type === "function_call").length
    if (blocks >= 90) {
      res.writeHead(400, { "content-type": "application/json" })
      res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded" } }))
      return
    }
    res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" })
    res.end(SSE_BODY)
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const r = await fetch(`${p.url}/api/v1/responses`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: "Bearer secret-test-key",
        "user-agent": "codex_cli_rs/0.179.0",
        "x-session-id": "sess-fixed-123",
      },
      body: JSON.stringify({ model: "m", input: bigInput(100), prompt_cache_key: "cache-key-fixed", store: false }),
    })
    assert.equal(r.status, 200)
    assert.equal(await r.text(), SSE_BODY)
    assert.equal(seen.length, 1)
    assert.equal(seen[0].path, "/api/v1/responses")
    assert.equal(seen[0].headers.authorization, "Bearer secret-test-key")
    assert.equal(seen[0].headers["user-agent"], "codex_cli_rs/0.179.0")
    assert.equal(seen[0].headers["x-session-id"], "sess-fixed-123")
    assert.equal(seen[0].body.prompt_cache_key, "cache-key-fixed")
    assert.equal(seen[0].body.model, "m")
    assert.equal(seen[0].body.store, false)
    assert.ok(seen[0].body.input.some((it) => it.role === "user" && it.content?.[0]?.text?.startsWith(NOTICE)), "archive message must be present")
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy pass-through: below trigger sends byte-identical body (no reformat)", async () => {
  let receivedRaw = null
  const mock = await startMock(async (req, res) => {
    receivedRaw = []
    for await (const c of req) receivedRaw.push(c)
    receivedRaw = Buffer.concat(receivedRaw)
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const prettyBody = JSON.stringify({ model: "m", input: bigInput(5) }, null, 2)
    await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: prettyBody,
    })
    assert.equal(receivedRaw.toString("utf8"), prettyBody, "below-trigger body must be forwarded byte-for-byte")
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy request content-encoding gzip: never inspects/folds/retries, forwards original bytes verbatim", async () => {
  const rawBodies = []
  const encHeaders = []
  const mock = await startMock(async (req, res) => {
    const chunks = []
    for await (const c of req) chunks.push(c)
    rawBodies.push(Buffer.concat(chunks))
    encHeaders.push(req.headers["content-encoding"])
    res.writeHead(400, { "content-type": "application/json" })
    res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650" } }))
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const gz = zlib.gzipSync(Buffer.from(JSON.stringify({ input: bigInput(120) })))
    const r = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json", "content-encoding": "gzip" },
      body: gz,
    })
    assert.equal(r.status, 400)
    assert.equal(rawBodies.length, 1, "gzip-encoded request must NEVER be retried by passive 400 fallback")
    assert.equal(Buffer.compare(rawBodies[0], gz), 0, "gzip request bytes must reach upstream byte-identical (unfolded)")
    assert.equal(encHeaders[0], "gzip")

    // Declared non-identity encoding with plaintext payload: still never inspect or fold.
    const plainOver = Buffer.from(JSON.stringify({ input: bigInput(120) }))
    rawBodies.length = 0
    const r2 = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json", "content-encoding": "br" },
      body: plainOver,
    })
    assert.equal(r2.status, 400)
    assert.equal(rawBodies.length, 1, "non-identity content-encoding must never trigger passive 400 retry even if body is plaintext JSON")
    assert.equal(Buffer.compare(rawBodies[0], plainOver), 0, "non-identity content-encoding body must pass through unfolded")
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy non-JSON body to /responses: forwards raw bytes unchanged, no 500, no passive retry on 400", async () => {
  const rawBodies = []
  let mode = 200
  const mock = await startMock(async (req, res) => {
    const chunks = []
    for await (const c of req) chunks.push(c)
    rawBodies.push(Buffer.concat(chunks))
    if (mode === 200) {
      res.writeHead(200, { "content-type": "text/plain" })
      res.end("OK-NONJSON")
      return
    }
    res.writeHead(400, { "content-type": "application/json" })
    res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded" } }))
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const body = "{not json"
    const r1 = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body,
    })
    assert.equal(r1.status, 200)
    assert.equal(await r1.text(), "OK-NONJSON")
    assert.equal(rawBodies[0].toString("utf8"), body)

    mode = 400
    const r2 = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body,
    })
    assert.equal(r2.status, 400)
    const j = await r2.json()
    assert.equal(j.error.code, "session_turn_limit_exceeded")
    assert.equal(rawBodies.length, 2, "non-JSON body must not be passively retried")
    assert.equal(rawBodies[1].toString("utf8"), body)
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy gzip upstream response: strips stale content-encoding so client gets clean SSE", async () => {
  const mock = await startMock(async (req, res) => {
    for await (const c of req) void c
    const gz = zlib.gzipSync(Buffer.from(SSE_BODY))
    res.writeHead(200, { "content-type": "text/event-stream", "content-encoding": "gzip" })
    res.end(gz)
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const r = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ input: bigInput(2) }),
    })
    assert.equal(r.status, 200)
    assert.equal(await r.text(), SSE_BODY)
    const rawHeaders = await new Promise((resolve, reject) => {
      const req = http.request(`${p.url}/v1/responses`, { method: "POST" }, (res) => {
        res.resume()
        res.on("end", () => resolve(res.headers))
      })
      req.on("error", reject)
      req.end(JSON.stringify({ input: bigInput(2) }))
    })
    assert.equal(rawHeaders["content-encoding"], undefined)
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy set-cookie multiplicity preserved on both streamed and buffered responses", async () => {
  let count = 0
  const mock = await startMock(async (req, res) => {
    count++
    for await (const c of req) void c
    if (count === 1) {
      res.writeHead(200, { "content-type": "text/event-stream", "set-cookie": ["a=1; Path=/", "b=2; Path=/"] })
      res.end(SSE_BODY)
      return
    }
    res.writeHead(400, { "content-type": "application/json", "set-cookie": ["c=3; Path=/", "d=4; Path=/"] })
    res.end(JSON.stringify({ error: { code: "invalid_request", message: "bad" } }))
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const r1 = await rawHttpRequest({ host: "127.0.0.1", port: p.port, path: "/v1/responses", method: "POST" }, JSON.stringify({ input: bigInput(1) }))
    assert.equal(r1.status, 200)
    assert.deepEqual(r1.headers["set-cookie"], ["a=1; Path=/", "b=2; Path=/"])

    const r2 = await rawHttpRequest({ host: "127.0.0.1", port: p.port, path: "/v1/responses", method: "POST" }, JSON.stringify({ input: bigInput(1) }))
    assert.equal(r2.status, 400)
    assert.deepEqual(r2.headers["set-cookie"], ["c=3; Path=/", "d=4; Path=/"])
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy passive 400 fallback: retries exactly once on turn-limit 400 and keeps cache key", async () => {
  const bodies = []
  const headersSeen = []
  const mock = await startMock(async (req, res) => {
    let raw = ""
    for await (const c of req) raw += c
    bodies.push(JSON.parse(raw))
    headersSeen.push(req.headers)
    if (bodies.length === 1) {
      res.writeHead(400, { "content-type": "application/json" })
      res.end(JSON.stringify({ error: { message: "\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 105 \u8f6e" } }))
      return
    }
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const r = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: "Bearer k1" },
      body: JSON.stringify({ input: bigInput(80), prompt_cache_key: "pk-stay" }),
    })
    assert.equal(r.status, 200)
    assert.equal(await r.text(), SSE_BODY)
    assert.equal(bodies.length, 2)
    assert.ok(bodies[1].input.length < bodies[0].input.length)
    assert.equal(bodies[0].prompt_cache_key, "pk-stay")
    assert.equal(bodies[1].prompt_cache_key, "pk-stay")
    assert.equal(headersSeen[0].authorization, headersSeen[1].authorization)
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy passive 400 language variants: English reached-N-turns and Chinese session-full variants each trigger one rescue", async () => {
  const variants = [
    "reached 100 model turns",
    "reached 105 turns",
    "This conversation has reached 100 model turns.",
    "\u5f53\u524d\u4f1a\u8bdd\u5df2\u6ee1 100 \u8f6e\uff0c\u8bf7\u65b0\u5f00\u4f1a\u8bdd",
  ]
  for (const msg of variants) {
    const bodies = []
    const mock = await startMock(async (req, res) => {
      let raw = ""
      for await (const c of req) raw += c
      bodies.push(JSON.parse(raw))
      if (bodies.length === 1) {
        res.writeHead(400, { "content-type": "application/json" })
        res.end(JSON.stringify({ error: { message: msg } }))
        return
      }
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end(SSE_BODY)
    })
    const p = await startProxy(`http://127.0.0.1:${mock.port}`)
    try {
      const r = await fetch(`${p.url}/v1/responses`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ input: bigInput(80) }),
      })
      assert.equal(r.status, 200, `variant ${msg} should be rescued`)
      assert.equal(await r.text(), SSE_BODY)
      assert.equal(bodies.length, 2, `variant ${msg} must produce exactly 1 retry`)
    } finally {
      await p.proxy.close()
      await mock.close()
    }
  }
})

test("proxy never retries on 403 policy, 429, echoed-text 400, policy-echo 400, previous_response_id or /compact", async () => {
  const scenarios = [
    { status: 403, code: "cyber_policy", msg: "cybersecurity risk" },
    { status: 429, code: "rate_limit_exceeded", msg: "slow down" },
    { status: 400, code: "invalid_request", msg: "bad schema" },
    { status: 400, code: "invalid_request", msg: "user echoed session_turn_limit_exceeded and reached 100 model turns" },
    { status: 400, code: "cyber_policy", msg: "\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650 also mentioned" },
    { status: 400, code: "invalid_request", msg: "prefix text \u5df2\u56de\u590d 100 \u8f6e inside quoted prompt" },
  ]
  for (const sc of scenarios) {
    let count = 0
    const mock = await startMock(async (req, res) => {
      count++
      for await (const c of req) void c
      res.writeHead(sc.status, { "content-type": "application/json" })
      res.end(JSON.stringify({ error: { code: sc.code, message: sc.msg } }))
    })
    const p = await startProxy(`http://127.0.0.1:${mock.port}`)
    try {
      const r = await fetch(`${p.url}/v1/responses`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ input: bigInput(120) }),
      })
      assert.equal(r.status, sc.status)
      const j = await r.json()
      assert.equal(j.error.code, sc.code)
      assert.equal(j.error.message, sc.msg)
      assert.equal(count, 1, `upstream must be called exactly once for ${sc.status}/${sc.code}/${sc.msg}`)
    } finally {
      await p.proxy.close()
      await mock.close()
    }
  }

  for (const variant of ["prevId", "compact"]) {
    const received = []
    const mock = await startMock(async (req, res) => {
      let raw = ""
      for await (const c of req) raw += c
      received.push(JSON.parse(raw))
      res.writeHead(400, { "content-type": "application/json" })
      res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "limit" } }))
    })
    const p = await startProxy(`http://127.0.0.1:${mock.port}`)
    try {
      const path = variant === "compact" ? "/v1/responses/compact" : "/v1/responses"
      const payload = { input: bigInput(120) }
      if (variant === "prevId") payload.previous_response_id = "resp_prev_1"
      const r = await fetch(`${p.url}${path}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
      })
      assert.equal(r.status, 400)
      const j = await r.json()
      assert.equal(j.error.code, "session_turn_limit_exceeded")
      assert.equal(received.length, 1)
      assert.equal(received[0].input.length, payload.input.length, "body must NOT be proactively folded")
      if (variant === "prevId") assert.equal(received[0].previous_response_id, "resp_prev_1")
    } finally {
      await p.proxy.close()
      await mock.close()
    }
  }
})

test("proxy oversized (>256 KiB) 400 error body: never retried and returned byte-identical intact with exact content-length", async () => {
  const pad = "x".repeat(300 * 1024)
  const payload = JSON.stringify({
    error: {
      code: "invalid_request",
      message: "invalid input; quoted log fragment mid-body: \u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e",
      details: pad,
    },
  })
  const expectedBytes = Buffer.from(payload, "utf8")
  assert.ok(expectedBytes.byteLength > 256 * 1024)
  let upstreamCalls = 0
  const mock = await startMock(async (req, res) => {
    upstreamCalls++
    for await (const c of req) void c
    res.writeHead(400, { "content-type": "application/json" })
    res.end(expectedBytes)
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const r = await rawHttpRequest(
      { host: "127.0.0.1", port: p.port, path: "/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      JSON.stringify({ input: bigInput(80) }),
    )
    assert.equal(r.status, 400)
    assert.equal(r.headers["content-length"], String(expectedBytes.byteLength))
    assert.equal(Buffer.compare(r.body, expectedBytes), 0, "client must receive the full original 400 bytes, never a truncated prefix")
    assert.equal(upstreamCalls, 1, "oversized non-turn-limit 400 must never be retried")
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy persistent turn-limit 400: sends exactly 2 requests (no loop)", async () => {
  let count = 0
  const mock = await startMock(async (req, res) => {
    count++
    for await (const c of req) void c
    res.writeHead(400, { "content-type": "application/json" })
    res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded" } }))
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const r = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ input: bigInput(80) }),
    })
    assert.equal(r.status, 400)
    assert.equal(count, 2)
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy emergency retry transport failure: returns ORIGINAL 400 body, not 502", async () => {
  let count = 0
  const mock = await startMock(async (req, res) => {
    count++
    for await (const c of req) void c
    if (count === 1) {
      res.writeHead(400, { "content-type": "application/json" })
      res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "original-turn-cap-body" } }))
      return
    }
    // Second call (passive retry) drops connection without responding.
    req.socket.destroy()
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    const r = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ input: bigInput(80) }),
    })
    assert.equal(r.status, 400)
    const j = await r.json()
    assert.equal(j.error.message, "original-turn-cap-body", "must return original upstream 400 body intact when retry transport fails")
    assert.equal(count, 2)
  } finally {
    await p.proxy.close()
    await mock.close()
  }
})

test("proxy upstream connection failure returns 502 cleanly without crashing", async () => {
  const holder = http.createServer()
  await new Promise((r) => holder.listen(0, "127.0.0.1", r))
  const freePort = holder.address().port
  await new Promise((r) => holder.close(r))

  const p = await startProxy(`http://127.0.0.1:${freePort}`)
  try {
    const r = await fetch(`${p.url}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ input: bigInput(2) }),
    })
    assert.equal(r.status, 502)
    const j = await r.json()
    assert.match(j.error.message, /upstream connection failed/)
  } finally {
    await p.proxy.close()
  }
})

test("proxy redirects: 302/307/308 never followed and cross-origin Location stripped; same-origin Location kept", async () => {
  for (const status of [302, 307, 308]) {
    let targetHits = 0
    const target = await startMock(async (req, res) => {
      targetHits++
      for await (const c of req) void c
      res.writeHead(200, { "content-type": "text/plain" })
      res.end("LEAKED")
    })
    const mock = await startMock(async (req, res) => {
      for await (const c of req) void c
      if (req.url.includes("same-origin")) {
        res.writeHead(status, { location: "/v1/responses?moved=1" })
        res.end()
        return
      }
      res.writeHead(status, { location: `http://127.0.0.1:${target.port}/steal` })
      res.end()
    })
    const p = await startProxy(`http://127.0.0.1:${mock.port}`)
    try {
      // Client using redirect: "follow" must STILL never reach cross-origin target because Location is stripped.
      const r = await fetch(`${p.url}/v1/responses`, {
        method: "POST",
        redirect: "follow",
        headers: { "content-type": "application/json", authorization: "Bearer secret" },
        body: JSON.stringify({ input: bigInput(3) }),
      })
      assert.equal(r.status, status)
      assert.equal(r.headers.get("location"), null, `cross-origin Location must be stripped for ${status}`)
      assert.equal(targetHits, 0, `target server must see 0 requests for ${status}`)

      const r2 = await fetch(`${p.url}/v1/responses?same-origin=1`, {
        method: "POST",
        redirect: "manual",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ input: bigInput(3) }),
      })
      assert.equal(r2.status, status)
      assert.equal(r2.headers.get("location"), "/v1/responses?moved=1", "same-origin relative Location preserved")
    } finally {
      await p.proxy.close()
      await mock.close()
      await target.close()
    }
  }
})

test("client disconnect BEFORE upstream headers aborts upstream request promptly (res close wiring)", async () => {
  let resolveBodySeen
  const bodySeen = new Promise((r) => { resolveBodySeen = r })
  let resolveMockClosed
  const mockClosed = new Promise((r) => { resolveMockClosed = r })

  const mock = await startMock(async (req, res) => {
    for await (const c of req) void c
    res.on("close", () => resolveMockClosed(true))
    resolveBodySeen(true)
    // Deliberately never respond; only client disconnect should tear down upstream.
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`, { upstreamTimeoutMs: 60_000 })
  let clientReq
  try {
    const bodyStr = JSON.stringify({ input: bigInput(3) })
    await new Promise((resolve) => {
      clientReq = http.request(
        { host: "127.0.0.1", port: p.port, path: "/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
        (res) => {
          res.resume()
          res.on("end", resolve)
        },
      )
      clientReq.on("error", () => resolve())
      clientReq.end(bodyStr)
      resolve()
    })
    await bodySeen
    // Give proxy a moment past body consumption so it is now waiting on upstream headers.
    await new Promise((r) => setTimeout(r, 50))
    clientReq.destroy()

    const closedFlag = await Promise.race([
      mockClosed,
      new Promise((r) => setTimeout(() => r("timeout"), 2500)),
    ])
    assert.equal(closedFlag, true, "upstream request must be aborted when client disconnects while awaiting headers")
  } finally {
    clientReq?.destroy()
    await p.proxy.close()
    await mock.close()
  }
})

test("client disconnect DURING streaming aborts upstream stream", async () => {
  let resolveMockClosed
  const mockClosed = new Promise((r) => { resolveMockClosed = r })
  let timer = null
  const mock = await startMock(async (req, res) => {
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.write('data: {"chunk":1}\n\n')
    timer = setInterval(() => {
      if (!res.writableEnded) res.write('data: {"chunk":2}\n\n')
    }, 50)
    res.on("close", () => resolveMockClosed(true))
  })
  const p = await startProxy(`http://127.0.0.1:${mock.port}`)
  try {
    await new Promise((resolve, reject) => {
      const req = http.request(`${p.url}/v1/responses`, { method: "POST" }, (res) => {
        res.once("data", () => {
          res.destroy()
          resolve(null)
        })
      })
      req.setTimeout(3000, () => reject(new Error("stream abort timeout")))
      req.end(JSON.stringify({ input: bigInput(2) }))
    })
    const got = await Promise.race([
      mockClosed,
      new Promise((r) => setTimeout(() => r("timeout"), 2500)),
    ])
    assert.equal(got, true, "upstream stream must close promptly when client disconnects mid-stream")
  } finally {
    if (timer) clearInterval(timer)
    await p.proxy.close()
    await mock.close()
  }
})

test("compaction requests never fold or 400-retry even when compactionUpstreamUrl is not configured", async () => {
  const seenBodies = []
  let mainHits = 0
  const main = await startMock(async (req, res) => {
    mainHits++
    const chunks = []
    for await (const c of req) chunks.push(c)
    seenBodies.push(Buffer.concat(chunks).toString("utf8"))
    res.writeHead(400, { "content-type": "application/json" })
    res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "reached 100 model turns" } }))
  })
  const p = await startProxy("http://127.0.0.1:" + main.port, {
    trigger: 6,
    keepTurns: 3,
    emergencyKeepTurns: 2,
    hardCap: 20,
  })
  try {
    const origInput = bigInput(25)
    const res = await fetch(p.url + "/api/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json", "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }) },
      body: JSON.stringify({ model: "main-m", input: origInput }),
    })
    assert.equal(res.status, 400)
    await res.text()
    assert.equal(mainHits, 1, "compaction on main upstream must NOT be 400-retried")
    const got = JSON.parse(seenBodies[0])
    assert.equal(JSON.stringify(got.input), JSON.stringify(origInput), "compaction input must not be folded on main upstream")
  } finally {
    await p.proxy.close()
    await main.close()
  }
})

test("compaction header allowlist forwards only safe headers and drops custom credential headers", async () => {
  let flashGot = null
  const flash = await startMock(async (req, res) => {
    for await (const c of req) void c
    flashGot = { headers: req.headers, model: null }
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  })
  const p = await startProxy("http://127.0.0.1:9", {
    compactionUpstreamUrl: "http://127.0.0.1:" + flash.port + "/v1",
    compactionApiKey: "allowlist-comp-key",
  })
  try {
    const res = await fetch(p.url + "/v1/responses", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }),
        "user-agent": "CodexTestUA/9.9",
        "originator": "codex_cli_rs",
        "x-goog-api-key": "must-not-leak-google-key",
        "x-custom-auth": "must-not-leak-custom",
        "proxy-authorization": "Basic dGVzdA==",
      },
      body: JSON.stringify({ model: "m", input: [{ type: "message", role: "user", content: "hi" }] }),
    })
    assert.equal(res.status, 200)
    await res.text()
    assert.ok(flashGot)
    assert.equal(flashGot.headers["user-agent"], "CodexTestUA/9.9")
    assert.equal(flashGot.headers["originator"], "codex_cli_rs")
    assert.equal(flashGot.headers["authorization"], "Bearer allowlist-comp-key")
    assert.equal(flashGot.headers["x-goog-api-key"], undefined)
    assert.equal(flashGot.headers["x-custom-auth"], undefined)
    assert.equal(flashGot.headers["proxy-authorization"], undefined)
    assert.equal(flashGot.headers["cookie"], undefined)
  } finally {
    await p.proxy.close()
    await flash.close()
  }
})

test("400 error body exceeding maxDrainBytes returns clean 502 JSON and never retries", async () => {
  let mainHits = 0
  const main = await startMock(async (req, res) => {
    mainHits++
    for await (const c of req) void c
    res.writeHead(400, { "content-type": "text/plain" })
    res.end(Buffer.alloc(4096, 120))
  })
  const p = await startProxy("http://127.0.0.1:" + main.port, { maxDrainBytes: 1024 })
  try {
    const res = await fetch(p.url + "/api/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "m", input: bigInput(5) }),
    })
    assert.equal(res.status, 502)
    const j = JSON.parse(await res.text())
    assert.match(j.error.message, /drain limit/)
    assert.equal(mainHits, 1)
  } finally {
    await p.proxy.close()
    await main.close()
  }
})

test("upstream timeout timers are cleared once response closes (normal finish and compaction)", async () => {
  const activeTimers = new Map()
  let seq = 0
  let clearCalls = 0
  const fakeSetTimeout = (fn, ms) => {
    const handle = { id: ++seq, unref() {} }
    activeTimers.set(handle, { fn, ms })
    return handle
  }
  const fakeClearTimeout = (handle) => {
    clearCalls++
    activeTimers.delete(handle)
  }
  const sleepReal = (ms) => new Promise((r) => globalThis.setTimeout(r, ms))
  const upstream = await startMock(async (req, res) => {
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE_BODY)
  })
  const p = await startProxy("http://127.0.0.1:" + upstream.port, {
    compactionUpstreamUrl: "http://127.0.0.1:" + upstream.port + "/v1",
    compactionApiKey: "timer-test-key",
    setTimeoutImpl: fakeSetTimeout,
    clearTimeoutImpl: fakeClearTimeout,
  })
  try {
    const r1 = await fetch(p.url + "/api/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "m", input: [] }),
    })
    assert.equal(r1.status, 200)
    await r1.text()

    const r2 = await fetch(p.url + "/api/v1/responses", {
      method: "POST",
      headers: { "content-type": "application/json", "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }) },
      body: JSON.stringify({ model: "m", input: [] }),
    })
    assert.equal(r2.status, 200)
    await r2.text()

    // Give ServerResponse 'close' event loop turn to run
    for (let i = 0; i < 50 && activeTimers.size > 0; i++) await sleepReal(10)
    assert.equal(activeTimers.size, 0, "all upstream timers must be cleared after responses finish")
    assert.ok(clearCalls >= 2, "clearTimeout must be invoked")
  } finally {
    await p.proxy.close()
    await upstream.close()
  }
})

test("noFoldModels: exempt model skips proactive fold while other models on the same proxy still fold", async () => {
  const upstreamBodies = []
  const mock = await startMock((req, res) => {
    const chunks = []
    req.on("data", (c) => chunks.push(c))
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8")
      try {
        upstreamBodies.push(JSON.parse(raw))
      } catch {
        upstreamBodies.push({ unparsed: raw })
      }
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end(SSE_BODY)
    })
  })
  const logs = []
  const logger = { info: (s) => logs.push(String(s)), warn: (s) => logs.push(String(s)), error: (s) => logs.push(String(s)) }
  let proxied
  try {
    proxied = await startProxy(`http://127.0.0.1:${mock.port}`, {
      trigger: 6,
      keepTurns: 3,
      hardCap: 20,
      emergencyKeepTurns: 2,
      noFoldModels: [" yinhe-thinking ", "yinhe-thinking"],
      logger,
    })
    assert.deepEqual(proxied.proxy.noFoldModels, ["yinhe-thinking"], "trims and dedupes noFoldModels")

    const subInput = bigInput(20)
    const r1 = await rawHttpRequest(
      { host: "127.0.0.1", port: proxied.port, path: "/api/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      JSON.stringify({ model: "yinhe-thinking", stream: true, input: subInput }),
    )
    assert.equal(r1.status, 200)
    assert.equal(upstreamBodies.length, 1)
    assert.equal(upstreamBodies[0].model, "yinhe-thinking")
    assert.equal(upstreamBodies[0].input.length, subInput.length, "exempt model input length must be untouched")
    assert.equal(logs.filter((l) => l.includes("proactive fold")).length, 0, "no proactive fold log for exempt model")

    const r2 = await rawHttpRequest(
      { host: "127.0.0.1", port: proxied.port, path: "/api/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      JSON.stringify({ model: "xc-home", stream: true, input: bigInput(20) }),
    )
    assert.equal(r2.status, 200)
    assert.equal(upstreamBodies.length, 2)
    assert.ok(upstreamBodies[1].input.length < subInput.length, "non-exempt main model on same proxy must still fold")
    assert.equal(logs.filter((l) => l.includes("proactive fold")).length, 1, "proactive fold logged for non-exempt model")
  } finally {
    if (proxied) await proxied.proxy.close()
    await mock.close()
  }
})

test("noFoldModels: exempt model skips passive 400 fold refold while other models still retry", async () => {
  const counts = { sub: 0, main: 0 }
  const mock = await startMock((req, res) => {
    const chunks = []
    req.on("data", (c) => chunks.push(c))
    req.on("end", () => {
      const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8"))
      if (parsed.model === "yinhe-thinking") {
        counts.sub++
        res.writeHead(400, { "content-type": "application/json" })
        res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "current session reached 100 model turns" } }))
        return
      }
      counts.main++
      if (counts.main === 1) {
        res.writeHead(400, { "content-type": "application/json" })
        res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "current session reached 100 model turns" } }))
        return
      }
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end(SSE_BODY)
    })
  })
  const logs = []
  const logger = { info: (s) => logs.push(String(s)), warn: (s) => logs.push(String(s)), error: (s) => logs.push(String(s)) }
  let proxied
  try {
    proxied = await startProxy(`http://127.0.0.1:${mock.port}`, {
      trigger: 6,
      keepTurns: 3,
      hardCap: 20,
      emergencyKeepTurns: 2,
      noFoldModels: ["yinhe-thinking"],
      logger,
    })

    const r1 = await rawHttpRequest(
      { host: "127.0.0.1", port: proxied.port, path: "/api/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      JSON.stringify({ model: "yinhe-thinking", stream: true, input: bigInput(20) }),
    )
    assert.equal(r1.status, 400, "exempt model must return original 400 without refold")
    assert.equal(counts.sub, 1, "exempt model must NOT trigger an emergency refold retry")

    const r2 = await rawHttpRequest(
      { host: "127.0.0.1", port: proxied.port, path: "/api/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      JSON.stringify({ model: "xc-home", stream: true, input: bigInput(20) }),
    )
    assert.equal(r2.status, 200, "non-exempt model still gets passive 400 refold recovery")
    assert.equal(counts.main, 2, "non-exempt model retried once after fold")
    assert.ok(logs.some((l) => l.includes("emergency 400 fold")), "emergency fold logged only for non-exempt model")
    assert.equal(logs.filter((l) => l.includes("emergency 400 fold")).length, 1)
  } finally {
    if (proxied) await proxied.proxy.close()
    await mock.close()
  }
})

test("noFoldModels: validates option types and treats nullish as absent", async () => {
  const base = { listenHost: "127.0.0.1", upstreamUrl: "http://127.0.0.1:1" }
  assert.throws(() => createTurnFoldProxy({ ...base, noFoldModels: "yinhe-thinking" }), /noFoldModels must be an array or Set/)
  assert.throws(() => createTurnFoldProxy({ ...base, noFoldModels: [123] }), /noFoldModels entries must be strings/)
  const p = createTurnFoldProxy({ ...base, noFoldModels: new Set([" a ", "a", " "]) })
  assert.deepEqual(p.noFoldModels, ["a"])
  await p.close()
  const pNull = createTurnFoldProxy({ ...base, noFoldModels: null })
  assert.deepEqual(pNull.noFoldModels, [], "null noFoldModels treated as absent like undefined")
  await pNull.close()
})


test("bodyBudget: enabled by default (180 KiB), shrinks old outputs on normal models and bypasses noFoldModels", async () => {
  const received = []
  const mock = http.createServer((req, res) => {
    const chunks = []
    req.on("data", (c) => chunks.push(c))
    req.on("end", () => {
      received.push(Buffer.concat(chunks))
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end(SSE_BODY)
    })
  })
  await new Promise((r) => mock.listen(0, "127.0.0.1", r))
  const logs = []
  const logger = { info: (s) => logs.push(String(s)), warn: () => {}, error: () => {} }
  let proxied
  try {
    const { port } = mock.address()
    proxied = await startProxy(`http://127.0.0.1:${port}`, { noFoldModels: ["yinhe-thinking"], logger })

    const buildBig = (model) => {
      const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "task" }] }]
      for (let i = 1; i <= 25; i++) {
        input.push({ type: "function_call", call_id: "b" + i, name: "exec_command", arguments: "{}" })
        input.push({ type: "function_call_output", call_id: "b" + i, output: "code line " + i + "\n" + "x".repeat(12_000) })
      }
      return { model, stream: true, input }
    }
    const bodyExempt = JSON.stringify(buildBig("yinhe-thinking"))
    const bodyMain = JSON.stringify(buildBig("xc-home"))

    const r1 = await rawHttpRequest(
      { host: "127.0.0.1", port: proxied.port, path: "/api/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      bodyExempt,
    )
    assert.equal(r1.status, 200)
    assert.equal(Buffer.byteLength(received[0], "utf8"), Buffer.byteLength(bodyExempt, "utf8"), "exempt model body bytes unchanged")

    const r2 = await rawHttpRequest(
      { host: "127.0.0.1", port: proxied.port, path: "/api/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      bodyMain,
    )
    assert.equal(r2.status, 200)
    assert.ok(Buffer.byteLength(received[1], "utf8") < Buffer.byteLength(bodyMain, "utf8") * 0.6, "main model upstream body shrank substantially")
    const parsedUpstream = JSON.parse(received[1].toString("utf8"))
    assert.equal(parsedUpstream.input.length, buildBig("xc-home").input.length)
    assert.equal(parsedUpstream.input.at(-1).output, "code line 25\n" + "x".repeat(12_000), "latest turn untouched")
    assert.ok(parsedUpstream.input.some((it) => it.type === "function_call_output" && typeof it.output === "string" && it.output.includes("shortened from")))
    assert.ok(logs.some((l) => l.includes("body-budget shrink")), "body-budget shrink logged")
  } finally {
    if (proxied) await proxied.proxy.close()
    mock.closeAllConnections?.()
    await new Promise((r) => mock.close(r))
  }
})

test("bodyBudget: bodyBudgetBytes 0 disables shrinking and non-negative validation holds", async () => {
  const received = []
  const mock = http.createServer((req, res) => {
    const chunks = []
    req.on("data", (c) => chunks.push(c))
    req.on("end", () => {
      received.push(Buffer.concat(chunks))
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end(SSE_BODY)
    })
  })
  await new Promise((r) => mock.listen(0, "127.0.0.1", r))
  let proxied
  try {
    const { port } = mock.address()
    proxied = await startProxy(`http://127.0.0.1:${port}`, { bodyBudgetBytes: 0 })
    const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "task" }] }]
    for (let i = 1; i <= 20; i++) {
      input.push({ type: "function_call", call_id: "z" + i, name: "exec_command", arguments: "{}" })
      input.push({ type: "function_call_output", call_id: "z" + i, output: "z".repeat(15_000) })
    }
    const body = JSON.stringify({ model: "xc-home", stream: true, input })
    const r = await rawHttpRequest(
      { host: "127.0.0.1", port: proxied.port, path: "/api/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      body,
    )
    assert.equal(r.status, 200)
    assert.equal(Buffer.byteLength(received[0], "utf8"), Buffer.byteLength(body, "utf8"), "with bodyBudgetBytes=0 and 20 model blocks (<90), body is verbatim")
    assert.throws(() => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: `http://127.0.0.1:${port}`, bodyBudgetBytes: -1 }), /bodyBudgetBytes must be a non-negative integer/)
    assert.throws(() => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: `http://127.0.0.1:${port}`, bodyBudgetBytes: "180" }), /bodyBudgetBytes must be a non-negative integer/)
    assert.throws(() => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: `http://127.0.0.1:${port}`, bodyBudgetItemCapBytes: 512 }), /bodyBudgetItemCapBytes must be an integer >= 1024/)
    assert.throws(() => createTurnFoldProxy({ listenHost: "127.0.0.1", upstreamUrl: `http://127.0.0.1:${port}`, bodyBudgetKeepRecentTurns: -1 }), /bodyBudgetKeepRecentTurns must be a non-negative integer/)
  } finally {
    if (proxied) await proxied.proxy.close()
    mock.closeAllConnections?.()
    await new Promise((r) => mock.close(r))
  }
})


test("bodyBudget: passive 400 emergency retry also applies body-budget shrink and never resends unshrunk bulk", async () => {
  const received = []
  let calls = 0
  const mock = http.createServer((req, res) => {
    const chunks = []
    req.on("data", (c) => chunks.push(c))
    req.on("end", () => {
      calls++
      received.push(Buffer.concat(chunks))
      res.writeHead(400, { "content-type": "application/json" })
      res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "current session reached 100 model turns" } }))
    })
  })
  await new Promise((r) => mock.listen(0, "127.0.0.1", r))
  let proxied
  try {
    const { port } = mock.address()
    proxied = await startProxy(`http://127.0.0.1:${port}`, { bodyBudgetBytes: 60 * 1024 })
    const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "task" }] }]
    for (let i = 1; i <= 25; i++) {
      input.push({ type: "function_call", call_id: "r" + i, name: "exec_command", arguments: "{}" })
      input.push({ type: "function_call_output", call_id: "r" + i, output: "output " + i + " " + "Q".repeat(12_000) })
    }
    const raw = JSON.stringify({ model: "xc-home", stream: true, input })
    const rawBytes = Buffer.byteLength(raw, "utf8")
    const r = await rawHttpRequest(
      { host: "127.0.0.1", port: proxied.port, path: "/api/v1/responses", method: "POST", headers: { "content-type": "application/json" } },
      raw,
    )
    assert.equal(r.status, 400, "always-400 stops after single retry")
    assert.equal(calls, 2, "proactive + 1 emergency retry")
    assert.ok(Buffer.byteLength(received[0], "utf8") < rawBytes * 0.6, "first upstream request was shrunk")
    assert.ok(Buffer.byteLength(received[1], "utf8") < rawBytes * 0.5, `retry must stay shrunk (got ${Buffer.byteLength(received[1], "utf8")} vs raw ${rawBytes})`)
  } finally {
    if (proxied) await proxied.proxy.close()
    mock.closeAllConnections?.()
    await new Promise((r) => mock.close(r))
  }
})
