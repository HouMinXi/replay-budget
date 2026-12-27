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
