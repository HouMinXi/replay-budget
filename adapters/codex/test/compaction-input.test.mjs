import assert from "node:assert/strict"
import http from "node:http"
import test from "node:test"
import { createTurnFoldProxy, sanitizeCompactionInput } from "../src/server.mjs"

async function startMockUpstream(handler) {
  const received = []
  const server = http.createServer(async (req, res) => {
    const chunks = []
    for await (const chunk of req) chunks.push(chunk)
    const bodyText = Buffer.concat(chunks).toString("utf8")
    let body = null
    try {
      body = JSON.parse(bodyText)
    } catch {}
    received.push({ path: req.url, headers: req.headers, body, raw: bodyText })
    handler(req, res, body, received.length)
  })
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve))
  const port = server.address().port
  return {
    url: `http://127.0.0.1:${port}`,
    received,
    async close() {
      server.closeAllConnections?.()
      await new Promise((resolve) => server.close(resolve))
    },
  }
}

function postJson(url, body, extraHeaders = {}) {
  return fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json", ...extraHeaders },
    body: JSON.stringify(body),
  })
}

test("compaction forwarding strips additional_tools and reasoning while preserving tool history verbatim", async () => {
  let sentToCompUpstream = null
  let compPath = null
  const compUp = await startMockUpstream((req, res, body) => {
    sentToCompUpstream = body
    compPath = req.url
    // Mimic strict upstream rejecting Codex-specific item types
    if (Array.isArray(body.input)) {
      for (const [i, it] of body.input.entries()) {
        if (it && (it.type === "additional_tools" || it.type === "reasoning")) {
          res.writeHead(400, { "content-type": "application/json" })
          res.end(JSON.stringify({ error: { message: `unsupported input[${i}] item type '${it.type}'` } }))
          return
        }
      }
    }
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end('event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed"}}\n\n')
  })

  const proxy = createTurnFoldProxy({
    upstreamUrl: "http://127.0.0.1:1",
    upstreamTimeoutMs: 10_000,
    port: 0,
    compactionUpstreamUrl: compUp.url + "/v1",
    compactionModel: "yinhe-flash",
    compactionApiKey: "test-flash-key",
  })
  await proxy.listen()
  const port = proxy.server.address().port

  try {
    const messageUser = { type: "message", role: "user", content: [{ type: "input_text", text: "Please implement quota() in scheduler.py" }] }
    const fnCall = { type: "function_call", name: "exec_command", arguments: '{"cmd":"cat scheduler.py"}', call_id: "call_123" }
    const fnOut = { type: "function_call_output", call_id: "call_123", output: "def quota(x):\n    return x" }
    const devMsg = { type: "message", role: "developer", content: [{ type: "input_text", text: "Developer note" }] }
    const asstMsg = { type: "message", role: "assistant", content: [{ type: "output_text", text: "I will check the file." }] }
    const finalUser = { type: "message", role: "user", content: [{ type: "input_text", text: "Summarize the conversation above." }] }

    const codexInput = [
      { type: "additional_tools", role: "developer", tools: [{ type: "function", name: "exec_command" }] },
      messageUser,
      { type: "reasoning", summary: [], encrypted_content: "enc-blob" },
      fnCall,
      fnOut,
      devMsg,
      asstMsg,
      { type: "additional_tools", role: "developer", tools: [] },
      finalUser,
    ]
    const res = await postJson(
      `http://127.0.0.1:${port}/api/v1/responses`,
      {
        model: "xc-home",
        input: codexInput,
        store: true,
        tools: [{ type: "function", name: "exec_command" }],
        tool_choice: "auto",
        parallel_tool_calls: true,
        reasoning: { effort: "high" },
        text: { verbosity: "low" },
        include: ["reasoning.encrypted_content"],
      },
      {
        "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }),
        "x-api-key": "should-not-leak",
        cookie: "session=secret",
        authorization: "Bearer gateway-token-not-for-comp-upstream",
      },
    )
    const bodyText = await res.text()
    assert.equal(res.status, 200, `compaction should succeed, got ${res.status}: ${bodyText}`)

    assert.ok(sentToCompUpstream)
    assert.equal(compPath, "/v1/responses")
    assert.equal(sentToCompUpstream.model, "yinhe-flash")
    assert.equal(sentToCompUpstream.store, false)
    for (const k of ["tools", "tool_choice", "parallel_tool_calls", "reasoning", "text", "include"]) {
      assert.equal(sentToCompUpstream[k], undefined, `top-level ${k} must be removed`)
    }
    assert.deepEqual(sentToCompUpstream.input, [messageUser, fnCall, fnOut, devMsg, asstMsg, finalUser])
  } finally {
    proxy.server.closeAllConnections?.()
    await new Promise((resolve) => proxy.server.close(resolve))
    await compUp.close()
  }
})

test("sanitizeCompactionInput filters reasoning and additional_tools only and leaves non-array input unchanged", () => {
  assert.equal(sanitizeCompactionInput("plain string input"), "plain string input")
  assert.deepEqual(sanitizeCompactionInput(undefined), undefined)
  assert.deepEqual(
    sanitizeCompactionInput([null, 0, "s", { type: "additional_tools" }, { type: "message", role: "user", content: [] }, { type: "reasoning" }]),
    [null, 0, "s", { type: "message", role: "user", content: [] }],
  )
})

test("compaction request passes through to main upstream unchanged when compactionUpstreamUrl is not configured", async () => {
  const mainUp = await startMockUpstream((req, res) => {
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end('data: {"type":"response.completed"}\n\n')
  })
  const proxy = createTurnFoldProxy({
    upstreamUrl: mainUp.url,
    port: 0,
    compactionApiKey: "k",
  })
  await proxy.listen()
  const port = proxy.server.address().port
  try {
    const res = await postJson(
      `http://127.0.0.1:${port}/api/v1/responses`,
      { model: "xc-home", input: [{ type: "additional_tools", role: "developer" }, { type: "message", role: "user", content: [{ type: "input_text", text: "hi" }] }] },
      { "x-codex-turn-metadata": JSON.stringify({ request_kind: "compaction" }) },
    )
    assert.equal(res.status, 200)
    await res.text()
    assert.equal(mainUp.received.length, 1)
    // Unconfigured compaction passes through main upstream unchanged (not sanitized by compaction branch)
    assert.equal(mainUp.received[0].body.input.length, 2)
  } finally {
    proxy.server.closeAllConnections?.()
    await new Promise((resolve) => proxy.server.close(resolve))
    await mainUp.close()
  }
})
