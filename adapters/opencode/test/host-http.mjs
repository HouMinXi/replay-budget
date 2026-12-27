import assert from "node:assert/strict"
import { execFile } from "node:child_process"
import { mkdirSync, writeFileSync } from "node:fs"
import { createServer } from "node:http"
import { promisify } from "node:util"

// Only run inside host-http.sh's disposable home and loopback network.
assert.equal(process.argv[0], "/bin-node")
assert.equal(process.env.HOME, "/tmp/home")

const counts = {
  chatOnce: 0,
  respOnce: 0,
  alwaysTurn400: 0,
  policy400: 0,
  policyEcho400: 0,
  invalidEcho400: 0,
}
const bodies = { chatOnce: [], respOnce: [] }
const allHeaders = { chatOnce: [], respOnce: [] }

const RESP_SSE =
  'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_1","object":"response","created_at":1,"model":"limited-r","status":"in_progress","output":[]}}\n\n' +
  'event: response.output_item.added\ndata: {"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","status":"in_progress","role":"assistant","content":[]}}\n\n' +
  'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"probe-resp-ok","logprobs":[]}\n\n' +
  'event: response.output_item.done\ndata: {"type":"response.output_item.done","output_index":0,"item":{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"probe-resp-ok","annotations":[],"logprobs":[]}]}}\n\n' +
  'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_1","object":"response","created_at":1,"model":"limited-r","status":"completed","output":[{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"probe-resp-ok","annotations":[],"logprobs":[]}]}],"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}}}\n\n'

const server = createServer(async (req, res) => {
  let raw = ""
  for await (const chunk of req) raw += chunk
  const body = JSON.parse(raw)
  const scenario = String(req.headers["x-test-scenario"] || "")
  const url = req.url || ""

  if (scenario === "chatOnce") {
    counts.chatOnce++
    bodies.chatOnce.push(body)
    allHeaders.chatOnce.push({ ...req.headers })
    if (counts.chatOnce === 1) {
      res.writeHead(400, { "Content-Type": "application/json" })
      res.end(JSON.stringify({ error: { message: "\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 105 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650" } }))
      return
    }
    res.writeHead(200, { "Content-Type": "text/event-stream" })
    const choices = [{ index: 0, delta: { role: "assistant", content: "probe-chat-ok" }, finish_reason: "stop" }]
    res.end(`data: ${JSON.stringify({ id: "c1", object: "chat.completion.chunk", model: "limited", choices })}\n\ndata: [DONE]\n\n`)
    return
  }

  if (scenario === "respOnce") {
    counts.respOnce++
    bodies.respOnce.push(body)
    allHeaders.respOnce.push({ ...req.headers })
    if (counts.respOnce === 1) {
      res.writeHead(400, { "Content-Type": "application/json" })
      res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "This conversation has reached 100 model turns." } }))
      return
    }
    res.writeHead(200, { "Content-Type": "text/event-stream" })
    res.end(RESP_SSE)
    return
  }

  if (scenario === "alwaysTurn400") {
    counts.alwaysTurn400++
    res.writeHead(400, { "Content-Type": "application/json" })
    res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e" } }))
    return
  }

  if (scenario === "policy400") {
    counts.policy400++
    res.writeHead(400, { "Content-Type": "application/json" })
    res.end(JSON.stringify({ error: { code: "cyber_policy", message: "cybersecurity risk" } }))
    return
  }

  if (scenario === "policyEcho400") {
    counts.policyEcho400++
    res.writeHead(400, { "Content-Type": "application/json" })
    res.end(
      JSON.stringify({
        error: {
          code: "cyber_policy",
          message: "policy block; relay limit text also present: \u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650",
        },
      }),
    )
    return
  }

  if (scenario === "invalidEcho400") {
    counts.invalidEcho400++
    res.writeHead(400, { "Content-Type": "application/json" })
    res.end(
      JSON.stringify({
        error: { code: "invalid_request", message: "bad input mentions session_turn_limit_exceeded inside echoed tool output" },
      }),
    )
    return
  }

  res.writeHead(404)
  res.end()
})

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve))
try {
  mkdirSync("seed")
  mkdirSync("work")
  mkdirSync("home/.config/opencode", { recursive: true })
  const baseURL = `http://127.0.0.1:${server.address().port}/v1`
  const chatProvider = {
    name: "local-chat",
    env: ["TEST_KEY"],
    package: "@opencode/ai/providers/openai-compatible",
    settings: { baseURL },
    models: { limited: { name: "limited", limit: { context: 200000 } } },
  }
  const respProvider = {
    name: "local-resp",
    env: ["TEST_KEY"],
    package: "@opencode/ai/providers/openai-compatible/responses",
    settings: { baseURL },
    models: { "limited-r": { name: "limited-r", limit: { context: 200000 } } },
  }
  const options = {
    guard: "fold",
    trigger: 95,
    hardCap: 100,
    emergencyKeepTurns: 12,
    providerIDs: ["relay", "relay-resp"],
    modelIDs: ["limited", "limited-r"],
  }
  writeFileSync(
    "home/.config/opencode/opencode.json",
    JSON.stringify({
      model: "relay/limited",
      providers: { relay: chatProvider, "relay-resp": respProvider },
      plugins: ["/tmp/seed", { package: "/adapter", options }],
    }),
  )
  writeFileSync(
    "seed/index.ts",
    `export default { id: 'seed', async setup(ctx) {
      await ctx.session.hook('context', draft => {
        const rows = []
        for (let i = 0; i < 80; i++) {
          rows.push({role: 'user', content: [{type:'text', text:'q-' + i}]})
          rows.push({role: 'assistant', content: [{type:'text', text:'a-' + i}]})
        }
        draft.messages.unshift(...rows)
      })
      let lateSeq = 0
      await ctx.session.hook('http.request', reqEv => {
        lateSeq++
        reqEv.request.headers.set('x-late-hook-seq', String(lateSeq))
      })
    } }`,
  )

  const run = (scenario, model) =>
    promisify(execFile)(
      "/bin-opencode",
      ["run", "--standalone", "--title", scenario, "--model", model, "task-marker-" + scenario],
      {
        cwd: "/tmp/work",
        timeout: 45000,
        env: {
          ...process.env,
          OPENCODE_CONFIG_CONTENT: JSON.stringify({
            providers:
              scenario === "chatOnce" ||
              scenario === "policy400" ||
              scenario === "policyEcho400" ||
              scenario === "invalidEcho400" ||
              scenario === "alwaysTurn400"
                ? { relay: { ...chatProvider, settings: { ...chatProvider.settings, headers: { "x-test-scenario": scenario } } } }
                : { "relay-resp": { ...respProvider, settings: { ...respProvider.settings, headers: { "x-test-scenario": scenario } } } },
          }),
        },
      },
    )

  const assertHeadersFidelity = (list, label) => {
    assert.ok(list[0]["content-type"] && list[1]["content-type"], label + " content-type present on both")
    assert.ok(list[0]["user-agent"] && list[1]["user-agent"], label + " user-agent present on both")
    for (const k of [
      "authorization",
      "content-type",
      "user-agent",
      "x-opencode-session",
      "x-opencode-session-id",
      "x-session-affinity",
      "x-session-id",
      "x-test-scenario",
    ]) {
      assert.equal(list[1][k], list[0][k], `${label} header ${k} must stay unchanged on host-native retry`)
    }
  }

  // Chat messages fallback on Chinese "105" variant without code field.
  const chatOut = await run("chatOnce", "relay/limited")
  assert.match(chatOut.stdout, /probe-chat-ok/)
  assert.equal(counts.chatOnce, 2, `expected 2 chat requests (1 original + 1 fallback retry), got ${counts.chatOnce}`)
  assertHeadersFidelity(allHeaders.chatOnce, "chatOnce")
  assert.equal(
    allHeaders.chatOnce[1]["x-late-hook-seq"],
    "2",
    "http.request hook must run again on host retry and produce the sent header",
  )
  assert.equal(bodies.chatOnce[0].model, bodies.chatOnce[1].model, "model must stay unchanged")
  const firstAsst = (bodies.chatOnce[0].messages || bodies.chatOnce[0].input || []).filter((m) => m.role === "assistant").length
  const secondAsst = (bodies.chatOnce[1].messages || bodies.chatOnce[1].input || []).filter((m) => m.role === "assistant").length
  assert.ok(secondAsst < firstAsst, "fallback retry must carry fewer assistant turns")

  // Responses input fallback.
  const respOut = await run("respOnce", "relay-resp/limited-r")
  assert.match(respOut.stdout, /probe-resp-ok/)
  assert.equal(counts.respOnce, 2, `expected 2 responses requests, got ${counts.respOnce}`)
  assertHeadersFidelity(allHeaders.respOnce, "respOnce")
  assert.equal(
    Number(allHeaders.respOnce[1]["x-late-hook-seq"]) > Number(allHeaders.respOnce[0]["x-late-hook-seq"]),
    true,
    "http.request hook must run again on responses retry",
  )
  assert.equal(bodies.respOnce[0].model, bodies.respOnce[1].model, "responses model must stay unchanged")
  assert.equal(
    bodies.respOnce[0].prompt_cache_key,
    bodies.respOnce[1].prompt_cache_key,
    "prompt_cache_key must stay unchanged across fallback retry",
  )
  assert.ok(
    bodies.respOnce[1].input.length < bodies.respOnce[0].input.length,
    "responses input must shrink on fallback retry",
  )

  // Persistent turn-limit 400 must never loop forever: exactly 1 original + 1 fallback retry.
  await assert.rejects(run("alwaysTurn400", "relay/limited"), (e) => {
    assert.equal(e.code, 1)
    return true
  })
  assert.equal(counts.alwaysTurn400, 2, `persistent 400 must stop at 2 requests, got ${counts.alwaysTurn400}`)

  // Policy 400 must NOT be retried by turn-cap.
  await assert.rejects(run("policy400", "relay/limited"), (e) => {
    assert.equal(e.code, 1)
    return true
  })
  assert.equal(counts.policy400, 1, `policy 400 must not be retried by turn-cap, got ${counts.policy400}`)

  // Policy 400 carrying echoed turn-limit text must NOT be retried.
  await assert.rejects(run("policyEcho400", "relay/limited"), (e) => {
    assert.equal(e.code, 1)
    return true
  })
  assert.equal(counts.policyEcho400, 1, `policy 400 with echoed turn-limit text must not be retried, got ${counts.policyEcho400}`)

  // Validation 400 echoing session_turn_limit_exceeded in message must NOT be retried.
  await assert.rejects(run("invalidEcho400", "relay/limited"), (e) => {
    assert.equal(e.code, 1)
    return true
  })
  assert.equal(counts.invalidEcho400, 1, `invalid_request 400 echoing code string must not be retried, got ${counts.invalidEcho400}`)

  console.log(
    "host-http summary:",
    JSON.stringify({
      chatOnce: counts.chatOnce,
      chatAssistantTurns: [firstAsst, secondAsst],
      respOnce: counts.respOnce,
      alwaysTurn400: counts.alwaysTurn400,
      policy400: counts.policy400,
      policyEcho400: counts.policyEcho400,
      invalidEcho400: counts.invalidEcho400,
    }),
  )
} finally {
  await new Promise((resolve) => {
    server.close(() => resolve(undefined))
    server.closeAllConnections?.()
  })
}
