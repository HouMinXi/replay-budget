import assert from "node:assert/strict"
import http from "node:http"
import fs from "node:fs"
import { spawn } from "node:child_process"
import { createTurnFoldProxy } from "/adapter/src/server.mjs"
import { countModelBlocks } from "/adapter/src/fold.mjs"

// Only run inside real-codex-e2e.sh's isolated network namespace (loopback only).
assert.equal(process.env.HOME, "/workhome")

const TARGET_ROUNDS = 160
const stats = {
  control: { requests: 0, turn400s: 0, maxBlocks: 0, completedCallIds: new Set(), toolCalls: 0, drift400Sent: false },
  proxied: { requests: 0, turn400s: 0, maxBlocks: 0, toolCalls: 0, cacheKeys: new Set(), authHeaders: new Set(), completedCallIds: new Set(), drift400Sent: false },
  drift: { requests: 0, turn400s: 0, maxBlocks: 0, toolCalls: 0, cacheKeys: new Set(), authHeaders: new Set(), completedCallIds: new Set(), drift400Sent: false },
}

function sseResponseEvents(response) {
  return (
    `event: response.created\ndata: ${JSON.stringify({ type: "response.created", response: { ...response, status: "in_progress", output: [] } })}\n\n` +
    response.output
      .map((item, i) => `event: response.output_item.done\ndata: ${JSON.stringify({ type: "response.output_item.done", output_index: i, item })}\n\n`)
      .join("") +
    `event: response.completed\ndata: ${JSON.stringify({ type: "response.completed", response })}\n\n`
  )
}

const mock = http.createServer(async (req, res) => {
  let raw = ""
  for await (const c of req) raw += c
  const hmode = req.headers["x-run-mode"]
  const mode = hmode === "control" ? "control" : hmode === "drift" ? "drift" : "proxied"
  const st = stats[mode]
  const body = JSON.parse(raw)
  const blocks = countModelBlocks(body.input || [])
  st.requests++
  st.maxBlocks = Math.max(st.maxBlocks, blocks)
  if (body.prompt_cache_key) st.cacheKeys?.add(body.prompt_cache_key)
  if (req.headers.authorization) st.authHeaders?.add(req.headers.authorization)

  // Strict relay 100-turn cap plus optional one-shot drift rejection at round 50.
  const driftReject = mode === "drift" && !st.drift400Sent && st.completedCallIds.size >= 50
  if (blocks >= 100 || driftReject) {
    if (driftReject) st.drift400Sent = true
    st.turn400s++
    res.writeHead(400, { "content-type": "application/json" })
    res.end(JSON.stringify({ error: { code: "session_turn_limit_exceeded", message: "\u5f53\u524d\u4f1a\u8bdd\u6a21\u578b\u5df2\u56de\u590d 100 \u8f6e\uff0c\u8fbe\u5230\u4e0a\u9650\u3002" } }))
    return
  }

  // Track completed tool rounds monotonically via call_id set so offline folding
  // of old tool outputs from `input` never resets the round counter.
  for (const it of body.input || []) {
    if (it.type === "function_call_output" && typeof it.call_id === "string") st.completedCallIds.add(it.call_id)
  }
  const doneCalls = st.completedCallIds.size
  const baseResp = { id: "resp_" + st.requests, object: "response", created_at: 1700000000, model: "gpt-6.1-sol" }

  if (doneCalls >= TARGET_ROUNDS) {
    const item = {
      id: "msg_done_" + st.requests,
      type: "message",
      status: "completed",
      role: "assistant",
      content: [{ type: "output_text", text: "DONE-160-ROUNDS", annotations: [] }],
    }
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(sseResponseEvents({ ...baseResp, status: "completed", output: [item], usage: { input_tokens: 100, output_tokens: 10, total_tokens: 110 } }))
    return
  }

  const item = {
    id: "fc_" + st.requests + "_" + doneCalls,
    type: "function_call",
    status: "completed",
    name: "exec_command",
    arguments: JSON.stringify({ cmd: "echo round-" + doneCalls }),
    call_id: "call_" + doneCalls + "_" + st.requests,
  }
  st.toolCalls = (st.toolCalls || 0) + 1
  res.writeHead(200, { "content-type": "text/event-stream" })
  res.end(sseResponseEvents({ ...baseResp, status: "completed", output: [item], usage: { input_tokens: 100, output_tokens: 10, total_tokens: 110 } }))
})

await new Promise((r) => mock.listen(0, "127.0.0.1", r))
const mockPort = mock.address().port
const mockUpstream = `http://127.0.0.1:${mockPort}/v1`

const proxy = createTurnFoldProxy({
  listenHost: "127.0.0.1",
  port: 0,
  upstreamUrl: `http://127.0.0.1:${mockPort}`,
  trigger: 90,
  keepTurns: 60,
  hardCap: 100,
  emergencyKeepTurns: 15,
  logger: { info: () => {}, warn: (...a) => console.warn("[proxy warn]", ...a) },
})
const proxyAddr = await proxy.listen()
const proxyUrl = `http://127.0.0.1:${proxyAddr.port}/v1`

function runCodex(label, baseURL, modeHeader) {
  const homeDir = `/workhome/${label}`
  const codexHome = `${homeDir}/.codex`
  const workDir = `${homeDir}/work`
  fs.mkdirSync(codexHome, { recursive: true })
  fs.mkdirSync(workDir, { recursive: true })
  fs.writeFileSync(
    `${codexHome}/config.toml`,
    `
model = "gpt-6.1-sol"
model_provider = "localmock"
model_context_window = 400000
model_auto_compact_token_limit = 2000000
approval_policy = "never"
sandbox_mode = "read-only"

[model_providers.localmock]
name = "localmock"
base_url = "${baseURL}"
wire_api = "responses"
requires_openai_auth = false
env_key = "CODEX_TEST_KEY"
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0

[model_providers.localmock.http_headers]
x-run-mode = "${modeHeader}"
`,
  )

  return new Promise((resolve, reject) => {
    const child = spawn(
      "/usr/bin/timeout",
      [
        "-k",
        "5s",
        "150s",
        "/codex",
        "exec",
        "--ephemeral",
        "--ignore-rules",
        "--skip-git-repo-check",
        "-s",
        "read-only",
        "-C",
        workDir,
        "Run the requested commands until finished.",
      ],
      {
        cwd: workDir,
        detached: true,
        stdio: ["ignore", "pipe", "pipe"],
        env: {
          HOME: homeDir,
          CODEX_HOME: codexHome,
          CODEX_TEST_KEY: "local-test-key",
          PATH: "/usr/bin:/bin",
          LANG: "C.UTF-8",
        },
      },
    )
    let out = ""
    let err = ""
    child.stdout.on("data", (d) => (out += d))
    child.stderr.on("data", (d) => (err += d))
    const timer = setTimeout(() => {
      try {
        process.kill(-child.pid, "SIGKILL")
      } catch {}
    }, 160_000)
    child.on("exit", (code, signal) => {
      clearTimeout(timer)
      resolve({ code, signal, stdout: out, stderr: err })
    })
    child.on("error", (e) => {
      clearTimeout(timer)
      reject(e)
    })
  })
}

try {
  // 1. Control: real Codex connected directly to the capped mock upstream.
  const control = await runCodex("control", mockUpstream, "control")
  console.log(
    "CONTROL:",
    JSON.stringify({ code: control.code, maxBlocks: stats.control.maxBlocks, completedToolCalls: stats.control.completedCallIds.size, turn400s: stats.control.turn400s, requests: stats.control.requests }),
  )
  assert.notEqual(control.code, 0, `control run without proxy must fail at turn cap; stderr=${control.stderr.slice(-300)}`)
  assert.ok(stats.control.maxBlocks >= 100, `control must reach >=100 blocks before failing, saw ${stats.control.maxBlocks}`)
  assert.ok(stats.control.turn400s >= 1, "control must hit the upstream turn-limit 400")

  // 2. Experiment: same Codex binary, same mock cap, routed through the fold proxy.
  const proxied = await runCodex("proxied", proxyUrl, "proxied")
  console.log(
    "PROXIED:",
    JSON.stringify({
      code: proxied.code,
      maxBlocks: stats.proxied.maxBlocks,
      turn400s: stats.proxied.turn400s,
      requests: stats.proxied.requests,
      toolCalls: stats.proxied.toolCalls,
      completedToolCalls: stats.proxied.completedCallIds.size,
      uniqueCacheKeys: stats.proxied.cacheKeys.size,
      uniqueAuthHeaders: stats.proxied.authHeaders.size,
    }),
  )
  if (proxied.code !== 0) {
    console.log("PROXIED STDERR TAIL:", proxied.stderr.slice(-1500))
    console.log("PROXIED STDOUT TAIL:", proxied.stdout.slice(-500))
  }
  assert.equal(proxied.code, 0, "proxied Codex must complete 160 tool rounds past the 100-turn cap")
  assert.match(proxied.stdout, /DONE-160-ROUNDS/)
  assert.equal(stats.proxied.turn400s, 0, "proactive fold proxy must prevent all turn-limit 400s from reaching upstream")
  assert.ok(stats.proxied.maxBlocks < 100, `proxy must keep outgoing model blocks < 100, saw ${stats.proxied.maxBlocks}`)
  assert.ok(stats.proxied.toolCalls >= TARGET_ROUNDS, `expected >= ${TARGET_ROUNDS} tool calls driven, got ${stats.proxied.toolCalls}`)
  assert.ok(stats.proxied.completedCallIds.size >= TARGET_ROUNDS, `expected >= ${TARGET_ROUNDS} distinct tool outputs completed, got ${stats.proxied.completedCallIds.size}`)
  assert.equal(stats.proxied.authHeaders.size, 1, "proxy must not change Authorization header")
  assert.ok(stats.proxied.cacheKeys.size <= 1, "proxy must not rotate prompt_cache_key within a session")

  // 3. Drift rescue: relay injects one turn-limit 400 at round 50 that proactive fold missed;
  // passive 400 fallback must fold offline and retry so Codex still completes 160 rounds.
  const driftRun = await runCodex("drift", proxyUrl, "drift")
  console.log(
    "DRIFT:",
    JSON.stringify({
      code: driftRun.code,
      maxBlocks: stats.drift.maxBlocks,
      turn400s: stats.drift.turn400s,
      requests: stats.drift.requests,
      completedToolCalls: stats.drift.completedCallIds.size,
    }),
  )
  if (driftRun.code !== 0) console.log("DRIFT STDERR TAIL:", driftRun.stderr.slice(-1200))
  assert.equal(driftRun.code, 0, "Codex must survive the single injected turn-limit 400 via proxy fallback")
  assert.match(driftRun.stdout, /DONE-160-ROUNDS/)
  assert.equal(stats.drift.turn400s, 1, "mock must have injected and seen exactly one turn-limit 400")
  assert.ok(stats.drift.completedCallIds.size >= TARGET_ROUNDS, "Codex must finish all 160 tool rounds after passive rescue")

  console.log("REAL CODEX E2E PASS: direct hit 100-turn cap and failed; proactive proxy ran 160 rounds with 0 400s; injected 400 rescued to 160 rounds")
} finally {
  await proxy.close()
  await new Promise((r) => {
    mock.closeAllConnections?.()
    mock.close(r)
  })
}
