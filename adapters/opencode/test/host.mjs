import assert from "node:assert/strict"
import { execFile } from "node:child_process"
import { mkdirSync, writeFileSync } from "node:fs"
import { createServer } from "node:http"
import { promisify } from "node:util"

// Only run inside host.sh's disposable home and loopback network.
assert.equal(process.argv[0], "/bin-node")
assert.equal(process.env.HOME, "/tmp/home")
const received = []
const server = createServer(async (req, res) => {
  let body = ""
  for await (const chunk of req) body += chunk
  received.push(JSON.parse(body).messages)
  res.writeHead(200, { "Content-Type": "text/event-stream" })
  const choices = [{ index: 0, delta: { role: "assistant", content: "probe-ok" }, finish_reason: "stop" }]
  res.end(
    `data: ${JSON.stringify({ id: "chatcmpl-test", object: "chat.completion.chunk", model: "limited", choices })}\n\ndata: [DONE]\n\n`,
  )
})
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve))
try {
  mkdirSync("seed")
  mkdirSync("work")
  mkdirSync("home/.config/opencode", { recursive: true })
  const settings = { baseURL: `http://127.0.0.1:${server.address().port}/v1` }
  const provider = {
    name: "local",
    env: ["TEST_KEY"],
    package: "@opencode/ai/providers/openai-compatible",
    settings,
    models: { limited: { name: "limited", limit: { context: 200000 } } },
  }
  const options = { guard: "fold", trigger: 90, providerIDs: ["relay"], modelIDs: ["limited"] }
  const plugins = ["/tmp/seed", { package: "/adapter", options }]
  const model = "relay/limited"
  writeFileSync(
    "home/.config/opencode/opencode.json",
    JSON.stringify({ model, providers: { relay: provider }, plugins }),
  )
  writeFileSync(
    "seed/index.ts",
    `export default { id: 'seed', async setup(ctx) {
    await ctx.session.hook('context', draft => {
      const rows = []
      for (let i = 0; i < 90; i++) {
        rows.push({role: 'user', content: [{type:'text', text:'question-' + i}]})
        rows.push({role: 'assistant', content: [{type:'text', text:'answer-' + i}]})
      }
      if (process.env.BROKEN) rows[1].content = [{type:'tool-call', id:'missing', name:'read', input:{}}]
      draft.messages.unshift(...rows)
    })
  } }`,
  )
  const run = (broken) =>
    promisify(execFile)("/bin-opencode", ["run", "--standalone", "--title", "test", "--model", model, "task-marker"], {
      cwd: "/tmp/work",
      timeout: 30000,
      env: { ...process.env, BROKEN: broken ? "1" : "" },
    })
  assert.match((await run(false)).stdout, /probe-ok/)
  assert.equal(received.length, 1)
  const replies = received[0].filter((m) => m.role === "assistant")
  assert.equal(replies.length, 65)
  assert.match(JSON.stringify(replies[0]), /answer-0/)
  assert.match(JSON.stringify(replies.at(-1)), /answer-89/)
  assert.match(JSON.stringify(received[0].at(-1)), /task-marker/)
  await assert.rejects(run(true), (e) => {
    if (e.code !== 1) return false
    assert.match(e.stderr, /turn-cap: fold refused \(invalid tool pairing or malformed row\)/)
    assert.doesNotMatch(e.stderr, /switch models/i)
    assert.doesNotMatch(e.stderr, /Summarize the session/i)
    return true
  })
  assert.equal(received.length, 1)
  console.log("OpenCode sent 65 replies and refused the incomplete batch before dispatch")
} finally {
  server.close()
}
