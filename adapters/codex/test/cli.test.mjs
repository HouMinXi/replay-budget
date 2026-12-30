import { test } from "node:test"
import assert from "node:assert/strict"
import http from "node:http"
import { spawn, execFile } from "node:child_process"
import { promisify } from "node:util"
import { fileURLToPath } from "node:url"
import { mkdtempSync, symlinkSync, rmSync, existsSync } from "node:fs"
import os from "node:os"
import { parseArgs, modelListArg } from "../src/cli.mjs"

const CLI_PATH = fileURLToPath(new URL("../src/cli.mjs", import.meta.url))
const execFileP = promisify(execFile)

function cleanEnv(extra = {}) {
  const base = {}
  for (const k of ["PATH", "HOME", "LANG"]) {
    if (process.env[k] !== undefined) base[k] = process.env[k]
  }
  return { ...base, ...extra }
}

async function runCli(argv, extraEnv = {}) {
  try {
    const res = await execFileP(process.execPath, [CLI_PATH, ...argv], {
      env: cleanEnv(extraEnv),
      timeout: 8000,
      maxBuffer: 1024 * 1024,
    })
    return { code: 0, stdout: res.stdout, stderr: res.stderr }
  } catch (e) {
    return { code: typeof e.code === "number" ? e.code : 1, stdout: e.stdout || "", stderr: e.stderr || "", err: e }
  }
}

test("parseArgs: supports --k=v and --k v, rejects unknown flags and missing values", () => {
  assert.deepEqual(parseArgs(["--port=0", "--upstream", "http://127.0.0.1:9", "--trigger", "85"]), {
    port: "0",
    upstream: "http://127.0.0.1:9",
    trigger: "85",
  })
  assert.deepEqual(parseArgs(["--help"]), { help: true })
  assert.deepEqual(
    parseArgs([
      "--compaction-upstream", "https://oneapi.yhroot.com/v1",
      "--compaction-model=yinhe-flash",
      "--compaction-api-key-env", "ONEAPI_API_KEY",
    ]),
    {
      "compaction-upstream": "https://oneapi.yhroot.com/v1",
      "compaction-model": "yinhe-flash",
      "compaction-api-key-env": "ONEAPI_API_KEY",
    },
  )
  assert.throws(() => parseArgs(["--compaction-upstream"]), /requires a value/)
  assert.throws(() => parseArgs(["--port"]), /requires a value/)
  assert.throws(() => parseArgs(["--port", "--upstream", "http://x"]), /requires a value/)
  assert.throws(() => parseArgs(["--bogus", "1"]), /unknown option/)
  assert.throws(() => parseArgs(["positional"]), /unexpected argument/)
})

test("cli --help exits 0 and prints usage without starting listener", async () => {
  const r = await runCli(["--help"])
  assert.equal(r.code, 0)
  assert.match(r.stdout, /Usage:/)
  assert.match(r.stdout, /--upstream/)
  assert.match(r.stdout, /origin-only/i)
  assert.equal(r.stderr, "")
})

test("cli invalid arguments exit 2 with clean stderr (no stack trace)", async () => {
  const cases = [
    { argv: [], match: /required/ },
    { argv: ["--trigger", "abc", "--upstream", "http://127.0.0.1:9"], match: /--trigger/ },
    { argv: ["--trigger", "0", "--upstream", "http://127.0.0.1:9"], match: /--trigger/ },
    { argv: ["--keep", "-5", "--upstream", "http://127.0.0.1:9"], match: /--keep/ },
    { argv: ["--keep", "1.5", "--upstream", "http://127.0.0.1:9"], match: /--keep/ },
    { argv: ["--hard-cap", "xyz", "--upstream", "http://127.0.0.1:9"], match: /--hard-cap/ },
    { argv: ["--trigger", "50", "--keep", "60", "--upstream", "http://127.0.0.1:9"], match: /keepTurns < trigger/ },
    { argv: ["--port", "abc", "--upstream", "http://127.0.0.1:9"], match: /invalid port/ },
    { argv: ["--port", "-1", "--upstream", "http://127.0.0.1:9"], match: /invalid port/ },
    { argv: ["--port", "70000", "--upstream", "http://127.0.0.1:9"], match: /invalid port/ },
    { argv: ["--upstream", "http://127.0.0.1:9", "--port"], match: /requires a value/ },
    { argv: ["--upstream", "http://127.0.0.1:9/api/v1"], match: /origin-only/ },
    { argv: ["--upstream", "http://127.0.0.1:9", "--bogus", "1"], match: /unknown option/ },
    { argv: ["--upstream", "http://127.0.0.1:9", "--compaction-upstream", "http://user:pw@127.0.0.1:9/v1"], match: /credentials/ },
    { argv: ["--upstream", "http://127.0.0.1:9", "--compaction-upstream", "ftp://127.0.0.1/v1"], match: /http or https/ },
    { argv: ["--upstream", "http://127.0.0.1:9", "--compaction-upstream", "not-a-url"], match: /compactionUpstreamUrl/ },
    { argv: ["--upstream", "http://127.0.0.1:9", "extra-positional"], match: /unexpected argument/ },
  ]
  for (const c of cases) {
    const r = await runCli(c.argv)
    assert.equal(r.code, 2, `argv ${JSON.stringify(c.argv)} must exit 2, got ${r.code}`)
    assert.match(r.stderr, c.match, `stderr mismatch for ${JSON.stringify(c.argv)}: ${r.stderr}`)
    assert.ok(!r.stderr.includes("at file://"), `stderr must not be a raw stack trace: ${r.stderr}`)
    assert.ok(!r.stderr.includes("at async"), `stderr must not be an async stack trace: ${r.stderr}`)
  }
})

test("cli rejects credentials embedded in --upstream without leaking password to stderr", async () => {
  const r = await runCli(["--upstream", "http://user:topsecretpw123@127.0.0.1:20128"])
  assert.equal(r.code, 2)
  assert.match(r.stderr, /credentials/)
  assert.ok(!r.stdout.includes("topsecretpw123") && !r.stderr.includes("topsecretpw123"), "password must never appear in output")
})

test("cli --port=0 --upstream=... starts ephemeral listener, serves request, and exits cleanly on SIGTERM", async () => {
  const SSE = 'data: {"type":"response.output_text.delta","delta":"CLI-OK"}\n\n'
  let mockHits = 0
  const mock = http.createServer(async (req, res) => {
    mockHits++
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "text/event-stream" })
    res.end(SSE)
  })
  await new Promise((r) => mock.listen(0, "127.0.0.1", r))
  const mockPort = mock.address().port

  const child = spawn(process.execPath, [
    CLI_PATH,
    `--listen=127.0.0.1`,
    `--port=0`,
    `--upstream=http://127.0.0.1:${mockPort}`,
  ], { env: cleanEnv(), stdio: ["ignore", "pipe", "pipe"] })

  let stdout = ""
  let stderr = ""
  child.stdout.on("data", (d) => { stdout += d.toString() })
  child.stderr.on("data", (d) => { stderr += d.toString() })

  const exitPromise = new Promise((resolve) => child.on("exit", (code, signal) => resolve({ code, signal })))
  const killBackstop = setTimeout(() => {
    try { child.kill("SIGKILL") } catch {}
  }, 10_000)

  try {
    const line = await new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(new Error(`cli did not print listening line; stdout=${stdout} stderr=${stderr}`)), 6000)
      const check = () => {
        const m = /turn-fold: listening on http:\/\/127\.0\.0\.1:(\d+) -> (http:\/\/[^\s]+)/.exec(stdout)
        if (m) {
          clearTimeout(t)
          resolve(m)
        }
      }
      child.stdout.on("data", check)
      child.on("exit", () => {
        clearTimeout(t)
        reject(new Error(`cli exited early; stdout=${stdout} stderr=${stderr}`))
      })
      check()
    })
    const proxyPort = Number(line[1])
    assert.ok(Number.isInteger(proxyPort) && proxyPort > 0, `ephemeral port must be positive integer, got ${line[1]}`)
    assert.equal(line[2], `http://127.0.0.1:${mockPort}`, "startup line prints upstream origin")

    const r = await fetch(`http://127.0.0.1:${proxyPort}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: "Bearer cli-key" },
      body: JSON.stringify({ model: "m", input: [{ type: "message", role: "user", content: "hi" }] }),
    })
    assert.equal(r.status, 200)
    assert.equal(await r.text(), SSE)
    assert.equal(mockHits, 1)

    child.kill("SIGTERM")
    const exited = await Promise.race([
      exitPromise,
      new Promise((resolve) => setTimeout(() => resolve({ timeout: true }), 5000)),
    ])
    assert.deepEqual(exited, { code: 0, signal: null }, `cli must exit 0 cleanly on SIGTERM, got ${JSON.stringify(exited)}`)
  } finally {
    clearTimeout(killBackstop)
    try { child.kill("SIGKILL") } catch {}
    await new Promise((r) => {
      if (child.exitCode !== null || child.signalCode !== null) return r()
      child.once("exit", r)
    })
    await new Promise((r) => {
      mock.closeAllConnections?.()
      mock.close(r)
    })
  }
})

test("cli invoked through a symlink still runs main() (realpath entry guard) and cleans temp symlink dir", async () => {
  const dir = mkdtempSync(`${os.tmpdir()}/turnfold-cli-sym-`)
  try {
    const link = `${dir}/codex-turn-fold-link`
    symlinkSync(CLI_PATH, link)
    const r = await new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [link, "--help"], { env: cleanEnv(), stdio: ["ignore", "pipe", "pipe"] })
      let stdout = "", stderr = ""
      child.stdout.on("data", (d) => { stdout += d.toString() })
      child.stderr.on("data", (d) => { stderr += d.toString() })
      const timer = setTimeout(() => {
        child.kill("SIGKILL")
        reject(new Error("symlink cli --help timed out"))
      }, 6000)
      child.on("exit", (code) => {
        clearTimeout(timer)
        resolve({ code, stdout, stderr })
      })
      child.on("error", (e) => {
        clearTimeout(timer)
        reject(e)
      })
    })
    assert.equal(r.code, 0, `symlink invocation must run main and exit 0, got ${r.code} stderr=${r.stderr}`)
    assert.match(r.stdout, /Usage:/)
  } finally {
    rmSync(dir, { recursive: true, force: true })
    assert.equal(existsSync(dir), false, "temporary symlink directory must be removed")
  }
})

async function spawnAndInspectStart(extraEnv, extraArgs = []) {
  const child = spawn(process.execPath, [CLI_PATH, "--listen", "127.0.0.1", "--port", "0", "--upstream", "http://127.0.0.1:9", ...extraArgs], {
    env: cleanEnv(extraEnv),
    stdio: ["ignore", "pipe", "pipe"],
  })
  let stdout = ""
  let stderr = ""
  child.stdout.on("data", (d) => { stdout += d.toString() })
  child.stderr.on("data", (d) => { stderr += d.toString() })
  try {
    const t0 = Date.now()
    while (Date.now() - t0 < 5000) {
      if (stdout.includes("listening on")) break
      await new Promise((r) => setTimeout(r, 25))
    }
    // Give one more tick for compaction route line written synchronously right after
    await new Promise((r) => setTimeout(r, 80))
    const exitedEarly = child.exitCode !== null
    child.kill("SIGTERM")
    const code = await new Promise((resolve) => {
      const timer = setTimeout(() => { try { child.kill("SIGKILL") } catch {} ; resolve(-9) }, 3000)
      child.on("close", (c) => { clearTimeout(timer); resolve(c) })
    })
    return { stdout, stderr, code, exitedEarly }
  } catch (e) {
    try { child.kill("SIGKILL") } catch {}
    throw e
  }
}

test("cli compaction env vars map to startup line without printing secret; whitespace URL disables route", async () => {
  const r = await spawnAndInspectStart({
    TURN_FOLD_COMPACTION_UPSTREAM: "http://127.0.0.1:9/v1",
    TURN_FOLD_COMPACTION_MODEL: "custom-flash",
    TURN_FOLD_COMPACTION_API_KEY_ENV: "MY_CUSTOM_KEY",
    MY_CUSTOM_KEY: "super-secret-key-value-xyz",
  })
  assert.equal(r.exitedEarly, false, `cli exited early: ${r.stderr}`)
  assert.match(r.stdout, /turn-fold: compaction route -> http:\/\/127\.0\.0\.1:9 model=custom-flash key_env=MY_CUSTOM_KEY/)
  assert.ok(!r.stdout.includes("super-secret-key-value-xyz"), "stdout must never print compaction key")
  assert.ok(!r.stderr.includes("super-secret-key-value-xyz"), "stderr must never print compaction key")
  assert.equal(r.code, 0, `SIGTERM exit code expected 0, got ${r.code} stderr=${r.stderr}`)

  const r2 = await spawnAndInspectStart({ TURN_FOLD_COMPACTION_UPSTREAM: "   " })
  assert.equal(r2.exitedEarly, false)
  assert.match(r2.stdout, /listening on/)
  assert.ok(!r2.stdout.includes("compaction route ->"), "whitespace-only compaction upstream must not enable route")
  assert.equal(r2.code, 0)
})

test("SIGTERM during an active stream lets the in-flight response drain cleanly before exit 0", async () => {
  let sentPart1 = null
  const server = http.createServer(async (req, res) => {
    for await (const c of req) void c
    res.writeHead(200, { "content-type": "application/octet-stream", connection: "close" })
    res.write("part-one|")
    res.flushHeaders?.()
    sentPart1()
    setTimeout(() => {
      res.write("part-two-done")
      res.end()
    }, 200)
  })
  await new Promise((r) => server.listen(0, "127.0.0.1", r))
  const upPort = server.address().port

  const child = spawn(process.execPath, [CLI_PATH, "--listen", "127.0.0.1", "--port", "0", "--upstream", `http://127.0.0.1:${upPort}`], {
    env: cleanEnv(),
    stdio: ["ignore", "pipe", "pipe"],
  })
  let stdout = ""
  let stderr = ""
  child.stdout.on("data", (d) => { stdout += d.toString() })
  child.stderr.on("data", (d) => { stderr += d.toString() })

  let exited = null
  child.on("close", (code, signal) => { exited = { code, signal } })

  try {
    const t0 = Date.now()
    while (Date.now() - t0 < 5000 && !stdout.includes("listening on")) {
      await new Promise((r) => setTimeout(r, 20))
    }
    const m = /listening on http:\/\/127\.0\.0\.1:(\d+)/.exec(stdout)
    assert.ok(m, `proxy did not start listening: ${stdout} ${stderr}`)
    const pPort = Number(m[1])

    let resolvePart1
    const part1Promise = new Promise((r) => { resolvePart1 = r })
    sentPart1 = resolvePart1

    const result = await new Promise((resolve, reject) => {
      const req = http.request({
        host: "127.0.0.1", port: pPort, path: "/v1/responses", method: "POST",
        headers: { "content-type": "text/plain", "content-length": 6 },
      }, (res) => {
        const chunks = []
        let gotFirst = false
        res.on("data", (c) => {
          chunks.push(c)
          if (!gotFirst && Buffer.concat(chunks).toString("utf8").includes("part-one|")) {
            gotFirst = true
            child.kill("SIGTERM")
          }
        })
        res.on("end", () => resolve({ status: res.statusCode, body: Buffer.concat(chunks).toString("utf8") }))
        res.on("error", reject)
      })
      req.on("error", reject)
      req.write("stream")
      req.end()
    })
    await part1Promise
    const tEnd = Date.now()
    while (!exited && Date.now() - tEnd < 5000) await new Promise((r) => setTimeout(r, 20))

    assert.equal(result.status, 200)
    assert.equal(result.body, "part-one|part-two-done", "in-flight stream must not be cut off by SIGTERM")
    assert.deepEqual(exited, { code: 0, signal: null }, `expected clean exit 0, got ${JSON.stringify(exited)} stderr=${stderr}`)
  } finally {
    if (!exited) {
      try { child.kill("SIGKILL") } catch {}
      await new Promise((r) => child.on("close", r))
    }
    server.closeAllConnections?.()
    await new Promise((r) => server.close(r))
  }
})

test("parseArgs and modelListArg handle no-fold-models", () => {
  assert.deepEqual(parseArgs(["--no-fold-models", "yinhe-thinking,a"]), { "no-fold-models": "yinhe-thinking,a" })
  assert.deepEqual(parseArgs(["--no-fold-models", "first", "--no-fold-models", "second"]), { "no-fold-models": "second" }, "duplicate flag is last-wins like other value flags")
  assert.throws(() => parseArgs(["--no-fold-models="]), /requires a value/)
  assert.deepEqual(modelListArg(" a, b, a , ,c "), ["a", "b", "c"])
  assert.deepEqual(modelListArg(""), [])
  assert.deepEqual(modelListArg(undefined), [])
  assert.throws(() => modelListArg(42), /comma-separated string/)
})

test("CLI --no-fold-models flag and TURN_FOLD_NO_FOLD_MODELS env bypass fold at runtime and exit cleanly", async () => {
  const upstreamInputs = []
  const mock = http.createServer((req, res) => {
    const chunks = []
    req.on("data", (c) => chunks.push(c))
    req.on("end", () => {
      const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8"))
      upstreamInputs.push({ model: parsed.model, len: parsed.input.length })
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end('data: {"type":"response.completed"}\n\n')
    })
  })
  await new Promise((r) => mock.listen(0, "127.0.0.1", r))
  const upPort = mock.address().port

  async function runChild(extraArgs, envExtra, sendBodies) {
    const child = spawn(process.execPath, [CLI_PATH, "--listen", "127.0.0.1", "--port", "0", "--upstream", `http://127.0.0.1:${upPort}`, "--trigger", "6", "--keep", "3", "--hard-cap", "20", "--emergency-keep", "2", ...extraArgs], {
      env: cleanEnv(envExtra),
      stdio: ["ignore", "pipe", "pipe"],
    })
    let stdout = ""
    let stderr = ""
    child.stdout.on("data", (d) => { stdout += d.toString() })
    child.stderr.on("data", (d) => { stderr += d.toString() })
    let exited = null
    child.on("close", (code, signal) => { exited = { code, signal } })
    try {
      const t0 = Date.now()
      while (Date.now() - t0 < 5000 && !stdout.includes("listening on")) {
        await new Promise((r) => setTimeout(r, 20))
      }
      const m = /listening on http:\/\/127\.0\.0\.1:(\d+)/.exec(stdout)
      assert.ok(m, `child did not listen: ${stdout} ${stderr}`)
      assert.ok(stdout.includes("turn-fold: no-fold models (bypass proactive and 400 fold):"), `no-fold log line missing: ${stdout}`)
      const pPort = Number(m[1])
      for (const b of sendBodies) {
        await new Promise((resolve, reject) => {
          const req = http.request({ host: "127.0.0.1", port: pPort, path: "/v1/responses", method: "POST", headers: { "content-type": "application/json" } }, (res) => {
            res.resume()
            res.on("end", resolve)
          })
          req.on("error", reject)
          req.end(JSON.stringify(b))
        })
      }
      child.kill("SIGTERM")
      const tEnd = Date.now()
      while (!exited && Date.now() - tEnd < 5000) await new Promise((r) => setTimeout(r, 20))
      assert.deepEqual(exited, { code: 0, signal: null }, `expected clean exit 0, got ${JSON.stringify(exited)} stderr=${stderr}`)
      return stdout
    } finally {
      if (!exited) {
        try { child.kill("SIGKILL") } catch {}
        await new Promise((r) => child.on("close", r))
      }
    }
  }

  function big(model, turns) {
    const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "task" }] }]
    for (let i = 0; i < turns; i++) {
      input.push({ type: "function_call", call_id: `${model}_${i}`, name: "exec_command", arguments: "{}" })
      input.push({ type: "function_call_output", call_id: `${model}_${i}`, output: "ok" })
    }
    return { model, stream: true, input }
  }

  try {
    const origLen = 41
    await runChild(["--no-fold-models", "yinhe-thinking"], {}, [big("yinhe-thinking", 20), big("xc-home", 20)])
    assert.equal(upstreamInputs.length, 2)
    assert.equal(upstreamInputs[0].len, origLen, "CLI flag must keep exempt model input unfolded")
    assert.ok(upstreamInputs[1].len < origLen, "CLI flag must still fold non-exempt model")

    upstreamInputs.length = 0
    await runChild([], { TURN_FOLD_NO_FOLD_MODELS: " yinhe-thinking , other " }, [big("yinhe-thinking", 20), big("xc-home", 20)])
    assert.equal(upstreamInputs[0].len, origLen, "env var must keep exempt model unfolded")
    assert.ok(upstreamInputs[1].len < origLen, "env var must still fold non-exempt model")
  } finally {
    mock.closeAllConnections?.()
    await new Promise((r) => mock.close(r))
  }
})

test("CLI omits no-fold startup line when list is absent, empty, or whitespace-only", async () => {
  const mock = http.createServer((req, res) => { res.writeHead(200); res.end() })
  await new Promise((r) => mock.listen(0, "127.0.0.1", r))
  const upPort = mock.address().port
  try {
    for (const variant of [
      { args: [], env: {} },
      { args: [], env: { TURN_FOLD_NO_FOLD_MODELS: "   " } },
      { args: ["--no-fold-models", "  ,  "], env: { TURN_FOLD_NO_FOLD_MODELS: "ignored-by-flag" } },
    ]) {
      const child = spawn(process.execPath, [CLI_PATH, "--listen", "127.0.0.1", "--port", "0", "--upstream", `http://127.0.0.1:${upPort}`, ...variant.args], {
        env: cleanEnv(variant.env),
        stdio: ["ignore", "pipe", "pipe"],
      })
      let stdout = ""
      let stderr = ""
      child.stdout.on("data", (d) => { stdout += d.toString() })
      child.stderr.on("data", (d) => { stderr += d.toString() })
      let exited = null
      child.on("close", (code, signal) => { exited = { code, signal } })
      try {
        const t0 = Date.now()
        while (Date.now() - t0 < 5000 && !stdout.includes("listening on")) {
          await new Promise((r) => setTimeout(r, 20))
        }
        assert.ok(stdout.includes("listening on"), `child failed to listen: ${stdout} ${stderr}`)
        assert.equal(stdout.includes("turn-fold: no-fold models"), false, `no-fold startup line must be absent for ${JSON.stringify(variant)}: ${stdout}`)
        child.kill("SIGTERM")
        const tEnd = Date.now()
        while (!exited && Date.now() - tEnd < 5000) await new Promise((r) => setTimeout(r, 20))
        assert.deepEqual(exited, { code: 0, signal: null }, `expected clean exit 0, got ${JSON.stringify(exited)}`)
      } finally {
        if (!exited) {
          try { child.kill("SIGKILL") } catch {}
          await new Promise((r) => child.on("close", r))
        }
      }
    }
  } finally {
    mock.closeAllConnections?.()
    await new Promise((r) => mock.close(r))
  }
})

test("CLI env TURN_FOLD_NO_FOLD_MODELS bypasses fold at runtime (independent of startup log output)", async () => {
  const upstreamLens = []
  const mock = http.createServer((req, res) => {
    const chunks = []
    req.on("data", (c) => chunks.push(c))
    req.on("end", () => {
      upstreamLens.push(JSON.parse(Buffer.concat(chunks).toString("utf8")).input.length)
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end('data: {"type":"response.completed"}\n\n')
    })
  })
  await new Promise((r) => mock.listen(0, "127.0.0.1", r))
  const upPort = mock.address().port
  const child = spawn(process.execPath, [CLI_PATH, "--listen", "127.0.0.1", "--port", "0", "--upstream", `http://127.0.0.1:${upPort}`, "--trigger", "6", "--keep", "3", "--hard-cap", "20", "--emergency-keep", "2"], {
    env: cleanEnv({ TURN_FOLD_NO_FOLD_MODELS: "yinhe-thinking" }),
    stdio: ["ignore", "pipe", "pipe"],
  })
  let stdout = ""
  let stderr = ""
  child.stdout.on("data", (d) => { stdout += d.toString() })
  child.stderr.on("data", (d) => { stderr += d.toString() })
  let exited = null
  child.on("close", (code, signal) => { exited = { code, signal } })
  try {
    const t0 = Date.now()
    while (Date.now() - t0 < 5000 && !stdout.includes("listening on")) {
      await new Promise((r) => setTimeout(r, 20))
    }
    const m = /listening on http:\/\/127\.0\.0\.1:(\d+)/.exec(stdout)
    assert.ok(m, `child did not listen: ${stdout} ${stderr}`)
    const pPort = Number(m[1])
    function big(model) {
      const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "task" }] }]
      for (let i = 0; i < 20; i++) {
        input.push({ type: "function_call", call_id: `${model}_${i}`, name: "exec_command", arguments: "{}" })
        input.push({ type: "function_call_output", call_id: `${model}_${i}`, output: "ok" })
      }
      return { model, stream: true, input }
    }
    for (const b of [big("yinhe-thinking"), big("xc-home")]) {
      await new Promise((resolve, reject) => {
        const req = http.request({ host: "127.0.0.1", port: pPort, path: "/v1/responses", method: "POST", headers: { "content-type": "application/json" } }, (res) => {
          res.resume()
          res.on("end", resolve)
        })
        req.on("error", reject)
        req.end(JSON.stringify(b))
      })
    }
    assert.equal(upstreamLens[0], 41, "env runtime bypass: exempt model input length must stay 41 unmodified")
    assert.ok(upstreamLens[1] < 41, "env runtime bypass: non-exempt model must still fold")
    child.kill("SIGTERM")
    const tEnd = Date.now()
    while (!exited && Date.now() - tEnd < 5000) await new Promise((r) => setTimeout(r, 20))
    assert.deepEqual(exited, { code: 0, signal: null }, `expected clean exit 0, stderr=${stderr}`)
  } finally {
    if (!exited) {
      try { child.kill("SIGKILL") } catch {}
      await new Promise((r) => child.on("close", r))
    }
    mock.closeAllConnections?.()
    await new Promise((r) => mock.close(r))
  }
})


test("cli: non-default --body-budget-kb and --body-item-cap-kb forward to live proxy; invalid values rejected", async () => {
  const { parseArgs, main } = await import("../src/cli.mjs")
  const parsed = parseArgs(["--body-budget-kb", "60", "--body-item-cap-kb=2"])
  assert.equal(parsed["body-budget-kb"], "60")
  assert.equal(parsed["body-item-cap-kb"], "2")

  // Spawn real CLI with non-default budget 40 KiB and item cap 2 KiB, verify banner AND actual upstream shrink
  const httpMod = await import("node:http")
  const { spawn: spawnChild } = await import("node:child_process")
  const received = []
  const mock = httpMod.createServer((req, res) => {
    const ch = []
    req.on("data", (c) => ch.push(c))
    req.on("end", () => {
      received.push(Buffer.concat(ch))
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end('data: {"type":"response.completed","response":{"status":"completed"}}\n\n')
    })
  })
  await new Promise((r) => mock.listen(0, "127.0.0.1", r))
  const child = spawnChild(process.execPath, [new URL("../src/cli.mjs", import.meta.url).pathname, "--listen", "127.0.0.1", "--port", "0", "--upstream", `http://127.0.0.1:${mock.address().port}`, "--body-budget-kb", "40", "--body-item-cap-kb", "2"], { stdio: ["ignore", "pipe", "pipe"] })
  let stdout = "", stderr = "", exited = null
  child.stdout.on("data", (d) => { stdout += d.toString() })
  child.stderr.on("data", (d) => { stderr += d.toString() })
  child.on("exit", (code, signal) => { exited = { code, signal } })
  try {
    const t0 = Date.now()
    while (Date.now() - t0 < 5000 && !stdout.includes("body budget shrink enabled above")) await new Promise((r) => setTimeout(r, 20))
    assert.ok(stdout.includes("listening on"), `child should listen: ${stdout} ${stderr}`)
    assert.ok(stdout.includes("body budget shrink enabled above 40 KiB (item cap 2 KiB)"), `banner must reflect custom values: ${stdout}`)
    const pPort = Number(/listening on http:\/\/127\.0\.0\.1:(\d+)/.exec(stdout)[1])
    const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "task" }] }]
    for (let i = 0; i < 20; i++) {
      input.push({ type: "function_call", call_id: "f" + i, name: "exec", arguments: "{}" })
      input.push({ type: "function_call_output", call_id: "f" + i, output: "F".repeat(10_000) })
    }
    await new Promise((resolve, reject) => {
      const req = httpMod.request({ host: "127.0.0.1", port: pPort, path: "/v1/responses", method: "POST", headers: { "content-type": "application/json" } }, (res) => { res.resume(); res.on("end", resolve) })
      req.on("error", reject)
      req.end(JSON.stringify({ model: "xc-home", stream: true, input }))
    })
    const ups = JSON.parse(received[0].toString("utf8"))
    const shrunkOuts = ups.input.filter((it) => it.type === "function_call_output" && it.output.includes("shortened from"))
    assert.ok(shrunkOuts.length >= 8, "old outputs shrink with forwarded budget")
    for (const o of shrunkOuts) assert.ok(Buffer.byteLength(o.output, "utf8") < 2 * 1024, "each shrunk output is below forwarded 2 KiB item cap, not default 4 KiB")
    child.kill("SIGTERM")
    const tEnd = Date.now()
    while (!exited && Date.now() - tEnd < 5000) await new Promise((r) => setTimeout(r, 20))
    assert.deepEqual(exited, { code: 0, signal: null })
  } finally {
    if (!exited) child.kill("SIGKILL")
    mock.closeAllConnections?.()
    await new Promise((r) => mock.close(r))
  }

  const prev = process.env.TURN_FOLD_BODY_BUDGET_KB
  try {
    process.env.TURN_FOLD_BODY_BUDGET_KB = "-5"
    assert.equal(await main(["--upstream", "http://127.0.0.1:1", "--port", "0"]), 2)
    process.env.TURN_FOLD_BODY_BUDGET_KB = "abc"
    assert.equal(await main(["--upstream", "http://127.0.0.1:1", "--port", "0"]), 2)
  } finally {
    if (prev === undefined) delete process.env.TURN_FOLD_BODY_BUDGET_KB
    else process.env.TURN_FOLD_BODY_BUDGET_KB = prev
  }
})


test("cli: --body-budget-kb 0 starts cleanly, disables shrink and exits 0 on SIGTERM", async () => {
  const http = await import("node:http")
  const { spawn } = await import("node:child_process")
  const received = []
  const mock = http.createServer((req, res) => {
    const ch = []
    req.on("data", (c) => ch.push(c))
    req.on("end", () => {
      received.push(Buffer.concat(ch))
      res.writeHead(200, { "content-type": "text/event-stream" })
      res.end('data: {"type":"response.completed","response":{"status":"completed"}}\n\n')
    })
  })
  await new Promise((r) => mock.listen(0, "127.0.0.1", r))
  const upPort = mock.address().port
  const child = spawn(process.execPath, [new URL("../src/cli.mjs", import.meta.url).pathname, "--listen", "127.0.0.1", "--port", "0", "--upstream", `http://127.0.0.1:${upPort}`, "--body-budget-kb", "0"], { stdio: ["ignore", "pipe", "pipe"] })
  let stdout = "", stderr = ""
  let exited = null
  child.stdout.on("data", (d) => { stdout += d.toString() })
  child.stderr.on("data", (d) => { stderr += d.toString() })
  child.on("exit", (code, signal) => { exited = { code, signal } })
  try {
    const t0 = Date.now()
    while (Date.now() - t0 < 5000 && !stdout.includes("listening on")) await new Promise((r) => setTimeout(r, 20))
    assert.ok(stdout.includes("listening on"), `should listen with budget 0: stdout=${stdout} stderr=${stderr} exited=${JSON.stringify(exited)}`)
    assert.ok(!stdout.includes("body budget shrink enabled"), "disabled budget must not print enabled banner")
    const m = /listening on http:\/\/127\.0\.0\.1:(\d+)/.exec(stdout)
    const pPort = Number(m[1])
    const input = [{ type: "message", role: "user", content: [{ type: "input_text", text: "task" }] }]
    for (let i = 0; i < 20; i++) {
      input.push({ type: "function_call", call_id: "q" + i, name: "exec", arguments: "{}" })
      input.push({ type: "function_call_output", call_id: "q" + i, output: "Q".repeat(15_000) })
    }
    const raw = JSON.stringify({ model: "xc-home", stream: true, input })
    await new Promise((resolve, reject) => {
      const req = http.request({ host: "127.0.0.1", port: pPort, path: "/v1/responses", method: "POST", headers: { "content-type": "application/json" } }, (res) => { res.resume(); res.on("end", resolve) })
      req.on("error", reject)
      req.end(raw)
    })
    assert.equal(Buffer.byteLength(received[0], "utf8"), Buffer.byteLength(raw, "utf8"))
    child.kill("SIGTERM")
    const tEnd = Date.now()
    while (!exited && Date.now() - tEnd < 5000) await new Promise((r) => setTimeout(r, 20))
    assert.deepEqual(exited, { code: 0, signal: null })
  } finally {
    if (!exited) child.kill("SIGKILL")
    mock.closeAllConnections?.()
    await new Promise((r) => mock.close(r))
  }
})
