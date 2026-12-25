import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync, existsSync, readdirSync, statSync } from "node:fs"

const packageUrl = new URL("../package.json", import.meta.url)
const pkgDir = new URL("../", import.meta.url)
const pkg = JSON.parse(readFileSync(packageUrl, "utf8"))

function walkFiles(dirUrl) {
  const out = []
  for (const name of readdirSync(dirUrl)) {
    const child = new URL(name + (statSync(new URL(name, dirUrl)).isDirectory() ? "/" : ""), dirUrl)
    if (statSync(child).isDirectory()) out.push(...walkFiles(child))
    else out.push(child.href.slice(pkgDir.href.length))
  }
  return out.sort()
}

// Apply npm's `files` allowlist semantics (directory entries include their subtree; exact file entries include that file).
function coveredByFilesAllowlist(relPath) {
  return pkg.files.some((entry) => relPath === entry || relPath.startsWith(entry.replace(/\/$/, "") + "/"))
}

test("package metadata files allowlist covers all src/, test/ and README files referenced by the package", () => {
  assert.ok(Array.isArray(pkg.files), "package.json files must be an explicit array")
  assert.ok(pkg.files.includes("src"), "package files must include src/")
  assert.ok(pkg.files.includes("README.md"), "package files must include README.md")
  assert.ok(pkg.files.includes("test"), "package files must include test/ so declared npm test script runs after install")

  assert.equal(pkg.publishConfig?.registry, "https://registry.npmjs.org/", "publishConfig must pin official npm registry")
  assert.equal(pkg.publishConfig?.access, "public", "publishConfig must allow public access")

  assert.match(pkg.scripts.test, /test\/\*\.test\.ts/)

  const allProjectFiles = [
    ...walkFiles(new URL("src/", pkgDir)),
    ...walkFiles(new URL("test/", pkgDir)),
    "README.md",
  ]
  for (const rel of allProjectFiles) {
    assert.ok(coveredByFilesAllowlist(rel), `file ${rel} must be covered by package.json files allowlist`)
  }

  // Every glob-matched unit test file referenced by scripts.test exists on disk and is inside files allowlist
  const testFiles = walkFiles(new URL("test/", pkgDir)).filter((f) => /^test\/[^/]+\.test\.ts$/.test(f))
  assert.ok(testFiles.length >= 4, `expected unit test files in test/*.test.ts, got ${testFiles.length}`)

  const entryRel = pkg.exports["."].replace(/^\.\//, "")
  assert.ok(existsSync(new URL(pkg.exports["."], packageUrl)), "exported entrypoint must exist on disk")
  assert.ok(coveredByFilesAllowlist(entryRel), "exported entrypoint must be covered by package.json files allowlist")
})
