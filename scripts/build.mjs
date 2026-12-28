import { cpSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { pathToFileURL } from 'node:url'
import { scanNotes, writeLegacyLinks } from './notes.mjs'

const json = (file) => JSON.parse(readFileSync('content/' + file + '.json', 'utf8'))

// Keep HTML, styles, canvas code and module imports on the same release even
// when the browser still has the previous GitHub Pages assets cached.
function versionAssets() {
  const pages = ['index.html', 'notes/index.html']
  const hash = createHash('sha256')
  const assets = readdirSync('dist').filter((name) => /\.(js|css)$/.test(name)).sort()
  const modules = assets.filter((name) => name.endsWith('.js') && name !== 'data.js')
  for (const file of [...pages, ...assets]) {
    hash.update(readFileSync('dist/' + file))
  }
  const version = hash.digest('hex').slice(0, 12)
  for (const file of [...pages, ...modules]) {
    const path = 'dist/' + file
    const source = readFileSync(path, 'utf8')
    writeFileSync(path, source.replace(/(\.\.?\/[\w-]+\.(?:css|js))(?=['"])/g, '$1?v=' + version))
  }
}

export function build() {
  const repos = new Set(json('repositories'))
  const { asOf, pulls: snapshot } = json('pulls')
  const pulls = snapshot.filter((p) => repos.has(p.repo))
  const copy = json('abstracts')
  const notes = scanNotes()
  const data = { asOf, notes, pulls: pulls.map((p) => ({ ...p, ...copy[p.repo]?.[p.number] })) }
  rmSync('dist', { force: true, recursive: true })
  cpSync('site', 'dist', { recursive: true })
  cpSync('content/notes', 'dist/notes', { recursive: true })
  writeLegacyLinks({ outDir: 'dist' })
  writeFileSync('dist/data.js', 'export default ' + JSON.stringify(data) + '\n')
  versionAssets()
  console.log(`Built ${pulls.length} PRs and ${notes.length} notes.`)
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) build()
