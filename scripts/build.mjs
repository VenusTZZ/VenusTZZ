import { cpSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { scanNotes, writeLegacyLinks } from './notes.mjs'

const json = (file) => JSON.parse(readFileSync('content/' + file + '.json', 'utf8'))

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
  console.log(`Built ${pulls.length} PRs and ${notes.length} notes.`)
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) build()
