import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { scanNotes } from '../scripts/notes.mjs'

const read = (file) => JSON.parse(readFileSync('content/' + file + '.json', 'utf8'))
const { pulls } = read('pulls')
const abstracts = read('abstracts')
const keys = new Set(pulls.map((p) => p.repo + '#' + p.number))
const notes = scanNotes()

test('only selected repositories are included in the PR archive', () => {
  const repos = new Set(read('repositories'))
  for (const { repo } of pulls) assert.ok(repos.has(repo), repo)
  for (const repo of Object.keys(abstracts)) assert.ok(repos.has(repo), repo)
})

test('public PRs have distinct repository-number pairs and bilingual copy', () => {
  assert.ok(pulls.length)
  assert.equal(keys.size, pulls.length)
  for (const { repo, number, title, state } of pulls) {
    assert.match(repo, /^[\w.-]+\/[\w.-]+$/)
    assert.ok(Number.isInteger(number) && number > 0)
    assert.ok(['open', 'merged', 'closed'].includes(state))
    const text = abstracts[repo]?.[number]
    assert.ok(title && text?.zh && text.summary && text.summaryZh, repo + '#' + number)
  }
})

test('every note resolves to two local files, PR links include the repository', () => {
  assert.ok(notes.length)
  for (const note of notes) {
    assert.ok(note.title && note.titleEn)
    for (const href of [note.href, note.hrefEn]) {
      assert.ok(href && existsSync('content/notes/' + decodeURIComponent(href)), note.file)
    }
    if (note.pr) assert.ok(keys.has(note.repo + '#' + note.pr), note.file)
  }
})

test('the interactive examples have no external script or style dependencies', () => {
  for (const note of notes) {
    for (const href of [note.href, note.hrefEn]) {
      const html = readFileSync('content/notes/' + decodeURIComponent(href), 'utf8')
      assert.doesNotMatch(html, /<(?:script|link)\b[^>]+(?:src|href)=["']https?:/i)
    }
  }
})
