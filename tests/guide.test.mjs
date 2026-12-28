import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { scanNotes } from '../scripts/notes.mjs'
import { createGuide } from '../site/guide.js'

const read = (file) => JSON.parse(readFileSync('content/' + file + '.json', 'utf8'))
const copy = read('abstracts')
const pulls = read('pulls').pulls.map((p) => ({ ...p, ...copy[p.repo][p.number] }))
const notes = scanNotes()
const ask = createGuide({ pulls, notes })

test('each public PR resolves to its original source and its own note', () => {
  for (const p of pulls) {
    const { item } = ask(p.repo + ' #' + p.number)
    assert.equal(item.number, p.number)
    assert.equal(item.repo, p.repo)
    assert.equal(
      item.note,
      notes.find((n) => n.repo === p.repo && Number(n.pr) === p.number),
    )
  }
  assert.equal(ask('TGI #8962').item, undefined)
  assert.equal(ask('PR #999999').suggest, true)
})

test('bilingual questions use the right explanation and status', () => {
  const a = ask('AutoTP 的空分片是怎么修的？', {}, true)
  assert.equal(a.item.number, 8962)
  assert.match(a.text, /按查询头/)
  const b = ask('Do you have a diagram?', a.context)
  assert.equal(b.item.note.pr, '8962')
  assert.match(b.text, /HCCL/)
  assert.match(ask('KV cache').text, /2.4×/)
  assert.match(ask('RoPE').text, /position zero/)
  assert.equal(ask('DeepSpeed 8962').item.number, 8962)
  assert.equal(ask('What is TGI inference?').item.number, 1)
  assert.equal(ask('SwiGLU').item.note.pr, '')
  assert.match(ask('树的动画是怎么做的').text, /Canvas/)
  assert.match(ask('金星怎么动的？', {}, true).text, /点金星看水瓶座/)
  assert.match(ask('How does the tree work?').text, /Venus behind the tree/)
  assert.ok(ask('Tell me about Venus').repos)
})

test('follow-ups page through the same results and can refer to an item by position', () => {
  const a = ask('你在 DeepSpeed 做了什么？')
  assert.ok(a.context.matches.every((p) => p.repo === 'deepspeedai/DeepSpeed'))
  const b = ask('第二个呢', a.context)
  assert.equal(b.item.number, a.items[1].number)
  const c = ask('Show more', b.context)
  assert.deepEqual(c.items, a.context.matches.slice(3, 6))
  assert.equal(ask('Tell me about the first one', c.context).item, c.items[0])
  const open = ask('哪些还没有合并？', a.context)
  assert.deepEqual(
    open.context.matches,
    a.context.matches.filter((p) => p.state === 'open'),
  )
  const noteList = ask('其中哪些有图解？', a.context)
  assert.ok(noteList.context.matches.every((p) => p.note))
  assert.equal(ask('有哪些交互笔记？', b.context).context.matches.length, notes.length)
})

test('a PR without a diagram stays a summary and unknown questions offer suggestions', () => {
  const p = pulls.find((p) => !notes.some((n) => n.repo === p.repo && Number(n.pr) === p.number))
  const a = ask('#' + p.number)
  const b = ask('有图解吗？', a.context, true)
  assert.ok(b.text.includes(p.summaryZh))
  assert.equal(b.item.note, undefined)
  assert.match(b.text, /只有摘要/)
  assert.equal(ask('明天会下雨吗？').suggest, true)
  assert.equal(ask('Who are you?').repos.length, new Set(pulls.map((p) => p.repo)).size)
})
