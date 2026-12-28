import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { actions, currentSeason, featuredActions, gardenAction, lunarPhase, moreActions } from '../site/garden.js'
import { fruitSlots } from '../site/fruit.js'
import { phaseMask } from '../site/sky.js'

test('the quick guide puts the five homepage actions first and keeps every command accessible', () => {
  const ids = featuredActions.map(([key]) => key)
  assert.deepEqual(ids, ['meteor', 'bloom', 'autumn', 'auto', 'tour'])
  assert.deepEqual(new Set([...featuredActions, ...moreActions]), new Set(actions))
  assert.equal(featuredActions.length + moreActions.length, actions.length)
})

test('each menu command also works by name and in both languages', () => {
  for (const [key, en, zh] of actions) {
    assert.equal(gardenAction(key, true), key)
    for (const phrase of ['/' + key, en, zh]) assert.equal(gardenAction(phrase), key, phrase)
  }
  for (const [input, key] of Object.entries({
    '／HELP': 'help',
    '/eggs': 'eggs',
    彩蛋: 'eggs',
    '你有什么秘密？': 'help',
    请切换到白天: 'day',
    我想看流星雨: 'meteor',
    帮我给小树浇水: 'water',
    '/venus': 'aquarius',
    金星: 'aquarius',
    '/moon': 'aquarius',
    'switch to winter': 'winter',
    '请让树开花！': 'bloom',
  }))
    assert.equal(gardenAction(input), key, input)
  for (const q of [
    '介绍一下 DeepSpeed',
    '树的动画是怎么做的',
    'notes',
    'pulls',
    '/mega cooking',
    '/melt token',
    'water the tree #8962',
    'venus',
    'moon',
  ]) {
    assert.equal(gardenAction(q), undefined, q)
  }
})

test('seasons change at local midnight at the start of March, June, September and December', () => {
  for (const [month, season] of [
    [2, 'spring'],
    [5, 'summer'],
    [8, 'autumn'],
    [11, 'winter'],
  ]) {
    const boundary = new Date(2026, month, 1)
    assert.equal(currentSeason(boundary), season)
    assert.notEqual(currentSeason(new Date(boundary.getTime() - 1)), season)
  }
  assert.equal(currentSeason(new Date(2027, 0, 1)), 'winter')
})

// UTC phase times from https://aa.usno.navy.mil/api/moon/phases/year?year=2026
test('lunar light fraction and direction match reference phases', () => {
  for (const [stamp, index, fraction] of [
    ['03T10:03', 4, 1],
    ['10T15:48', 6, 0.5],
    ['18T19:52', 0, 0],
    ['26T04:47', 2, 0.5],
  ]) {
    const phase = lunarPhase(Date.parse('2026-01-' + stamp + 'Z'))
    assert.equal(phase.index, index)
    assert.ok(Math.abs(phase.fraction - fraction) < 0.01)
    if (fraction === 0.5) assert.equal(phase.waxing, index === 2)
  }
})

test('moon shadows blend gradually and mirror across waxing and waning phases', () => {
  const size = 101
  const equator = (fraction, waxing) => phaseMask(fraction, waxing, size).slice(50 * size, 51 * size)
  assert.ok(equator(0, true).every((a) => a === 255))
  assert.ok(equator(1, false).every((a) => a === 0))
  for (const fraction of [0.1, 0.5, 0.75]) {
    const row = equator(fraction, true)
    assert.deepEqual(row, equator(fraction, false).reverse())
    assert.ok(row.filter((a) => a > 0 && a < 255).length > 4)
    assert.ok(row.every((a, i) => !i || a <= row[i - 1]))
    const boundary = Math.round((1 - fraction) * size - 0.5)
    assert.ok(Math.abs(row[boundary] - 128) < 18)
  }
})

const leaves = Array.from({ length: 40 }, (_, i) => ({
  x: 80 + (i % 8) * 73,
  y: 65 + Math.floor(i / 8) * 73,
}))
test('harvest covers only merged PRs, keeping each project together when fruit cluster', () => {
  const { pulls } = JSON.parse(readFileSync('content/pulls.json', 'utf8'))
  const merged = pulls.filter((p) => p.state === 'merged')
  const slots = fruitSlots(leaves, pulls)
  assert.equal(slots.length, Math.min(20, merged.length))
  assert.deepEqual(new Set(slots.flatMap((s) => s.items)), new Set(merged))
  for (const { m } of slots) {
    assert.ok(leaves.includes(m))
    for (const other of slots)
      if (m !== other.m) assert.ok(Math.hypot(m.x - other.m.x, m.y - other.m.y) > 62)
  }
  const large = Array.from({ length: 80 }, (_, i) => ({
    repo: i === 0 ? 'A' : 'B',
    state: 'merged',
    number: i,
  }))
  const clusters = fruitSlots(leaves, large)
  assert.equal(clusters.length, 20)
  assert.deepEqual(
    clusters.flatMap((s) => s.items),
    large,
  )
  for (const slot of clusters) assert.equal(new Set(slot.items.map((p) => p.repo)).size, 1)
  assert.deepEqual(fruitSlots([], large), [])
  assert.deepEqual(fruitSlots(leaves, []), [])
})
