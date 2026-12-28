import test from 'node:test'
import assert from 'node:assert/strict'
import { commandFor, effectCommands } from '../site/effects.js'

test('slash commands accept spaced, compact and full-width spellings', () => {
  for (const [name, examples] of Object.entries({
    cook: ['/megacook', '/Mega Cooking', ' ／ mega  cook ', '/mega-cooking'],
    swarm: ['/swarm it', '/swarmit'],
    zerg: ['/zerg it', '/ZERG_IT'],
    melt: ['/melt token', '/melt tokens', '/melttoken'],
  })) {
    for (const example of examples) assert.equal(commandFor(example)?.name, name, example)
  }
})

test('only an exact command or a consumed slash shortcut triggers effects', () => {
  assert.equal(commandFor('mega cooking', true).name, 'cook')
  assert.equal(commandFor('/melt token', true).name, 'melt')
  for (const query of ['mega cooking', 'melt token', '/melt', '/', '/melt token cost', 'try /zerg it']) {
    assert.equal(commandFor(query), undefined)
  }
  assert.equal(commandFor('how does token caching work?', true), undefined)
})

test('the Easter egg guide only lists playable commands with bilingual hints', () => {
  for (const command of effectCommands) {
    assert.equal(commandFor('/' + command.title.toLowerCase()), command)
    assert.ok(command.hint[0] && command.hint[1])
  }
})
