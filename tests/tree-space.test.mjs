import test from 'node:test'
import assert from 'node:assert/strict'
import { buildModel, projectTree } from '../site/tree-space.js'

const point = (x, y) => ({ x, y, w: 5 })

test('rotating the canopy keeps the tree planted and the twigs connected', () => {
  const trunk = [point(354, 420), point(362, 300), point(351, 140)]
  const limb = [point(360, 300), point(250, 240)]
  const twig = { x: 250, y: 240, tipX: 200, tipY: 235, points: [point(250, 240), point(200, 235)] }
  const leaf = { x: 200, y: 235, branch: twig }
  const model = buildModel([{ points: trunk }, { points: limb, depth: 100 }], [twig], [leaf])
  assert.equal(model.pieces.find((p) => p.leaf === leaf).center, twig.points[1])
  for (let n = 0; n < 24; n++) {
    projectTree(model, n, (n * Math.PI) / 12)
    assert.equal(trunk[0].px, 354)
    assert.equal(trunk[0].py, 420)
    for (const [base, joint] of [
      [limb[0], trunk[1]],
      [twig.points[0], limb[1]],
    ]) {
      assert.equal(base.px, joint.px)
      assert.equal(base.py, joint.py)
    }
    assert.ok(model.points.every((p) => Number.isFinite(p.px + p.py)))
    const depths = model.pieces.map((piece) => piece.center.depth)
    assert.deepEqual(
      depths,
      [...depths].sort((a, b) => a - b),
    )
  }
})

test('branches at opposite depths swap sides and apparent size as the camera turns', () => {
  const trunk = [point(354, 420), point(354, 230)]
  const front = [point(354, 230), point(354, 150)]
  const back = [point(354, 230), point(354, 150)]
  const model = buildModel(
    [{ points: trunk }, { points: front, depth: 100 }, { points: back, depth: -100 }],
    [],
    [],
  )
  projectTree(model, 0, 0)
  assert.ok(front[1].scale > back[1].scale)
  projectTree(model, 0, Math.PI / 2)
  assert.ok(front[1].px > back[1].px)
  projectTree(model, 0, Math.PI)
  assert.ok(front[1].scale < back[1].scale)
  projectTree(model, 0, Math.PI * 1.5)
  assert.ok(front[1].px < back[1].px)
})
