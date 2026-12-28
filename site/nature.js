import { constellation, meteorShower } from './sky.js'

const { sin, cos, PI } = Math
const clamp = (x) => Math.max(0, Math.min(1, x))
const sample = (list) => list[Math.floor(Math.random() * list.length)]
const summer = ['#51b889', '#7fecad', '#6ccea3', '#b0ebc0', '#c0ebd7', '#99dcb5', '#439e79']
export const foliage = {
  spring: ['#6bc782', '#98efa9', '#badb83', '#9de4b2', '#dbf6c6', '#a7db6a', '#46ae75'],
  summer,
  autumn: ['#d69458', '#efb672', '#a0c883', '#f2cc82', '#e5b374', '#de8759', '#82ac75'],
  winter: ['#75bcae', '#97dfc9', '#86bcbc', '#d8f3eb', '#e0f4fa', '#a3d5d0', '#5ea591'],
}

function dot(c, x, y, r, color) {
  c.fillStyle = color
  c.beginPath()
  c.arc(x, y, r, 0, 2 * PI)
  c.fill()
}

function flower(c, x, y, size, angle, light) {
  c.save()
  c.translate(x, y)
  c.rotate(angle)
  c.scale(size, size)
  const ink = light ? '#b74643' : '#ffbda9'
  for (let i = 0; i < 5; i++) {
    c.rotate((PI * 2) / 5)
    c.fillStyle = i % 2 ? ink : light ? '#e57563' : '#ffe2c6'
    c.beginPath()
    c.moveTo(0, 0)
    c.bezierCurveTo(-8, -8, -1, -12, 0, -9)
    c.bezierCurveTo(5, -13, 6, -5, 0, 0)
    c.fill()
    c.strokeStyle = '#ab54457d'
    c.beginPath()
    c.moveTo(0, 0)
    c.lineTo(0, -6)
    c.stroke()
  }
  dot(c, 0, 0, 2.2, '#92612c')
  dot(c, 0, 0, 1.5, '#ffdc68')
  c.restore()
}

function butterfly(c, t, i) {
  c.save()
  c.rotate(0.4 * sin(t * 1.8 + i))
  const flap = 0.15 + 0.85 * Math.abs(sin(t * 8 + i * 2))
  for (const sign of [-1, 1]) {
    c.save()
    c.scale(flap * sign, 1)
    c.fillStyle = i % 2 ? '#eca64d' : '#89cfc9'
    c.strokeStyle = '#22504a'
    c.lineWidth = 1.3
    c.beginPath()
    c.moveTo(0, 2)
    c.bezierCurveTo(4, -10, 19, -17, 14, -5)
    c.quadraticCurveTo(13, -1, 8, 1)
    c.bezierCurveTo(16, 7, 7, 14, 0, 2)
    c.fill()
    c.stroke()
    dot(c, 10, -6, 1.8, '#ffffe4')
    c.beginPath()
    c.moveTo(0, -3)
    c.quadraticCurveTo(1, -7, 4, -9)
    c.stroke()
    c.restore()
  }
  c.fillStyle = '#193b30'
  c.beginPath()
  c.ellipse(0, 1, 1.4, 6, 0, 0, 2 * PI)
  c.fill()
  c.restore()
}

function firefly(c, t, i) {
  const r = 1.8 + 0.7 * sin(t * 3 + i * 5)
  const glow = c.createRadialGradient(0, 0, 0, 0, 0, r * 9)
  glow.addColorStop(0, '#fbff9f')
  glow.addColorStop(0.24, '#c6fb5060')
  glow.addColorStop(1, '#baf44400')
  dot(c, 0, 0, r * 9, glow)
  dot(c, 0, 0, r, '#ffffc3')
}

// This layer is separate from the filtered tree so amber wings and pink petals
// keep their natural colours on both light and dark paper.
export function createNature(art, leaves) {
  const canvas = art.querySelector('.nature')
  const c = canvas.getContext('2d')
  c.scale(2, 2)
  const blooms = []
  const drifting = []
  const insects = Array.from({ length: 8 }, () => ({ dx: 0, dy: 0 }))
  const times = { aquarius: -Infinity, meteor: -Infinity, fireflies: -Infinity, butterflies: -Infinity }
  let t = 0
  let lastDrop = -10
  function drop(leaf, direction = 1) {
    if (!leaf || drifting.length >= 14) return
    drifting.push({ x: leaf.px, y: leaf.py, at: t, dir: direction, phase: Math.random() * 6 })
  }
  function brush(point, from) {
    if (t - lastDrop < 0.42 || Math.hypot(point.x - from.x, point.y - from.y) < 5) return
    const near = leaves.filter((m) => Math.hypot(m.px - point.x, m.py - point.y) < 54)
    if (!near.length) return
    lastDrop = t
    drop(sample(near), Math.sign(point.x - from.x) || 1)
  }
  function dismissChart() {
    times.aquarius = -Infinity
    art.classList.remove('charting')
  }
  function trigger(action) {
    if (action === 'aquarius') art.classList.add('charting')
    if (action === 'bloom') {
      const free = leaves.filter(
        (m) => !m.fruit && blooms.every((b) => Math.hypot(b.m.x - m.x, b.m.y - m.y) > 36),
      )
      if (blooms.length >= 12) blooms.shift()
      if (free.length) blooms.push({ m: sample(free), at: t })
    }
    if (action === 'leaves') {
      for (let i = 0; i < 7; i++) drop(sample(leaves))
    }
    if (Object.hasOwn(times, action)) times[action] = t
  }
  function draw(seconds, season, light, pointer, label, zh) {
    const dt = Math.min(0.1, seconds - t)
    t = seconds
    c.clearRect(0, 0, 720, 600)
    if (season === 'winter') {
      for (let i = 0; i < 55; i++) {
        const y = (t * (13 + (i % 15)) + i * 59) % 467
        const x = 57 + ((i * 167) % 596) + sin(t + i) * 13
        c.globalAlpha = Math.min(1, y / 60, (467 - y) / 72) * 0.73
        dot(c, x, y, 1 + (i % 3) * 0.54, light ? '#62979b' : '#eaffff')
      }
      c.globalAlpha = 1
      for (let i = 0; i < leaves.length; i += 9) {
        const m = leaves[i]
        c.fillStyle = light ? '#96bfc1' : '#e6f9ff'
        c.beginPath()
        c.ellipse(m.px, m.py - 2, 4.4, 1.5, 0.35 * sin(i), 0, PI * 2)
        c.fill()
      }
    }
    if (season === 'spring') {
      for (let i = 2; i < leaves.length; i += 29) {
        const m = leaves[i]
        if (!m.fruit) flower(c, m.px, m.py, 0.6 + 0.23 * sin(i), i, light)
      }
    }
    for (const { m, at } of blooms) {
      const p = clamp((t - at) / 0.85)
      flower(c, m.px, m.py, 1.32 * (1 - (1 - p) ** 3), m.x + 0.6 * p, light)
    }
    if (season === 'autumn' && t - lastDrop > 1.2) {
      lastDrop = t
      drop(sample(leaves))
    }
    for (let i = drifting.length - 1; i >= 0; i--) {
      const leaf = drifting[i]
      const age = t - leaf.at
      const y = leaf.y + age * 58 + age ** 2 * 4
      if (y > 479) {
        drifting.splice(i, 1)
        continue
      }
      const a = age * 3 + leaf.phase
      c.save()
      c.translate(leaf.x + leaf.dir * (age * 13 + 27 * (sin(a) - sin(leaf.phase))), y)
      c.rotate(a * 0.55)
      c.scale(1, cos(a) * 0.86)
      c.globalAlpha = clamp((479 - y) / 70)
      c.fillStyle = season === 'autumn' ? '#d99441' : light ? '#3e8959' : '#8fd7a0'
      c.beginPath()
      c.moveTo(-10, 0)
      c.quadraticCurveTo(-2, -10, 10, 0)
      c.quadraticCurveTo(-3, 8, -10, 0)
      c.fill()
      c.strokeStyle = '#285535'
      c.beginPath()
      c.moveTo(-13, 0)
      c.lineTo(5, 0)
      c.stroke()
      c.restore()
    }
    const fireflyAge = t - times.fireflies
    const fireflyOpacity = clamp(Math.min(fireflyAge / 0.6, (9 - fireflyAge) / 1.5))
    const butterflies = t - times.butterflies < 9 ? 5 : 2
    const count = light ? butterflies : fireflyOpacity > 0 ? insects.length : 0
    for (let i = 0; i < count; i++) {
      const bug = insects[i]
      const x =
        360 + (166 + 64 * sin(0.36 * t + i * 7)) * cos(t * 0.23 + PI * i * 1.23) + 27 * sin(t * 1.3 + i)
      const y = 251 + 128 * sin(0.42 * t + i * 2.22) + 24 * cos(t * 1.71 + i)
      const dx = pointer ? x - pointer.x : 0,
        dy = pointer ? y - pointer.y : 0
      const r = Math.hypot(dx, dy)
      const push = r > 0 && r < 93 ? (93 - r) / r : 0
      const ease = 1 - Math.exp(-dt * (push ? 8 : 2))
      bug.dx += ((push ? dx * push : 0) - bug.dx) * ease
      bug.dy += ((push ? dy * push : 0) - bug.dy) * ease
      c.save()
      c.translate(x + bug.dx, y + bug.dy)
      if (light) butterfly(c, t, i)
      else {
        c.globalAlpha = fireflyOpacity
        firefly(c, t, i)
      }
      c.restore()
    }
    if (t - times.meteor < 4.5) meteorShower(c, t - times.meteor, light)
    if (times.aquarius !== -Infinity) {
      if (t - times.aquarius < 7) constellation(c, t - times.aquarius, light, label, zh)
      else dismissChart()
    }
  }
  return { draw, trigger, brush, dismissChart }
}
