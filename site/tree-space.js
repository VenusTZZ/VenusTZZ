import { foliage } from './nature.js'

const { sin, cos, PI } = Math

function nearest(points, start) {
  let best,
    distance = Infinity
  for (const p of points) {
    const d = (p.x - start.x) ** 2 + (p.y - start.y) ** 2
    if (d < distance) {
      distance = d
      best = p
    }
  }
  return best
}

// The drawing supplies the centre lines of the limbs. Lift the endpoints into
// space and keep each fork on its parent's spine, even when viewed edge-on.
export function buildModel(spines, branches, leaves) {
  const wood = []
  const pieces = []
  const points = []
  function addLimb(path, parent, depth, branch) {
    const start = path[0]
    const z = parent?.z ?? 0
    const spread = depth - z
    for (const [i, p] of path.entries()) {
      const t = i / (path.length - 1)
      p.z = parent ? z + spread * t * (1.3 - 0.3 * t) : 19 * sin(t * PI * 2.7)
      p.branch = branch
      points.push(p)
    }
    start.anchor = parent
    // Short strips allow a limb to pass both behind and in front of another.
    const step = branch ? path.length : 10
    for (let i = 0; i < path.length - 1; i += step) {
      const strip = path.slice(i, i + step + 1)
      pieces.push({ strip, center: strip[strip.length >> 1] })
    }
  }
  for (const { points: path, depth } of spines) {
    addLimb(path, nearest(wood, path[0]), depth)
    wood.push(...path)
  }
  for (const [i, b] of branches.entries()) {
    const base = nearest(b.parent?.points || wood, b)
    const length = Math.hypot(b.x - b.tipX, b.y - b.tipY)
    const spread = 0.87 * sin(i * 12.73 + 1.2) + base.z / 310
    addLimb(b.points, base, base.z + length * spread, b)
  }
  for (const [i, leaf] of leaves.entries()) {
    const center = nearest(leaf.branch.points, leaf)
    pieces.push({ center, leaf, tilt: sin(i * 53.23) })
  }
  return { points, pieces, spines }
}

// Each strip is made of tapered ribbons following the projected normals.
// Thin highlights on the edges keep the engraved character of the 2D bark.
const bands = [
  [-1, 1, '#123d32'],
  [-0.93, 0.86, '#306454'],
  [-0.86, 0.32, '#53967a'],
  [-0.75, -0.08, '#84c5a2'],
  [-0.61, -0.31, '#beeacc'],
  [-0.54, -0.46, '#edffe0'],
  [-0.25, -0.19, '#4c8b74'],
  [0.2, 0.32, '#285949'],
  [0.55, 0.7, '#1c4639'],
  [0.88, 1, '#9bdcb2'],
]

function bark(ctx, strip) {
  const start = strip[0]
  if (start.branch || start.radius < 1.65) {
    ctx.beginPath()
    ctx.moveTo(start.px, start.py)
    for (let i = 1; i < strip.length; i++) ctx.lineTo(strip[i].px, strip[i].py)
    ctx.lineWidth = Math.max(0.72, start.radius * 1.6)
    ctx.strokeStyle = '#a4dcbc'
    ctx.stroke()
    if (start.radius > 1.3) {
      ctx.lineWidth = start.radius * 0.7
      ctx.strokeStyle = '#265143'
      ctx.stroke()
    }
    return
  }
  for (const [a, b, color] of bands) {
    ctx.beginPath()
    for (const p of strip) ctx.lineTo(p.px + a * p.nx, p.py + a * p.ny)
    for (let i = strip.length - 1; i >= 0; i--) {
      const p = strip[i]
      ctx.lineTo(p.px + b * p.nx, p.py + b * p.ny)
    }
    ctx.fillStyle = color
    ctx.fill()
  }
  // Short irregular cuts pick up the hatching on the roots.
  ctx.lineWidth = 0.55
  for (const p of strip) {
    if (p.radius < 3) continue
    const offset = 0.15 * sin(p.y * 17)
    ctx.beginPath()
    ctx.moveTo(p.px - p.nx, p.py - p.ny)
    ctx.lineTo(p.px + p.nx + p.ny * offset, p.py + p.ny - p.nx * offset)
    ctx.strokeStyle = offset > 0 ? '#0a382a85' : '#c4f7c966'
    ctx.stroke()
  }
}

function blade(ctx, m, tilt, p, yaw, t, palette) {
  m.px = p.px
  m.py = p.py
  const angle = m.a + m.branch.rotation + 0.14 * sin(t * 2.5 + m.x * 0.1)
  const dx = cos(angle) * cos(yaw) + tilt * sin(yaw)
  const dy = sin(angle) + 0.12 * (tilt * cos(yaw) - cos(angle) * sin(yaw))
  const length = m.len * p.scale * 1.18
  const x = dx * length
  const y = dy * length
  const roll = sin(tilt * 6 + yaw + t * 1.3)
  const w = 0.34 + 0.13 * roll
  const bend = 0.12 * tilt
  const u = x * 0.52 - y * bend
  const v = y * 0.52 + x * bend
  ctx.save()
  ctx.translate(p.px, p.py)
  ctx.fillStyle = palette[m.color]
  ctx.beginPath()
  ctx.moveTo(0, 0)
  ctx.quadraticCurveTo(u - w * y, v + w * x, x, y)
  ctx.quadraticCurveTo(u + w * y, v - w * x, 0, 0)
  ctx.fill()
  ctx.fillStyle = '#09392f'
  ctx.globalAlpha *= 0.32 - 0.24 * roll
  ctx.beginPath()
  ctx.moveTo(0, 0)
  ctx.quadraticCurveTo(u, v, x, y)
  ctx.quadraticCurveTo(u + w * y, v - w * x, 0, 0)
  ctx.fill()
  ctx.restore()
}

export function projectTree(model, t, yaw) {
  const c = cos(yaw),
    s = sin(yaw)
  for (const p of model.points) {
    const { x, y, z, branch } = p
    const height = Math.max(0, (410 - y) / 355)
    // The buried end of the trunk stays anchored to the roots and pitcher.
    const weight = Math.min(1, height * 9)
    const depth = (z * c - (x - 354) * s) * weight * 0.88
    const scale = 1150 / (1150 - depth)
    const wind = sin(t * 1.25 + 0.004 * (x + z)) * height * height
    p.depth = depth
    p.scale = scale
    p.px = 354 + ((x - 354) * (1 - weight) + ((x - 354) * c + z * s) * weight * 0.88 + wind * 11) * scale
    p.py = 260 + (y - 260 + height * 15 + depth * 0.12 + wind * 3) * scale
    if (branch && (branch.rotation || branch.dx || branch.dy)) {
      const dx = x - branch.x,
        dy = y - branch.y
      p.px += branch.dx + (cos(branch.rotation) - 1) * dx - sin(branch.rotation) * dy
      p.py += branch.dy + sin(branch.rotation) * dx + (cos(branch.rotation) - 1) * dy
    }
    if (p.anchor) {
      p.px = p.anchor.px
      p.py = p.anchor.py
    }
    p.radius = p.w * scale * 0.55
  }
  for (const { points } of model.spines) {
    for (let i = 0; i < points.length; i++) {
      const p = points[i],
        prev = points[i - 1] || p,
        next = points[i + 1] || p
      const x = next.px - prev.px,
        y = next.py - prev.py
      const d = p.radius / (Math.hypot(x, y) || 1)
      p.nx = -y * d
      p.ny = x * d
    }
  }
  model.pieces.sort((a, b) => a.center.depth - b.center.depth)
}

function render(ctx, model, t, yaw, season) {
  projectTree(model, t, yaw)
  ctx.save()
  ctx.lineCap = ctx.lineJoin = 'round'
  for (const { strip, center, leaf, tilt } of model.pieces) {
    ctx.globalAlpha = Math.min(1, Math.max(0.36, 0.86 + center.depth / 480))
    if (leaf) blade(ctx, leaf, tilt, center, yaw, t, foliage[season])
    else bark(ctx, strip)
  }
  ctx.restore()
}

export function treeView(art, ctx, spines, branches, leaves) {
  const bar = art.querySelector('.tree-view')
  const group = bar.querySelector('[role=group]')
  const [flat, space] = bar.querySelectorAll('button')
  const hint = bar.querySelector('span')
  let model,
    drag,
    yaw = 0,
    target = 0,
    active = false,
    automatic = true
  const reduce = matchMedia('(prefers-reduced-motion: reduce)')
  function localize() {
    const zh = document.documentElement.lang === 'zh-CN'
    group.setAttribute('aria-label', zh ? '树的视图' : 'Tree view')
    flat.title = zh ? '切换到平面插画' : 'Show the illustration'
    space.title = zh ? '立体视图，拖动或按左右方向键旋转' : '3D view · Drag or use arrow keys to rotate'
    hint.textContent = zh ? '左右拖动旋转' : 'Drag to rotate'
  }
  function select(on) {
    if (on === active) return
    active = on
    if (active && !model) model = buildModel(spines, branches, leaves)
    art.classList.toggle('spatial', active)
    flat.setAttribute('aria-pressed', String(!active))
    space.setAttribute('aria-pressed', String(active))
    automatic = true
    hint.hidden = !active
    yaw = reduce.matches ? 0.48 : 0
    target = 0.48
    drag = null
  }
  flat.onclick = () => select(false)
  space.onclick = () => select(true)
  space.onkeydown = (e) => {
    if (!active || !['ArrowLeft', 'ArrowRight', 'Home'].includes(e.key)) return
    e.preventDefault()
    automatic = false
    hint.hidden = true
    target = e.key === 'Home' ? 0 : target + ((e.key === 'ArrowRight' ? 1 : -1) * PI) / 8
  }
  art.addEventListener('pointerdown', (e) => {
    if (
      !active ||
      !e.isPrimary ||
      e.button !== 0 ||
      e.target.closest('.tree-view, .water-touch, .fruit, .fruit-tip')
    )
      return
    drag = { id: e.pointerId, x: e.clientX, yaw, moved: false }
  })
  art.addEventListener('pointermove', (e) => {
    if (drag?.id !== e.pointerId) return
    const dx = e.clientX - drag.x
    if (!drag.moved && Math.abs(dx) < 5) return
    if (!drag.moved) {
      art.setPointerCapture(e.pointerId)
      drag.moved = true
      automatic = false
      hint.hidden = true
    }
    target = drag.yaw + (dx * 2 * PI) / art.clientWidth
  })
  const release = (e) => {
    if (drag?.id === e.pointerId) drag = null
  }
  window.addEventListener('pointerup', release)
  window.addEventListener('pointercancel', release)
  localize()
  bar.hidden = false
  return {
    localize,
    get active() {
      return active
    },
    get dragging() {
      return drag?.moved
    },
    draw(t, season) {
      const orbit = automatic && !reduce.matches ? 0.24 * sin(t * 0.42) : 0
      yaw += (target + orbit - yaw) * (reduce.matches ? 1 : drag?.moved ? 0.6 : 0.17)
      render(ctx, model, t, yaw, season)
    },
  }
}
