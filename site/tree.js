import data from './data.js'
import { resumeGarden } from './explore.js'
import { currentSeason, seasons } from './garden.js'
import { updatePhase } from './sky.js'
import { createNature, foliage } from './nature.js'
import { mountFruit } from './fruit.js'
import { treeView } from './tree-space.js'

let season = currentSeason()
// Botanical plate. Seeded curves and leaf positions keep the silhouette consistent.
const canvas = document.querySelector('.art > canvas')
const ctx = canvas.getContext('2d')
ctx.scale(2, 2)
const { PI, cos, sin } = Math
let seed = 74
function random() {
  seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
  return seed / 4294967296
}
const between = (a, b) => a + (b - a) * random()
const pick = (list) => list[Math.floor(random() * list.length)]
const ink = '#0d1512'
const mint = '#7fecad'
const sky = document.querySelector('.sky')
const s = sky.querySelector('canvas').getContext('2d')
s.scale(2, 2)
function line(x, y, u, v, color, width = 0.6, pen = s) {
  pen.beginPath()
  pen.moveTo(x, y)
  pen.lineTo(u, v)
  pen.lineWidth = width
  pen.strokeStyle = color
  pen.stroke()
}
function disc(x, y, r, color, pen = s) {
  pen.fillStyle = color
  pen.beginPath()
  pen.arc(x, y, r, 0, PI * 2)
  pen.fill()
}
function star(x, y, r) {
  const node = document.createElement('span')
  node.className = r < 3 ? 'spark' : 'star'
  node.style.left = (x / 720) * 100 + '%'
  node.style.top = (y / 600) * 100 + '%'
  node.style.width = ((r * 4) / 720) * 100 + '%'
  // Derive independent phases without changing the tree's random sequence.
  node.style.animationDuration = 2.3 + ((x * 3 + y) % 31) / 10 + 's'
  node.style.animationDelay = -(x + y * 2) / 37 + 's'
  sky.append(node)
}

// Ink arcs leave a fine, uneven edge and lift off the paper at either end.
function penArc(ctx, radius, start, span, weight, color) {
  const n = Math.ceil(radius * span / 3)
  const phase = between(0, 2 * PI)
  ctx.beginPath()
  for (const side of [1, -1]) {
    for (let j = 0; j <= n; j++) {
      const t = side === 1 ? j / n : 1 - j / n
      const a = start + span * t
      const drift = 1.25 * sin(5 * a + phase) + 0.42 * sin(17 * a - phase)
      const pressure = weight * sin(PI * t) ** 0.55 * between(0.35, 0.65)
      const r = radius + drift + side * pressure
      ctx.lineTo(r * cos(a), r * sin(a))
    }
  }
  ctx.fillStyle = color
  ctx.fill()
}

// Thin, broken circles with enough landmarks to see the opposite rotations.
function drawDial(selector, radius, divisions, outer) {
  const ctx = sky.querySelector(selector).getContext('2d')
  ctx.translate(ctx.canvas.width / 2, ctx.canvas.height / 2)
  ctx.scale(2, 2)
  const step = (2 * PI) / divisions
  for (let i = 0; i < divisions; i++) {
    const a = i * step
    penArc(ctx, radius, a + 0.02, step - 0.04, outer ? 1.3 : 1, outer ? '#91dbafa8' : '#8cd9ab86')
    if (outer) {
      const tip = radius + (i % 3 === 0 ? 9 : 5)
      line(radius * cos(a), radius * sin(a), tip * cos(a), tip * sin(a), '#a3dfbcb8', 1, ctx)
    } else {
      disc(radius * cos(a), radius * sin(a), 2, '#a6e6c3ca', ctx)
    }
  }
}

function firmament() {
  const glow = s.createRadialGradient(374, 245, 20, 374, 245, 245)
  glow.addColorStop(0, '#22875880')
  glow.addColorStop(1, '#21a67500')
  disc(374, 245, 268, glow)
  drawDial('.gear', 218, 12, true)
  drawDial('.gear-inner', 170, 5, false)
  line(360, 23, 360, 569, '#77d5a744')
  line(27, 277, 693, 277, '#77d5a744')
  // Keep the original stars, roots and moon independent of the pen strokes.
  seed = 438968291
  for (let j = 0; j < 560; j++) {
    const a = between(0, PI * 2),
      r = between(100, 320)
    const x = 360 + r * cos(a),
      y = 277 + 0.78 * r * sin(a)
    if (j % 12 === 0 && r > 165) star(x, y, 2)
    disc(x, y, between(0.25, 1.25), pick(['#b2efc999', '#baf9ec66', '#65dc9977']))
  }
  for (const [x, y, r] of [
    [360, 39, 9],
    [120, 277, 6],
    [600, 277, 6],
    [190, 111, 7],
    [530, 108, 4],
    [635, 212, 4],
    [98, 343, 4],
    [551, 436, 8],
    [360, 543, 5],
    [265, 55, 3],
    [72, 226, 3],
    [630, 375, 3],
    [458, 66, 3],
    [170, 420, 6],
  ]) {
    disc(x, y, r * 0.7, ink)
    star(x, y, r)
  }
  for (let j = 0; j < 98; j++) {
    const x = 360 + between(-1, 1) * between(40, 270),
      y = 424 + between(-1, 1) * between(3, 21)
    line(x, y, x + between(1, 54), y, '#82cbad77', between(0.3, 1))
  }
}

// Each branch is a chain of tapered sections. Store the pen strokes in time order
// and paint only new sections on each frame, including the inner grain of the bark.
const marks = []
const branches = []
const spines = []
const waterRoutes = []
function stroke(time, x, y, u, v, w, c) {
  marks.push({ time, x, y, u, v, w, c })
}
function leaf(x, y, a, len, time) {
  const color = Math.floor(random() * foliage.summer.length)
  const ex = x + len * cos(a),
    ey = y + len * sin(a)
  const bend = between(-0.25, 0.25) * len
  const width = between(0.21, 0.35) * len
  const path = new Path2D()
  path.moveTo(x, y)
  for (const d of [bend + width, bend - width]) {
    path.quadraticCurveTo(
      (x + ex) / 2 - d * sin(a),
      (y + ey) / 2 + d * cos(a),
      d === bend + width ? ex : x,
      d === bend + width ? ey : y,
    )
  }
  const vein = new Path2D()
  vein.moveTo(x, y)
  vein.lineTo(x + (ex - x) * 0.73, y + (ey - y) * 0.73)
  marks.push({ time, x, y, path, vein, color, a, len })
}
function segment(x, y, u, v, w, time, root) {
  const a = Math.atan2(v - y, u - x),
    nx = -sin(a) * w,
    ny = cos(a) * w
  const c = root ? '#629e83' : '#9bd8b6'
  if (w < 2.2) {
    stroke(time, x, y, u, v, Math.max(w, 0.55), c)
    return
  }
  // Alternate light and dark strokes along the grain.
  stroke(time, x - cos(a) * 0.55, y - sin(a) * 0.55, u, v, w, c)
  for (let j = -0.48; j < 0.51; j += Math.max(0.055, 1.7 / w)) {
    const d = j + between(-0.023, 0.023)
    const shade =
      j < -0.44 || j > 0.42
        ? '#132e22'
        : j < -0.23
          ? '#ccf3d9'
          : pick(['#102d22', '#204938', '#397359', '#0e3024'])
    stroke(time, x + nx * j, y + ny * j, u + nx * d, v + ny * d, between(0.5, 1.45), shade)
  }
}
function twig(x, y, a, len, w, depth, start, parent = null) {
  // Rigid links pivot at the fork. Thick branches have a much smaller travel limit.
  const branch = {
    x,
    y,
    points: [{ x, y, w }],
    parent,
    limit: 0.16 / (1 + w * w * 0.55),
    angle: 0,
    velocity: 0,
    rotation: 0,
    dx: 0,
    dy: 0,
  }
  branches.push(branch)
  const steps = Math.ceil(len / 5)
  let time = start
  const curve = between(-0.72, 0.72)
  for (let i = 1; i <= steps; i++) {
    const f = i / steps
    a += curve / steps + between(-0.21, 0.21)
    const u = x + (len / steps) * cos(a),
      v = y + (len / steps) * sin(a)
    time += (len / steps) * 3
    const first = marks.length
    const width = w * (1 - 0.46 * f)
    segment(x, y, u, v, width, time, false)
    branch.points.push({ x: u, y: v, w: width })
    x = u
    y = v
    if (depth < 2 && i % 2 && random() < 0.86) {
      leaf(x, y, a + pick([-1, 1]) * between(0.48, 1.3), between(7, 16), time + between(55, 390))
    }
    for (let j = first; j < marks.length; j++) marks[j].branch = branch
    if (depth > 1 && i === Math.ceil(steps * 0.52)) {
      twig(x, y, a + pick([-1, 1]) * between(0.65, 1.27), len * 0.53, w * 0.43, depth - 2, time, branch)
    }
  }
  branch.tipX = x
  branch.tipY = y
  if (depth > 0) {
    for (const side of [-1, 1])
      twig(
        x,
        y,
        a + side * between(0.2, 0.91),
        len * between(0.56, 0.82),
        w * 0.54,
        depth - 1,
        time,
        branch,
      )
  } else {
    leaf(x, y, a, between(8, 18), time + 140)
    marks[marks.length - 1].branch = branch
    if (random() < 0.26) marks.push({ time: time + 220, x, y, branch, berry: between(1.6, 3.5) })
  }
}

// Catmull-Rom interpolation keeps the main limbs continuous through their forks.
function limb(points, start, { root = false, route, depth = 0 } = {}) {
  let [x, y] = points[0],
    time = start
  const spine = [{ x, y, w: points[0][2] }]
  if (!root) spines.push({ points: spine, depth })
  for (let i = 1; i < points.length; i++) {
    const p = points[i - 2] || points[0],
      q = points[i - 1],
      r = points[i],
      z = points[i + 1] || r
    const steps = Math.ceil(Math.hypot(r[0] - q[0], r[1] - q[1]) / 3)
    for (let k = 1; k <= steps; k++) {
      const t = k / steps
      const [u, v] = [0, 1].map(
        (j) =>
          q[j] +
          0.5 *
            t *
            (r[j] -
              p[j] +
              t * (2 * p[j] - 5 * q[j] + 4 * r[j] - z[j] + t * (3 * (q[j] - r[j]) + z[j] - p[j]))),
      )
      if (route) route.push([u, v])
      time += Math.hypot(u - x, v - y) * 3
      const w = q[2] + (r[2] - q[2]) * t
      if (!root) spine.push({ x: u, y: v, w })
      segment(x, y, u, v, w, time, root)
      x = u
      y = v
    }
  }
  return time
}
// The root fan follows the slope of the trunk. Each side shoot starts at
// a point on its parent, with open space between neighbouring roots.
function plantRoots() {
  // prettier-ignore
  const paths = [
    [[344,399,15],[330,420,10],[292,426,6],[249,438,3],[208,435,1.5],[162,444,.5]],
    [[357,399,17],[390,418,11],[434,424,6],[478,438,3],[522,435,1.6],[568,442,.55]],
    [[351,408,15],[331,436,10],[303,445,7],[275,464,4],[227,470,2],[202,484,.55]],
    [[364,409,15],[395,433,10],[422,443,7],[451,464,4],[488,471,2],[526,481,.55]],
    [[354,411,12],[349,438,9],[331,458,6],[316,482,4],[293,493,2],[276,514,.5]],
    [[366,416,11],[377,443,8],[396,461,5],[412,487,3],[437,497,1.7],[451,514,.5]],
    [[364,442,7],[357,470,4],[364,494,2.4],[359,521,.55]],
    [[249,438,2],[226,452,1.3],[190,459,.45]],
    [[478,438,2],[503,452,1.2],[544,459,.45]],
    [[275,464,2.6],[260,484,1.5],[237,495,.45]],
    [[451,464,2.4],[469,484,1.6],[497,496,.45]],
    [[331,458,2.3],[304,470,1.4],[291,484,.45]],
    [[396,461,2.4],[421,471,1.4],[437,488,.45]],
    [[316,482,2],[318,501,1.3],[307,518,.45]],
    [[412,487,2],[411,505,1],[421,519,.45]],
    [[357,470,2],[342,485,1.4],[333,510,.45]],
    [[364,494,1.6],[381,504,1],[389,520,.45]],
  ]
  // Only the four outer roots have enough space for a fallen pitcher.
  paths.forEach((path, index) => {
    const [x, y] = path[0]
    const route = index < 4 ? [] : null
    limb(path, Math.hypot(x - 360, y - 414) * 3.5, { root: true, route })
    if (route) waterRoutes.push(route)
  })
  for (const mark of marks) mark.root = true
}

function plant() {
  firmament()
  plantRoots()
  limb(
    [
      [364, 442, 7],
      [359, 421, 23],
      [347, 400, 31],
      [346, 374, 27],
      [371, 330, 23],
      [367, 293, 19],
      [339, 251, 14],
      [352, 205, 10],
      [333, 162, 5],
      [307, 144, 3],
    ],
    0,
  )
  // Give the crown its own seed so changing roots never changes its silhouette.
  seed = 2099125377
  // Growth time, depth of the tip in 3D, then the centre line and widths.
  const limbs = [
    [
      182,
      -64,
      [
        [353, 369, 19],
        [318, 333, 15],
        [268, 320, 10],
        [225, 328, 6],
        [179, 313, 3],
      ],
    ],
    [
      300,
      126,
      [
        [294, 323, 9],
        [267, 301, 7],
        [255, 267, 5],
        [209, 245, 3],
      ],
    ],
    [
      350,
      -109,
      [
        [368, 310, 17],
        [323, 295, 13],
        [296, 259, 9],
        [280, 220, 7],
        [240, 205, 4],
        [214, 181, 2],
      ],
    ],
    [
      475,
      137,
      [
        [342, 257, 9],
        [311, 233, 6],
        [309, 199, 4],
        [279, 165, 2],
      ],
    ],
    [
      200,
      58,
      [
        [355, 358, 18],
        [397, 320, 15],
        [455, 312, 11],
        [494, 276, 7],
        [530, 268, 4],
        [553, 239, 3],
      ],
    ],
    [
      492,
      -81,
      [
        [447, 313, 8],
        [485, 320, 6],
        [528, 312, 4],
        [549, 318, 3],
      ],
    ],
    [
      400,
      -115,
      [
        [370, 306, 15],
        [397, 265, 11],
        [405, 228, 8],
        [444, 205, 6],
        [464, 166, 3],
      ],
    ],
    [
      565,
      132,
      [
        [403, 233, 7],
        [389, 197, 5],
        [403, 151, 3],
      ],
    ],
    [
      622,
      139,
      [
        [430, 211, 6],
        [466, 219, 5],
        [509, 200, 3],
      ],
    ],
    [
      649,
      -102,
      [
        [349, 211, 6],
        [374, 175, 4],
        [367, 143, 2],
      ],
    ],
  ]
  for (const [start, depth, points] of limbs) limb(points, start, { depth })
  for (const [x, y, a, len, w, d, time] of [
    [179, 313, 3.25, 46, 3, 3, 800],
    [225, 328, 2.6, 42, 2, 3, 675],
    [265, 321, 2, 33, 2, 2, 540],
    [209, 245, 3.7, 47, 3, 3, 700],
    [255, 267, 3.05, 55, 3, 3, 550],
    [214, 181, 3.65, 41, 2, 3, 880],
    [240, 205, 4.45, 47, 3, 3, 795],
    [296, 259, 3.8, 31, 2, 2, 642],
    [279, 165, 4.28, 38, 2, 3, 870],
    [307, 144, 4.25, 45, 3, 3, 903],
    [333, 162, 4.75, 35, 2, 3, 835],
    [367, 143, 4.7, 40, 2, 3, 880],
    [403, 151, 5.1, 42, 3, 3, 865],
    [464, 166, 5.55, 48, 3, 3, 919],
    [444, 205, 4.6, 33, 2, 2, 802],
    [509, 200, 5.78, 46, 3, 3, 884],
    [553, 239, 5.87, 49, 3, 3, 958],
    [530, 268, 6.5, 48, 3, 3, 862],
    [494, 276, 5.18, 37, 3, 3, 728],
    [549, 318, 6.21, 40, 3, 3, 830],
    [486, 320, 0.58, 45, 3, 3, 630],
    [454, 312, 1.12, 32, 2, 2, 541],
    [397, 265, 5.87, 36, 2, 2, 564],
    [368, 246, 4.77, 27, 1.6, 2, 620],
  ])
    twig(x, y, a, len, w, d, time)
  marks.sort((a, b) => a.time - b.time)
}
// Test the full pointer stroke, so a fast pass still catches the twigs between frames.
function brush(from, to) {
  const vx = to.x - from.x
  const vy = to.y - from.y
  const distance = Math.hypot(vx, vy)
  if (distance < 0.1) return
  const ux = vx / distance
  const uy = vy / distance
  for (const b of branches) {
    const path = view.active ? b.points : null
    const tip = path?.at(-1)
    const tipX = tip?.px ?? b.tipX
    const tipY = tip?.py ?? b.tipY
    const x = tipX - from.x
    const y = tipY - from.y
    const along = Math.max(0, Math.min(distance, x * ux + y * uy))
    const r2 = (x - along * ux) ** 2 + (y - along * uy) ** 2
    if (r2 >= 64 * 64) continue
    const reach = 1 - r2 / (64 * 64)
    const armX = tipX - (path?.[0].px ?? b.x)
    const armY = tipY - (path?.[0].py ?? b.y)
    const torque = (armX * uy - armY * ux) / Math.max(1, Math.hypot(armX, armY))
    const kick = torque * reach * reach * Math.min(distance, 40) * 2.4
    b.velocity = Math.max(-55, Math.min(55, b.velocity + kick))
  }
}

function settleBranches(dt) {
  // Closed-form critically damped spring: a short, firm return without bouncing.
  const rate = 21
  const decay = Math.exp(-rate * dt)
  for (const b of branches) {
    const speed = b.velocity + rate * b.angle
    b.angle = (b.angle + speed * dt) * decay
    b.velocity = (b.velocity - rate * speed * dt) * decay
    if (Math.abs(b.angle) + Math.abs(b.velocity) < 0.001) b.angle = b.velocity = 0
    const parent = b.parent
    const turn = parent ? parent.rotation : 0
    b.rotation = turn + b.limit * Math.tanh(b.angle)
    if (parent) {
      const x = b.x - parent.x
      const y = b.y - parent.y
      b.dx = parent.dx + (cos(turn) - 1) * x - sin(turn) * y
      b.dy = parent.dy + sin(turn) * x + (cos(turn) - 1) * y
    }
  }
}

// Each joint samples the same wind field as its neighbours. The trunk bends
// less than the crown, and a gust reaches the right side a little later.
function paintMark(m, t, strength) {
  const { x, y } = m
  let dx = 0,
    dy = 0,
    flutter = 0
  if (strength && !m.root) {
    const height = Math.max(0, (412 - y) / 360)
    const edge = (x - 360) / 280
    const phase = t * 1.25 - edge * 0.7 - height * 0.5
    const gust = sin(phase) + 0.32 * sin(2.4 * phase + y * 0.018)
    const bend = strength * (height * height + edge * edge * 0.45)
    dx = bend * (10 * gust + 1.6 * sin(3 * t - x * 0.04))
    dy = bend * edge * (6 * gust + 2 * sin(t * 2.7 + y * 0.05))
    if (m.path) flutter = strength * (0.12 * gust + 0.09 * sin(5 * t + x * 0.15 + y * 0.07))
  }
  const b = m.branch
  const moved = b && (b.rotation || b.dx || b.dy)
  if (moved) {
    ctx.save()
    ctx.translate(b.x + b.dx, b.y + b.dy)
    ctx.rotate(b.rotation)
    ctx.translate(-b.x, -b.y)
    if (m.path) flutter += b.limit * Math.tanh(b.angle)
  }
  if (m.path) {
    // Keep flowers, flying leaves and PR links on their original moving joints.
    m.px = x + dx
    m.py = y + dy
    if (moved) {
      const u = m.px - b.x,
        v = m.py - b.y
      m.px = b.x + b.dx + cos(b.rotation) * u - sin(b.rotation) * v
      m.py = b.y + b.dy + sin(b.rotation) * u + cos(b.rotation) * v
    }
    ctx.save()
    ctx.translate(x + dx, y + dy)
    ctx.rotate(flutter)
    ctx.translate(-x, -y)
    ctx.fillStyle = foliage[season][m.color]
    ctx.fill(m.path)
    ctx.strokeStyle = '#103429'
    ctx.lineWidth = 0.55
    ctx.stroke(m.vein)
    if (season === 'summer' && m.color < 2) {
      ctx.translate(x, y)
      ctx.rotate(0.85)
      ctx.scale(0.78, 0.78)
      ctx.translate(-x, -y)
      ctx.fill(m.path)
      ctx.stroke(m.vein)
    }
    ctx.restore()
  } else if (m.berry) {
    disc(x + dx, y + dy, m.berry, mint, ctx)
  } else {
    line(x + dx, y + dy, m.u + dx, m.v + dy, m.c, m.w, ctx)
  }
  if (moved) ctx.restore()
}

plant()
const drawMoon = prepareMoon()
const art = document.querySelector('.art')
const page = document.documentElement
const growthDuration = marks[marks.length - 1].time / 0.82
const crown = marks.filter((m) => !m.root)
const leaves = crown.filter((m) => m.path)
const view = treeView(art, ctx, spines, branches, leaves)
const moonButton = art.querySelector('.moon-touch')
const waterButton = art.querySelector('.water-touch')
let fruit, nature, phaseLabel, seasonOverride, calendarHour
let waterAt = -Infinity
let floweringAt = Infinity
function refreshCalendar() {
  calendarHour = Math.floor(Date.now() / 3600000)
  season = seasonOverride || currentSeason()
  art.dataset.season = season
  const zh = page.lang === 'zh-CN'
  phaseLabel = updatePhase(art, moonButton, zh)
  waterButton.title = zh ? '浇水，让树开花' : 'Water the tree to grow a flower'
  waterButton.setAttribute('aria-label', waterButton.title)
}
refreshCalendar()
new MutationObserver(() => {
  refreshCalendar()
  view.localize()
  fruit?.localize()
}).observe(page, { attributes: true, attributeFilter: ['lang'] })

const roots = document.createElement('canvas')
roots.width = canvas.width
roots.height = canvas.height
for (const m of marks) if (m.root) paintMark(m, 0, 0)
roots.getContext('2d').drawImage(canvas, 0, 0)
ctx.clearRect(0, 0, 720, 600)
let elapsed = 0
let arrivedAt
let drawPitcher
let nextMark = 0
let last = 0
let frameId

const glints = art.querySelector('.glints')
let pointer = null
let lastGlint = -Infinity

// Leave a short-lived sparkle at the point of movement, not on the cursor.
function sparkle(x, y) {
  const now = performance.now()
  if (now - lastGlint < 160 || glints.childElementCount >= 3) return
  lastGlint = now
  const angle = Math.random() * PI * 2
  const radius = 10 + Math.random() * 16
  const star = document.createElement('span')
  star.className = 'star'
  star.style.left = x + cos(angle) * radius + 'px'
  star.style.top = y + sin(angle) * radius + 'px'
  star.style.width = 14 + Math.random() * 10 + 'px'
  star.onanimationend = () => star.remove()
  glints.append(star)
}

function releasePointer() {
  pointer = null
  lastGlint = -Infinity
}
art.addEventListener('pointermove', (event) => {
  if (event.pointerType === 'touch' || view.dragging || event.target.closest('.tree-view')) {
    releasePointer()
    return
  }
  const bounds = canvas.getBoundingClientRect()
  const x = event.clientX - bounds.left
  const y = event.clientY - bounds.top
  const point = { x: (x * 720) / bounds.width, y: (y * 600) / bounds.height }
  if (pointer && pointer.x === point.x && pointer.y === point.y) return
  sparkle(x, y)
  if (pointer && nextMark === marks.length) {
    brush(pointer, point)
    nature?.brush(point, pointer)
  }
  pointer = point
})
art.addEventListener('pointerleave', releasePointer)
art.addEventListener('pointercancel', releasePointer)
window.addEventListener('blur', releasePointer)

function paintTree(age) {
  if (nextMark < marks.length) {
    while (nextMark < marks.length && marks[nextMark].time / 0.82 <= age) {
      paintMark(marks[nextMark++], 0, 0)
    }
    return
  }
  const t = Math.max(0, age - growthDuration) / 1000
  const strength = Math.min(1, t / 1.5)
  ctx.clearRect(0, 0, 720, 600)
  ctx.drawImage(roots, 0, 0, 720, 600)
  if (view.active) return view.draw(t, season)
  for (const mark of crown) paintMark(mark, t, strength)
}

// Layout offsets ignore transforms, including a docking animation in progress.
function centerTree() {
  const width = page.clientWidth
  const height = window.innerHeight
  const scale = Math.min(width, height * .96, 880) / art.offsetWidth
  const x = width / 2 - art.offsetLeft - art.offsetWidth / 2
  const y = height * .46 - art.offsetTop - art.offsetHeight / 2
  art.style.setProperty('--center', `translate(${x}px, ${y}px) scale(${scale})`)
}

function enterHome() {
  window.removeEventListener('resize', centerTree)
  page.classList.remove('opening', 'arriving')
  art.style.removeProperty('--center')
  arrivedAt = elapsed
  nature = createNature(art, leaves)
  moonButton.hidden = false
  drawPitcher = preparePitcher()
  drawPitcher(0)
  resumeGarden()
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      sky.classList.toggle('paused', !entry.isIntersecting)
      updateMotion()
    }).observe(sky)
  }
}

function interact(action) {
  if (!nature) return
  nature.dismissChart()
  fruit?.hide()
  if (action === 'clear') return
  if (seasons.includes(action) || action === 'auto') {
    seasonOverride = action === 'auto' ? null : action
    refreshCalendar()
  } else if (action === 'water') {
    waterAt = Math.max(elapsed, arrivedAt + 1540)
    floweringAt = waterAt + 1400
  } else if (action === 'fruit') {
    fruit ??= mountFruit(art, leaves, data)
    fruit.highlight()
  } else {
    nature.trigger(action)
  }
}
waterButton.onclick = () => interact('water')
moonButton.onclick = () => interact('aquarius')
art.addEventListener('garden', (e) => interact(e.detail))

function tick(now) {
  if (now - last >= 1000 / 32) {
    settleBranches((now - last) / 1000)
    elapsed += now - last
    last = now
    if (calendarHour !== Math.floor(Date.now() / 3600000)) refreshCalendar()
    drawMoon(elapsed)
    paintTree(elapsed)
    if (drawPitcher) {
      const t = (elapsed - arrivedAt) / 1000
      drawPitcher(t, (elapsed - waterAt) / 1000)
      if (elapsed >= floweringAt) {
        nature.trigger('bloom')
        floweringAt = Infinity
      }
      fruit?.draw()
      nature.draw(t, season, page.dataset.theme === 'light', pointer, phaseLabel, page.lang === 'zh-CN')
    } else if (elapsed >= growthDuration + 180 && !page.classList.contains('arriving')) {
      page.classList.add('arriving')
      const dock = art.getAnimations?.().find((animation) => animation.animationName === 'dock')
      if (dock) dock.finished.then(enterHome, enterHome)
      else enterHome()
    }
  }
  frameId = requestAnimationFrame(tick)
}

function updateMotion() {
  cancelAnimationFrame(frameId)
  releasePointer()
  if (document.hidden || sky.classList.contains('paused')) return
  last = performance.now()
  frameId = requestAnimationFrame(tick)
}

document.addEventListener('visibilitychange', updateMotion)
if (page.classList.contains('opening')) {
  page.classList.remove('pending')
  centerTree()
  window.addEventListener('resize', centerTree)
} else {
  elapsed = growthDuration
  paintTree(elapsed)
  enterHome()
}
updateMotion()

// A landing is defined by the point where water reaches an actual root.
// Mirror the local scene on the left so the mouth always points inward.
function preparePitcher() {
  const scene = document.querySelector('.watering')
  const jug = scene.querySelector('.pitcher')
  const shadow = scene.querySelector('.jug-shadow')
  const pour = scene.querySelector('.pour')
  const streams = pour.querySelectorAll('path')
  const ripple = pour.querySelector('.ripple')
  const pulse = document.querySelector('.root-water')
  const spray = pour.querySelector('.droplets')
  const drops = Array.from({ length: 7 }, (_, i) => {
    const drop = document.createElementNS(spray.namespaceURI, 'ellipse')
    drop.setAttribute('rx', i >= 3 ? 0.95 : 1.25)
    drop.setAttribute('ry', 1.25)
    spray.append(drop)
    return drop
  })
  const clamp = (x) => Math.max(0, Math.min(1, x))
  const ease = (x) => 0.5 - 0.5 * cos(PI * clamp(x))
  const landings = waterRoutes.flatMap((route) =>
    route.map(([x, y], index) => ({ x, y, route, index })).filter(({ x }) => Math.abs(x - 360) > 112),
  )
  const { x, y, route, index } = landings[Math.floor(Math.random() * landings.length)]
  const height = y + 85
  scene.setAttribute('transform', `translate(${x} ${y}) scale(${Math.sign(x - 360)} 1)`)
  pulse.setAttribute(
    'd',
    'M' +
      route
        .slice(0, index + 1)
        .reverse()
        .join(' L'),
  )
  scene.setAttribute('visibility', 'visible')

  const touchdown = 0.77
  const settled = 1.54

  waterButton.style.left = ((x + Math.sign(x - 360) * 68) / 720) * 100 + '%'
  waterButton.style.top = ((y - 30) / 600) * 100 + '%'
  let lastMouth
  return (seconds, watering = Infinity) => {
    const boost = watering >= 0 && watering < 2.6 ? sin((PI * watering) / 2.6) ** 2 : 0
    if (seconds >= settled && waterButton.hidden) waterButton.hidden = false
    // Land on the foot, tip over the belly, then rock back on the handle.
    const fall = clamp(seconds / touchdown)
    const roll = clamp((seconds - touchdown) / (settled - touchdown))
    const turn =
      12 +
      13 * fall +
      98 * ease(roll / 0.46) -
      31 * ease((roll - 0.46) / 0.24) +
      14 * ease((roll - 0.7) / 0.18) -
      4 * ease((roll - 0.88) / 0.12) +
      12 * boost
    const angle = (turn * PI) / 180
    const hop = clamp(roll / 0.24)
    const lift = height * (1 - fall * fall) + 7 * 4 * hop * (1 - hop)

    // Project the contact points around the bottle centre (0, 38) onto the
    // ground normal so the silhouette stays above the soil as it rolls.
    const contact =
      0.9 *
      Math.max(
        12 * sin(angle) + 38 * cos(angle),
        25 * sin(angle) + 4 * cos(angle),
        // Follow the arc of the handle as it rolls from its side to its tip.
        30.8 * sin(angle) - 18 * cos(angle),
        31.8 * sin(angle) - 24 * cos(angle),
        30.8 * sin(angle) - 29 * cos(angle),
        15 * sin(angle) - 38 * cos(angle),
      )
    const centre =
      seconds >= settled ? 35 + 34.2 * sin(angle) : 35 + 34.2 * sin((102 * PI) / 180) + 0.48 * (102 - turn)
    // Pivot around the lip and keep the stream and droplets attached as it tips.
    const mouth = -contact - 34.2 * cos(angle)
    if (seconds >= settled && mouth !== lastMouth) {
      lastMouth = mouth
      streams[0].setAttribute('d', `M35 ${mouth}Q15 ${mouth} 0 0`)
      streams[1].setAttribute(
        'd',
        `M35 ${mouth + 1}Q18 ${mouth + 1} 3 0M34 ${mouth - 2}Q18 ${mouth - 1} 7 -10`,
      )
    }
    jug.setAttribute(
      'transform',
      `translate(${centre} ${-contact - lift}) rotate(${-turn}) scale(.9) translate(0 -38)`,
    )
    shadow.setAttribute('cx', centre)
    shadow.setAttribute('rx', 20 + 20 * sin(angle))
    shadow.setAttribute('opacity', 0.8 * Math.exp(-lift / 36))

    const t = seconds - settled
    const front = clamp(t / 0.48)
    const flow = ease(t / 1.2)
    pour.setAttribute('opacity', ease(t / 0.36))
    for (const path of streams) path.setAttribute('stroke-dasharray', `${front} 1`)
    streams[0].setAttribute('stroke-width', 1 + flow * (1.9 + 0.45 * sin(3 * t)) + boost * 3.4)
    const wet = Math.max(0, t - 0.48)
    const wave = (wet / 1.6) % 1
    ripple.setAttribute('rx', 3 + 15 * wave)
    ripple.setAttribute('opacity', 0.75 * sin(PI * wave))
    const travel = watering >= 0 && watering < 2.6 ? (watering / 1.3) % 1 : (wet / 3.5) % 1
    pulse.setAttribute('stroke-width', 2.3 + boost * 3)
    pulse.setAttribute('stroke-dashoffset', 0.17 - travel * 1.17)
    pulse.setAttribute('opacity', (0.82 + 0.18 * boost) * sin(PI * travel))

    drops.forEach((dot, i) => {
      const splash = i >= 3
      const p = ((splash ? wet : Math.max(0, t)) / 0.65 + i * 0.37) % 1
      const side = i % 2 ? 1 : -1
      const dx = splash ? side * (7 + i) * p : 35 - 40 * p + 5 * p * p
      const dy = splash ? -(22 + 2 * i) * p * (1 - p) : mouth * (1 - p * p)
      dot.setAttribute('cx', dx)
      dot.setAttribute('cy', dy)
      dot.setAttribute('opacity', sin(PI * p) * (splash ? ease(wet / 0.32) : flow))
    })
  }
}

// Map a wraparound surface to the visible hemisphere. Only longitude changes
// with time, so the pole positions and illumination stay fixed.
function prepareMoon() {
  const orbit = sky.querySelector('.moon')
  const moon = orbit.querySelector('canvas').getContext('2d')
  const size = moon.canvas.width
  const radius = size / 2
  const period = 48000
  const width = 1536
  const texture = document.createElement('canvas')
  texture.width = width
  texture.height = size
  const pen = texture.getContext('2d')
  const light = pen.createLinearGradient(0, 0, 0, size)
  light.addColorStop(0, '#8ae5be')
  light.addColorStop(0.48, '#37a57b')
  light.addColorStop(1, '#13563b')
  pen.fillStyle = light
  pen.fillRect(0, 0, width, size)

  // Soft patches make the motion legible behind the branches.
  for (let j = 0; j < 115; j++) {
    const r = between(7, 65)
    const x = between(r, width - r)
    const y = between(0, size)
    const tint = pen.createRadialGradient(x, y, 0, x, y, r)
    tint.addColorStop(0, pick(['#053d3280', '#bdffde55']))
    tint.addColorStop(1, '#30634a00')
    disc(x, y, r, tint, pen)
  }
  for (let j = 0; j < 61000; j++) {
    disc(between(0, width), between(0, size), between(0.4, 2.2), pick(['#002d1940', '#dcffe83b']), pen)
  }
  for (let y = 8; y < size; y += 6) line(0, y, width, y, '#08382270', (y + 8) / 145, pen)

  const source = new Uint32Array(pen.getImageData(0, 0, width, size).data.buffer)
  const image = moon.createImageData(size, size)
  const pixels = new Uint32Array(image.data.buffer)
  const longitude = new Uint16Array(pixels.length)
  for (let y = 0; y < size; y++) {
    const span = Math.sqrt(radius ** 2 - (y + 0.5 - radius) ** 2)
    for (let x = 0; x < size; x++) {
      const angle = Math.asin(Math.max(-1, Math.min(1, (x + 0.5 - radius) / span)))
      longitude[y * size + x] = Math.round(width * (0.5 + angle / (2 * PI)))
    }
  }

  function draw(offset) {
    for (let y = 0; y < size; y++) {
      const end = (y + 1) * size
      for (let i = y * size; i < end; i++) {
        // Sampling farther west moves visible features from left to right.
        pixels[i] = source[y * width + ((longitude[i] - offset + width) % width)]
      }
    }
    moon.putImageData(image, 0, 0)
  }

  draw(0)
  return (elapsed) => {
    // Move the disc and halo together while the surface turns independently.
    const phase = (elapsed * 2 * PI) / 20000
    moonButton.style.transform =
      orbit.style.transform = `translate(${3.25 * sin(phase)}%, ${-4.25 * sin(2 * phase)}%)`
    draw(Math.floor(((elapsed % period) * width) / period))
  }
}
