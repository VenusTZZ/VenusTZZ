// Botanical plate. All curves and leaf positions are seeded so replay follows the same tree.
const canvas = document.querySelector('canvas')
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
const paper = '#d7f4e6'
const mint = '#7fecad'
const sky = document.createElement('canvas')
sky.width = canvas.width
sky.height = canvas.height
const s = sky.getContext('2d')
s.scale(2, 2)
function line(x, y, u, v, color, width = 0.6) {
  s.beginPath()
  s.moveTo(x, y)
  s.lineTo(u, v)
  s.lineWidth = width
  s.strokeStyle = color
  s.stroke()
}
function disc(x, y, r, color) {
  s.fillStyle = color
  s.beginPath()
  s.arc(x, y, r, 0, PI * 2)
  s.fill()
}
function star(x, y, r, color) {
  s.fillStyle = color
  s.beginPath()
  for (let i = 0; i < 8; i++) {
    const a = (i * PI) / 4,
      len = i % 2 ? r * 0.21 : r
    s.lineTo(x + cos(a) * len, y + sin(a) * len * 1.32)
  }
  s.fill()
}
function firmament() {
  const glow = s.createRadialGradient(374, 245, 20, 374, 245, 268)
  glow.addColorStop(0, '#22875880')
  glow.addColorStop(1, '#21a67500')
  disc(374, 245, 268, glow)
  for (const r of [167, 184, 208, 212, 240]) {
    s.beginPath()
    s.setLineDash(r === 240 || r === 184 ? [2, 5] : [])
    s.arc(360, 277, r, 0, PI * 2)
    s.strokeStyle = r === 208 ? '#77d5a799' : '#82cba95f'
    s.lineWidth = 0.75
    s.stroke()
  }
  s.setLineDash([])
  line(360, 23, 360, 569, '#77d5a766')
  line(27, 277, 693, 277, '#77d5a766')
  for (let j = 0; j < 188; j++) {
    const a = (j * PI) / 94,
      r = between(216, 224) + (j % 4 ? 0 : between(7, 37))
    line(360 + cos(a) * 214, 277 + sin(a) * 214, 360 + cos(a) * r, 277 + sin(a) * r, '#89dcbb5c')
  }
  for (let j = 0; j < 560; j++) {
    const a = between(0, PI * 2),
      r = between(100, 320)
    const x = 360 + r * cos(a),
      y = 277 + 0.78 * r * sin(a)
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
    star(x, y, r, paper)
  }
  // A stippled, cross-lined sun behind the branches.
  const sun = s.createLinearGradient(0, 96, 0, 342)
  sun.addColorStop(0, '#8ae5be')
  sun.addColorStop(0.48, '#37a57b')
  sun.addColorStop(1, '#13563b')
  s.save()
  disc(386, 223, 119, sun)
  s.clip()
  for (let j = 0; j < 19000; j++) {
    disc(between(267, 505), between(104, 342), between(0.2, 1.1), pick(['#002d1940', '#dcffe83b']))
  }
  for (let y = 108; y < 345; y += 3) line(264, y, 507, y, '#08382270', (y - 100) / 145)
  s.restore()
  for (let j = 0; j < 98; j++) {
    const x = 360 + between(-1, 1) * between(40, 270),
      y = 424 + between(-1, 1) * between(3, 21)
    line(x, y, x + between(1, 54), y, '#82cbad77', between(0.3, 1))
  }
}

// Each branch is a chain of tapered sections. Store the pen strokes in time order
// and paint only new sections on each frame, including the inner grain of the bark.
const marks = []
function stroke(time, x, y, u, v, w, c) {
  marks.push({ time, x, y, u, v, w, c })
}
function leaf(x, y, a, len, time) {
  const color = pick(['#51b889', '#7fecad', '#6ccea3', '#b0ebc0', '#c0ebd7', '#99dcb5', '#439e79'])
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
  marks.push({ time, path, color })
  stroke(time, x, y, x + (ex - x) * 0.73, y + (ey - y) * 0.73, 0.55, '#103429')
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
function twig(x, y, a, len, w, depth, start, root = false) {
  const steps = Math.ceil(len / 5)
  let time = start
  const curve = between(-0.72, 0.72)
  for (let i = 1; i <= steps; i++) {
    const f = i / steps
    a += curve / steps + between(-0.21, 0.21)
    if (root) a += cos(a) * 0.035
    const u = x + (len / steps) * cos(a),
      v = y + (len / steps) * sin(a) * (root ? 0.55 : 1)
    time += (len / steps) * 3
    segment(x, y, u, v, w * (1 - 0.46 * f), time, root)
    x = u
    y = v
    if (!root && depth < 2 && i % 2 && random() < 0.86) {
      leaf(x, y, a + pick([-1, 1]) * between(0.48, 1.3), between(7, 16), time + between(55, 390))
    }
    if (depth > 1 && i === Math.ceil(steps * 0.52)) {
      twig(x, y, a + pick([-1, 1]) * between(0.65, 1.27), len * 0.53, w * 0.43, depth - 2, time, root)
    }
  }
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
        root,
      )
  } else if (!root) {
    leaf(x, y, a, between(8, 18), time + 140)
    if (random() < 0.26) marks.push({ time: time + 220, x, y, berry: between(1.6, 3.5) })
  }
}

// Catmull-Rom interpolation keeps the main limbs continuous through their forks.
function limb(points, start, root = false) {
  let [x, y] = points[0],
    time = start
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
      time += Math.hypot(u - x, v - y) * 3
      segment(x, y, u, v, q[2] + (r[2] - q[2]) * t, time, root)
      x = u
      y = v
    }
  }
  return time
}
function plant() {
  firmament()
  for (const side of [-1, 1]) {
    for (let j = 0; j < 11; j++) {
      const a = between(0.08, 1.38)
      twig(
        360 + side * between(0, 13),
        418,
        side === 1 ? a : PI - a,
        between(40, 87),
        between(3, 11),
        3,
        0,
        true,
      )
    }
  }
  limb(
    [
      [360, 421, 44],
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
  const limbs = [
    [
      182,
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
      [
        [294, 323, 9],
        [267, 301, 7],
        [255, 267, 5],
        [209, 245, 3],
      ],
    ],
    [
      350,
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
      [
        [342, 257, 9],
        [311, 233, 6],
        [309, 199, 4],
        [279, 165, 2],
      ],
    ],
    [
      200,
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
      [
        [447, 313, 8],
        [485, 320, 6],
        [528, 312, 4],
        [549, 318, 3],
      ],
    ],
    [
      400,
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
      [
        [403, 233, 7],
        [389, 197, 5],
        [403, 151, 3],
      ],
    ],
    [
      622,
      [
        [430, 211, 6],
        [466, 219, 5],
        [509, 200, 3],
      ],
    ],
    [
      649,
      [
        [349, 211, 6],
        [374, 175, 4],
        [367, 143, 2],
      ],
    ],
  ]
  for (const [start, points] of limbs) limb(points, start)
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
let frame
function replay() {
  cancelAnimationFrame(frame)
  ctx.drawImage(sky, 0, 0, 720, 600)
  const start = performance.now(),
    reduce = matchMedia('(prefers-reduced-motion: reduce)').matches
  let i = 0
  function paint(now) {
    const time = reduce ? Infinity : (now - start) * 0.82
    while (i < marks.length && marks[i].time <= time) {
      const m = marks[i++]
      if (m.path) {
        ctx.fillStyle = m.color
        ctx.fill(m.path)
      } else if (m.berry) {
        ctx.beginPath()
        ctx.arc(m.x, m.y, m.berry, 0, PI * 2)
        ctx.fillStyle = mint
        ctx.fill()
      } else {
        ctx.beginPath()
        ctx.moveTo(m.x, m.y)
        ctx.lineTo(m.u, m.v)
        ctx.strokeStyle = m.c
        ctx.lineWidth = m.w
        ctx.stroke()
      }
    }
    if (i < marks.length) frame = requestAnimationFrame(paint)
  }
  frame = requestAnimationFrame(paint)
}
ctx.lineCap = 'butt'
plant()
document.querySelector('#replay').onclick = () => {
  ctx.clearRect(0, 0, 720, 600)
  replay()
}
replay()
