// Match a complete command, never a phrase inside a technical question.
export const effectCommands = [
  {
    match: /^mega[-_ ]?cook(?:ing)?$/,
    name: 'cook',
    title: 'Mega cooking',
    hint: ['Steam', '热气升腾'],
    en: 'One kernel, extra crispy.',
    zh: '一份现炒 kernel，锅气拉满。',
  },
  {
    match: /^swarm[-_ ]?it$/,
    name: 'swarm',
    title: 'Swarm it',
    hint: ['Cursors', '光标集结'],
    en: 'Eight cursors. One line of code.',
    zh: '八个光标，抢着改同一行代码。',
  },
  {
    match: /^zerg[-_ ]?it$/,
    name: 'zerg',
    title: 'Zerg it',
    hint: ['Bug rush', '虫群出动'],
    en: 'Found the bugs. They brought friends.',
    zh: '找到 bug 了。它还带了一群朋友。',
  },
  {
    match: /^melt[-_ ]?tokens?$/,
    name: 'melt',
    title: 'Melt token',
    hint: ['Melting text', '文字融化'],
    en: 'Nothing left but a puddle. Zero tokens spent.',
    zh: '化成了一滩薄荷糖浆。实际消耗 0 token。',
  },
]

export function commandFor(raw, shortcut = false) {
  const text = raw.normalize('NFKC').trim().toLowerCase()
  // The global "/" shortcut already consumed the first slash.
  if (!shortcut && !text.startsWith('/')) return
  const key = text.replace(/^\/\s*/, '').replace(/\s+/g, ' ')
  return effectCommands.find(({ match }) => match.test(key))
}

const { sin, cos, PI } = Math
const clamp = (x) => Math.min(1, Math.max(0, x))
const cursors = ['#86faba', '#ffc974', '#e8a2fc', '#81dcff', '#ff987a', '#aeb2ff', '#ffe694', '#81eadb']

function oval(ctx, x, y, rx, ry, color) {
  ctx.fillStyle = color
  ctx.beginPath()
  ctx.ellipse(x, y, rx, ry, 0, 0, 2 * PI)
  ctx.fill()
}

function cook(ctx, w, t, light) {
  // Filaments of steam widen and fade as they rise from the hot letters.
  const steam = ctx.createLinearGradient(0, -8, 0, -70)
  steam.addColorStop(0, '#ff872d00')
  steam.addColorStop(0.28, light ? '#c65d26' : '#ffbf87')
  steam.addColorStop(0.62, light ? '#945342' : '#ffebde')
  steam.addColorStop(1, '#ffffff00')
  ctx.strokeStyle = steam
  for (let i = 0; i < 5; i++) {
    const x = w * ((i + 0.5) / 5 - 0.5)
    const phase = i * 4.3 - t * 3
    for (const width of [7, 2]) {
      ctx.beginPath()
      for (let y = 0; y <= 62; y += 2) {
        const drift = sin(y * 0.15 + phase) + 0.43 * sin(y * 0.21 - t * 2)
        ctx.lineTo(x + (1 + y / 9) * drift, -8 - y)
      }
      ctx.globalAlpha = (0.62 + 0.34 * sin(phase)) / width
      ctx.lineWidth = width
      ctx.stroke()
    }
  }
  for (let i = 0; i < 24; i++) {
    const p = (t * (0.7 + 0.13 * (i % 4)) + i * 0.37) % 1
    const x = w * (i / 23 - 0.5) + 6 * sin(i + p * 7)
    ctx.globalAlpha = sin(PI * p)
    oval(ctx, x, 6 - (30 + (i % 5) * 8) * p, 1.2, 2, i % 3 ? '#ff782d' : '#ffc340')
  }
}

function melt(ctx, drops, t, light) {
  const ink = light ? '#128573' : '#70f7ca'
  for (const [i, drop] of drops.entries()) {
    const p = (t * (0.5 + 0.05 * (i % 4)) + i * 0.618) % 1
    const stretch = clamp(p / 0.56)
    const fall = clamp((p - 0.56) / 0.32)
    const length = (12 + (i % 3) * 7) * stretch ** 1.35
    const tail = length * clamp(1 - fall * 6)
    const r = Math.min(1, p * 7) * 3.6
    ctx.save()
    ctx.translate(drop.x, drop.y)
    ctx.fillStyle = ink
    ctx.beginPath()
    ctx.moveTo(-5, -1)
    ctx.bezierCurveTo(0, 2, -2, tail, -r * 0.65, tail)
    ctx.lineTo(r * 0.65, tail)
    ctx.bezierCurveTo(2, tail, 0, 2, 5, -1)
    ctx.fill()
    const floor = 52 - drop.y
    if (p < 0.88) {
      const y = length + (floor - length) * fall ** 2
      oval(ctx, 0, y, r, r * 1.35, ink)
      oval(ctx, -r * 0.35, y - r * 0.4, r * 0.23, r * 0.45, '#dffff8')
    } else {
      const wave = (p - 0.88) / 0.12
      ctx.globalAlpha = 1 - wave
      oval(ctx, 0, floor, 4 + 14 * wave, 2, ink)
    }
    ctx.restore()
  }
}

function beetle(ctx, t) {
  // Six alternating feet, a split violet shell and two antennae.
  ctx.lineWidth = 1.8
  ctx.strokeStyle = '#bc8bff'
  for (const side of [-1, 1]) {
    ctx.beginPath()
    for (let j = -1; j <= 1; j++) {
      ctx.moveTo(0, j * 4)
      ctx.lineTo(side * 9, j * 6)
      ctx.lineTo(side * 11, j * 8 + 2 * side * sin(t * 25 + PI * j))
    }
    ctx.moveTo(0, -6)
    ctx.quadraticCurveTo(side * 4, -13, side * 8, -12)
    ctx.stroke()
  }
  oval(ctx, 0, 0, 8, 10, '#311646')
  for (const side of [-1, 1]) {
    oval(ctx, side * 3.4, 2, 3, 6, '#a367ed')
    oval(ctx, side * 3.5, 0.5, 1.5, 3, '#d6aaff')
    oval(ctx, side * 2.8, -6, 1.5, 1.5, '#ffdb77')
  }
}

function flock(ctx, w, t, bugs) {
  const count = bugs ? 7 : 8
  for (let i = 0; i < count; i++) {
    const a = (i * 2 * PI) / count + t * (bugs ? 0.92 : 0.36)
    const pulse = (0.5 + 0.5 * sin(5 * t + i * 13)) ** 3
    const orbit = 1 + 0.33 * (1 - clamp(t * 1.8)) - pulse * 0.28
    ctx.save()
    ctx.translate((w * 0.5 + 24) * cos(a) * orbit, 35 * sin(a) * orbit)
    if (bugs) {
      ctx.rotate(Math.atan2(35 * cos(a), -(w * 0.5 + 24) * sin(a)) + PI / 2 + 0.2 * sin(i + t * 16))
      beetle(ctx, t + i)
    } else {
      ctx.rotate(a - 0.95)
      ctx.beginPath()
      ctx.moveTo(0, 0)
      for (const [x, y] of [
        [17, 11],
        [10, 12],
        [14, 20],
        [9, 22],
        [6, 14],
        [0, 19],
      ])
        ctx.lineTo(x, y)
      ctx.closePath()
      ctx.fillStyle = cursors[i]
      ctx.strokeStyle = '#13231b'
      ctx.lineWidth = 1.6
      ctx.fill()
      ctx.stroke()
    }
    ctx.restore()
  }
}

// A single transparent layer follows the real text. The input keeps its native
// caret, selection and IME behavior. Nothing is drawn when the dialog is idle.
export function playEffect(target, name) {
  const parent = target.parentElement
  const preview = target.tagName === 'INPUT'
  const canvas = document.createElement('canvas')
  canvas.className = 'ask-fx'
  canvas.setAttribute('aria-hidden', 'true')
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const light = document.documentElement.dataset.theme === 'light'
  const motion = matchMedia('(prefers-reduced-motion: reduce)')
  parent.append(canvas)
  target.dataset.fx = name
  let frame, scale, w, drops
  function measure() {
    const style = getComputedStyle(target)
    const ratio = Math.min(devicePixelRatio, 2)
    scale = parseFloat(style.fontSize) / 32
    const height = Math.ceil(144 * scale)
    canvas.width = Math.ceil(parent.clientWidth * ratio)
    canvas.height = Math.ceil(height * ratio)
    canvas.style.height = height + 'px'
    ctx.scale(ratio, ratio)
    ctx.font = style.fontWeight + ' ' + style.fontSize + ' ' + style.fontFamily
    const text = preview ? target.value : target.textContent
    const width = ctx.measureText(text).width
    const center = preview ? target.offsetLeft + width / 2 - target.scrollLeft : parent.clientWidth / 2
    ctx.translate(center, height / 2)
    ctx.scale(scale, scale)
    ctx.lineCap = 'round'
    w = width / scale
    drops = []
    if (name !== 'melt') return
    const baseline = ctx.measureText('H').actualBoundingBoxAscent / scale / 2
    for (let i = 0; i < text.length; i++) {
      if (!/[a-z]/i.test(text[i])) continue
      const glyph = ctx.measureText(text[i])
      const x = (ctx.measureText(text.slice(0, i)).width + glyph.width / 2) / scale - w / 2
      drops.push({ x, y: baseline + glyph.actualBoundingBoxDescent / scale - 1 })
    }
  }
  const observer = new ResizeObserver(() => {
    measure()
    if (motion.matches) draw(start)
  })
  observer.observe(parent)
  function stop() {
    cancelAnimationFrame(frame)
    observer.disconnect()
    canvas.remove()
    delete target.dataset.fx
  }
  const start = performance.now()
  function draw(now) {
    // The first frame's timestamp can precede the input event.
    const t = Math.max(0, now - start) / 1000
    if (t >= 5 || !target.isConnected) return stop()
    ctx.save()
    ctx.resetTransform()
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    ctx.restore()
    canvas.style.opacity = motion.matches ? 1 : Math.min(1, t * 5, (5 - t) * 3)
    const time = motion.matches ? 1 : t
    if (name === 'cook') cook(ctx, w, time, light)
    else if (name === 'melt') melt(ctx, drops, time, light)
    else flock(ctx, w, time, name === 'zerg')
    if (!motion.matches) frame = requestAnimationFrame(draw)
  }
  measure()
  draw(start)
  return stop
}
