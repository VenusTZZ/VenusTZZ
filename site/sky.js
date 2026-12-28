import { lunarPhase } from './garden.js'

const phases = [
  ['New moon', '新月'],
  ['Waxing crescent', '蛾眉月'],
  ['First quarter', '上弦月'],
  ['Waxing gibbous', '盈凸月'],
  ['Full moon', '满月'],
  ['Waning gibbous', '亏凸月'],
  ['Last quarter', '下弦月'],
  ['Waning crescent', '残月'],
]

// Sweep the terminator across each horizontal slice of the sphere. The shadow
// stays fixed relative to the light source while the texture spins beneath it.
export function updatePhase(art, button, zh) {
  const { index, waxing, fraction } = lunarPhase()
  const side = waxing ? 1 : -1
  const edge = []
  for (let y = -50; y <= 50; y++) {
    const x = side * (1 - 2 * fraction) * Math.sqrt(2500 - y * y)
    edge.push((50 + x).toFixed(2) + '% ' + (50 + y) + '%')
  }
  const end = waxing ? '0%' : '100%'
  const moon = art.querySelector('.moon')
  moon.style.setProperty('--shadow', 'polygon(' + end + ' 0%,' + edge.join(',') + ',' + end + ' 100%)')
  moon.style.setProperty('--light', (0.22 + fraction * 0.78).toFixed(3))
  const label = phases[index][Number(zh)] + ' · ' + Math.round(fraction * 100) + '%'
  button.title = label + (zh ? ' · 点亮水瓶座' : ' · Reveal Aquarius')
  button.setAttribute('aria-label', button.title)
  return label
}

// Stylized Aquarius, east on the left. The four stars of the Water Jar form
// the small Y, and the stream runs down from Eta toward the southern fish.
const stars = [
  [73, 174],
  [146, 138],
  [203, 162],
  [257, 181],
  [352, 161],
  [447, 197],
  [553, 227],
  [642, 180],
  [503, 277],
  [418, 307],
  [356, 348],
  [335, 395],
  [252, 441],
  [166, 420],
  [154, 78],
  [175, 203],
  [121, 247],
  [143, 316],
  [102, 387],
  [121, 457],
  [103, 517],
]
const lines = [
  [7, 6, 5, 4, 3, 2, 1, 0],
  [6, 8, 9, 10, 11, 12, 13],
  [4, 9],
  [1, 14],
  [0, 16, 15],
  [16, 17, 18, 19, 20],
]

export function constellation(ctx, age, light, label, zh) {
  const fade = Math.min(1, age * 2, (7 - age) * 1.4)
  ctx.save()
  ctx.globalAlpha = fade
  const shade = ctx.createRadialGradient(360, 260, 100, 360, 260, 356)
  shade.addColorStop(0, light ? '#fff9e9ef' : '#081d1bef')
  shade.addColorStop(0.74, light ? '#fff9e9c4' : '#081d1bc9')
  shade.addColorStop(1, light ? '#fff9e900' : '#081d1b00')
  ctx.fillStyle = shade
  ctx.fillRect(0, 0, 720, 600)
  const ink = light ? '#145852' : '#b4f8ed'
  ctx.lineWidth = 1.35
  ctx.strokeStyle = ink
  let count = age * 9
  for (const path of lines) {
    ctx.beginPath()
    ctx.moveTo(...stars[path[0]])
    for (let i = 1; i < path.length && count > 0; i++, count--) {
      const [x, y] = stars[path[i - 1]]
      const [u, v] = stars[path[i]]
      ctx.lineTo(x + (u - x) * Math.min(count, 1), y + (v - y) * Math.min(count, 1))
    }
    ctx.stroke()
  }
  for (const [i, [x, y]] of stars.entries()) {
    const r = (i % 3 ? 6 : 10) + 1.6 * Math.sin(age * 3 + i)
    ctx.fillStyle = light ? '#9b580e' : '#ffefbd'
    ctx.shadowColor = light ? '#ffb53e' : '#9effeb'
    ctx.shadowBlur = 15
    ctx.beginPath()
    for (let j = 0; j < 8; j++) {
      const a = (j * Math.PI) / 4
      const size = j % 2 ? 2.5 : r
      ctx.lineTo(x + Math.cos(a) * size, y + Math.sin(a) * size)
    }
    ctx.fill()
  }
  ctx.shadowBlur = 0
  ctx.fillStyle = ink
  ctx.textAlign = 'center'
  ctx.font = 'italic 32px Georgia,serif'
  ctx.fillText(zh ? '水瓶座' : 'Aquarius', 360, 496)
  ctx.font = '19px system-ui'
  ctx.fillText(label, 360, 527)
  ctx.restore()
}

export function meteorShower(ctx, age, light) {
  ctx.save()
  for (let i = 0; i < 9; i++) {
    const p = (age - i * 0.39) / 1.25
    if (p < 0 || p > 1) continue
    const x = 194 + ((i * 231) % 510) - p * 263
    const y = 8 + ((i * 53) % 190) + p * 173
    const grad = ctx.createLinearGradient(x, y, x + 128, y - 84)
    grad.addColorStop(0, light ? '#ad5500' : '#f5fff9')
    grad.addColorStop(1, light ? '#ffbf3d00' : '#5dffd500')
    ctx.globalAlpha = Math.sin(p * Math.PI)
    ctx.strokeStyle = grad
    ctx.lineWidth = 2
    ctx.beginPath()
    ctx.moveTo(x, y)
    ctx.lineTo(x + 128, y - 84)
    ctx.stroke()
    ctx.fillStyle = light ? '#b57120' : '#fff'
    ctx.beginPath()
    ctx.arc(x, y, 3, 0, 2 * Math.PI)
    ctx.fill()
  }
  ctx.restore()
}
