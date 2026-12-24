// A small SVG plotter for the two chart types used in the notes.
// All labels and series come from the authored examples below.
function plot(id, { categories, series, unit, range, line, title, frozen }) {
  const target = document.getElementById(id)
  const [min, max] = range
  const hidden = new Set()
  const legend = document.createElement('div')
  legend.style.cssText = 'display:flex;justify-content:center;gap:10px;flex-wrap:wrap;font-size:12px'
  if (title) {
    const heading = document.createElement('strong')
    heading.textContent = title
    heading.style.cssText = 'font:13px system-ui;display:block;margin-bottom:6px'
    target.replaceChildren(heading, legend)
  } else target.replaceChildren(legend)
  for (const item of series) {
    const button = document.createElement('button')
    button.textContent = '● ' + item.name
    button.style.cssText =
      'border:none;padding:0;background:none;font:inherit;cursor:pointer;color:' + item.color
    button.setAttribute('aria-pressed', 'true')
    button.onclick = () => {
      if (hidden.has(item)) hidden.delete(item)
      else hidden.add(item)
      button.style.opacity = hidden.has(item) ? 0.45 : 1
      button.setAttribute('aria-pressed', String(!hidden.has(item)))
      render()
    }
    legend.append(button)
  }
  const graph = document.createElement('div')
  target.append(graph)

  function render() {
    const w = Math.max(260, target.clientWidth)
    const h = Math.max(155, target.clientHeight - legend.offsetHeight - (title ? 32 : 8))
    const bottom = h - 42,
      step = (w - 55) / categories.length
    const x = (i) => 44 + (i + 0.5) * step
    const y = (n) => bottom - ((bottom - 26) * (n - min)) / (max - min)
    const label = (a, b, text, anchor = 'middle', color = '#adb7c4') =>
      `<text x="${a}" y="${b}" fill="${color}" text-anchor="${anchor}">${text}</text>`
    let body = label(5, 12, unit, 'start')
    for (let i = 0; i <= 4; i++) {
      const n = min + (i * (max - min)) / 4
      body +=
        label(38, y(n) + 4, Number(n.toFixed(2)), 'end') +
        `<path d="M44 ${y(n)}H${w - 10}" stroke="#3f4a58" opacity=".6"/>`
    }
    if (frozen) {
      body += `<path d="M44 ${y(1.2)}H${w - 10}" stroke="#e5484d" stroke-dasharray="3 4"/>`
      body += label(w - 12, y(1.2) - 8, frozen, 'end', '#ef6266')
    }
    const visible = series.filter((s) => !hidden.has(s))
    const width = Math.min(41, (step * 0.75) / Math.max(1, visible.length))
    visible.forEach(({ values, color, dashed, extra }, j) => {
      const points = []
      values.forEach((value, i) => {
        if (value == null) return
        const cx = x(i) + (j - (visible.length - 1) / 2) * width
        const cy = y(value)
        if (line) {
          points.push(x(i) + ',' + cy)
          body += `<circle cx="${x(i)}" cy="${cy}" r="${dashed ? 6 : 4}" fill="${color}"/>`
        } else {
          body += `<rect x="${cx - width * 0.45}" y="${cy}" width="${width * 0.9}" height="${bottom - cy}" rx="3" fill="${color}"/>`
          if (width > String(value).length * 6) body += label(cx, cy - 7, value, 'middle', color)
          if (extra) body += label(cx, cy - 21, extra[i], 'middle', color)
        }
      })
      if (points.length)
        body += `<polyline points="${points.join(' ')}" fill="none" stroke="${color}" stroke-width="2" stroke-dasharray="${dashed ? '5 5' : 'none'}"/>`
    })
    categories.forEach((name, i) => {
      const parts = String(name).split('|')
      parts.forEach((part, k) => {
        body += label(x(i), bottom + 18 + 14 * k, part)
      })
      const tip = [
        parts.join(' '),
        ...visible
          .filter((s) => s.values[i] != null)
          .map((s) => s.name + ' · ' + s.values[i] + ' ' + unit),
      ].join(' / ')
      body += `<rect class="hit" x="${x(i) - step / 2}" width="${step}" height="${bottom}" tabindex="0" aria-label="${tip}" fill="transparent"/>`
    })
    graph.innerHTML = `<svg width="100%" height="${h}" viewBox="0 0 ${w} ${h}" style="display:block;font:11px system-ui">${body}</svg>`
    for (const area of graph.querySelectorAll('.hit')) {
      area.onpointerenter =
        area.onfocus =
        area.onclick =
          () => {
            tipBox.textContent = area.getAttribute('aria-label')
            tipBox.hidden = false
          }
      area.onpointerleave = area.onblur = () => {
        tipBox.hidden = true
      }
    }
  }
  const tipBox = document.createElement('div')
  tipBox.hidden = true
  target.style.position = 'relative'
  tipBox.style.cssText =
    'position:absolute;left:5%;right:5%;top:25%;z-index:2;text-align:center;background:#171d26ee;color:white;padding:6px;border-radius:6px;pointer-events:none;font:12px/1.6 system-ui'
  target.append(tipBox)
  target.resizePlot?.disconnect()
  target.resizePlot = new ResizeObserver(render)
  target.resizePlot.observe(target)
  render()
}
