// Space fruit on real twigs, starting at the top and filling the largest gaps.
// Allocate neighbouring positions to the same repo and cluster only when full.
export function fruitSlots(leaves, pulls) {
  const merged = pulls.filter((p) => p.state === 'merged')
  if (!merged.length) return []
  const candidates = leaves.filter(
    (m) => m.x > 68 && m.x < 652 && m.y < 380 && Math.hypot(m.x - 386, m.y - 223) > 124,
  )
  const slots = []
  while (slots.length < Math.min(20, merged.length)) {
    let best,
      distance = 62
    for (const m of candidates) {
      const gap = slots.length
        ? Math.min(...slots.map((s) => Math.hypot(m.x - s.m.x, m.y - s.m.y)))
        : 600 - m.y
      if (gap > distance) {
        best = m
        distance = gap
      }
    }
    if (!best) break
    slots.push({ m: best, items: [] })
  }
  if (!slots.length) return []
  slots.sort((a, b) => Math.atan2(a.m.x - 360, 277 - a.m.y) - Math.atan2(b.m.x - 360, 277 - b.m.y))
  // Split the largest repository groups first so a small project keeps its own fruit.
  const groups = [...new Set(merged.map((p) => p.repo))]
    .sort()
    .map((repo) => merged.filter((p) => p.repo === repo))
  while (groups.length > slots.length) groups[slots.length - 1].push(...groups.pop())
  while (groups.length < slots.length) {
    const biggest = groups.reduce((a, b) => (a.length >= b.length ? a : b))
    const rest = biggest.splice(Math.ceil(biggest.length / 2))
    groups.splice(groups.indexOf(biggest) + 1, 0, rest)
  }
  slots.forEach((slot, i) => {
    slot.items = groups[i]
  })
  return slots
}

export function mountFruit(art, leaves, data) {
  const slots = fruitSlots(leaves, data.pulls)
  const layer = art.querySelector('.harvest')
  const tip = art.querySelector('.fruit-tip')
  const recent = data.pulls.filter((p) => p.state === 'merged').slice(0, 2)
  let active,
    pinned = false,
    timer,
    pulse
  const zh = () => document.documentElement.lang === 'zh-CN'
  function describe(p) {
    const note = data.notes.find((n) => n.repo === p.repo && Number(n.pr) === p.number)
    const href = note
      ? './notes/' + (zh() ? note.href : note.hrefEn || note.href)
      : 'https://github.com/' + p.repo + '/pull/' + p.number
    const title = (zh() ? p.zh : p.en) || p.title
    const repo = p.repo.split('/')[1]
    const dest = note ? (zh() ? '原理图解' : 'Note') : 'GitHub'
    return { href, title, label: repo + ' #' + p.number + ' · ' + dest + ' ↗' }
  }
  function link(el, href) {
    el.href = href
    el.target = '_blank'
    el.rel = 'noopener noreferrer'
  }
  function close() {
    pulse?.cancel()
    clearTimeout(timer)
    tip.hidden = true
    active?.node.classList.remove('picked')
    active = null
    pinned = false
  }
  function hide() {
    if (layer.hidden) return
    close()
    layer.hidden = true
    for (const { m } of slots) m.fruit = false
  }
  function show(slot) {
    close()
    active = slot
    slot.node.classList.add('picked')
    tip.replaceChildren()
    for (const item of slot.items) {
      const { title, href, label } = describe(item)
      const a = document.createElement('a')
      link(a, href)
      const head = document.createElement('small')
      head.textContent = label
      a.append(head, title)
      tip.append(a)
    }
    tip.hidden = false
    const width = art.clientWidth
    const x = Math.max(
      tip.offsetWidth / 2 + 6,
      Math.min(width - tip.offsetWidth / 2 - 6, (slot.m.px * width) / 720),
    )
    tip.style.left = x + 'px'
    const below = (slot.m.py * width) / 720 < tip.offsetHeight + 26
    tip.style.top = ((slot.m.py + 8) * width) / 720 + 'px'
    tip.classList.toggle('below', below)
  }
  function leave() {
    if (!pinned) timer = setTimeout(close, 140)
  }
  function localize() {
    close()
    for (const { node, items } of slots) {
      const { label, title, href } = describe(items[0])
      if (items.length === 1) link(node, href)
      node.setAttribute(
        'aria-label',
        items.length === 1 ? label + ' ' + title : items.length + (zh() ? ' 个合并请求' : ' merged PRs'),
      )
    }
  }
  for (const slot of slots) {
    const { m, items } = slot
    const node = document.createElement(items.length === 1 ? 'a' : 'button')
    slot.node = node
    node.className = 'fruit'
    node.dataset.repo = items[0].repo
    node.dataset.pr = items[0].number
    node.classList.toggle(
      'fresh',
      items.some((p) => recent.includes(p)),
    )
    if (items.length > 1) node.textContent = items.length
    layer.append(node)
    node.onpointerenter = (e) => {
      if (e.pointerType === 'mouse' && !pinned) show(slot)
    }
    node.onpointerleave = leave
    node.onfocus = () => {
      if (active !== slot) show(slot)
    }
    node.onblur = leave
    let touch = false
    node.onpointerdown = (e) => {
      touch = e.pointerType === 'touch'
    }
    node.onclick = (e) => {
      if (items.length > 1 || (touch && !(pinned && active === slot))) {
        e.preventDefault()
        show(slot)
        pinned = true
        if (!e.detail) tip.querySelector('a').focus()
      }
      touch = false
    }
  }
  tip.onpointerenter = tip.onfocusin = () => clearTimeout(timer)
  tip.onpointerleave = leave
  tip.onfocusout = (e) => {
    if (!tip.contains(e.relatedTarget)) close()
  }
  document.addEventListener('pointerdown', (e) => {
    if (!tip.contains(e.target) && !layer.contains(e.target)) hide()
  })
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') hide()
  })
  localize()
  let scale = art.clientWidth / 720
  new ResizeObserver(() => {
    const next = art.clientWidth / 720
    if (scale !== next) close()
    scale = next
  }).observe(art)
  function draw() {
    if (layer.hidden) return
    for (const { m, node } of slots) {
      node.style.transform =
        'translate(' +
        (m.px * scale).toFixed(1) +
        'px,' +
        ((m.py + 8) * scale).toFixed(1) +
        'px) translate(-50%,-50%)'
    }
  }
  function highlight() {
    if (!slots.length) return
    layer.hidden = false
    for (const { m } of slots) m.fruit = true
    draw()
    pulse = layer.animate(
      [
        { filter: 'brightness(1)' },
        { filter: 'brightness(1.65) drop-shadow(0 0 5px #ffd674)' },
        { filter: 'brightness(1)' },
      ],
      { duration: 1300, iterations: 3 },
    )
  }
  return { draw, localize, highlight, hide }
}
