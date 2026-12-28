import { actions } from './garden.js'

function tour(art) {
  const zh = document.documentElement.lang === 'zh-CN'
  const steps = [
    [
      art,
      'Brush the leaves. Click Venus behind the tree for Aquarius or the pitcher for a flower.',
      '划过树叶，点金星看水瓶座，点水瓶浇水开花。',
    ],
    [
      art,
      'Each fruit is a merged PR. Pick one to open its note or GitHub page.',
      '每颗果实代表一个已合并 PR，点它可打开图解或 GitHub。',
    ],
    [
      document.querySelector('#pulls'),
      'Choose a project and filter its pull requests by status.',
      '在这里切换项目，按状态筛选 PR。',
    ],
    [
      document.querySelector('.actions'),
      'Open the bilingual notes for interactive diagrams and experiments.',
      '点击「交互笔记」，查看双语图解和实验。',
    ],
  ]
  let index = 0
  const box = document.createElement('aside')
  box.className = 'tour'
  box.innerHTML =
    '<small></small><span aria-live="polite"></span><button class="next"></button><button class="dismiss">×</button>'
  const next = box.querySelector('.next')
  const close = box.querySelector('.dismiss')
  close.setAttribute('aria-label', zh ? '结束参观' : 'End tour')
  const escape = (e) => {
    if (e.key === 'Escape') box.remove()
  }
  box.onkeydown = escape
  function step() {
    const [section, en, cn] = steps[index]
    box.querySelector('small').textContent = index + 1 + ' / ' + steps.length
    box.querySelector('span').textContent = zh ? cn : en
    next.textContent = index === steps.length - 1 ? (zh ? '完成' : 'Done') : zh ? '下一步' : 'Next'
    section.scrollIntoView({ block: section.id === 'pulls' ? 'start' : 'center' })
    art.dispatchEvent(new CustomEvent('garden', { detail: index === 1 ? 'fruit' : 'clear' }))
    next.focus({ preventScroll: true })
  }
  close.onclick = () => {
    if (index === 1) art.dispatchEvent(new CustomEvent('garden', { detail: 'clear' }))
    box.remove()
  }
  next.onclick = () => {
    if (++index === steps.length) box.remove()
    else step()
  }
  document.body.append(box)
  step()
}

export function explore(action, home) {
  document.querySelector('.tour')?.remove()
  if (action === 'notes' || action === 'pulls') {
    const section = document.querySelector(action === 'notes' ? '.library' : '#pulls')
    if (section) section.scrollIntoView({ block: 'start' })
    else location.assign(home + (action === 'notes' ? 'notes/' : '#pulls'))
    return
  }
  const art = document.querySelector('.art')
  if (!art && !['day', 'night'].includes(action)) {
    location.assign(home + '#garden-' + action)
    return
  }
  const light = document.documentElement.dataset.theme === 'light'
  if (['day', 'night', 'butterflies', 'fireflies'].includes(action)) {
    const day = action === 'day' || action === 'butterflies'
    if (light !== day) document.querySelector('#theme').click()
    if (action === 'day' || action === 'night') return
  }
  if (action === 'tour') return tour(art)
  art.scrollIntoView({ block: 'center', behavior: 'instant' })
  art.dispatchEvent(new CustomEvent('garden', { detail: action }))
}

// A command from the notes library opens the tree once, without replay on reload.
export function resumeGarden() {
  const action = location.hash.slice('#garden-'.length)
  if (!location.hash.startsWith('#garden-') || !actions.some(([id]) => id === action)) return
  history.replaceState(null, '', location.pathname + location.search)
  requestAnimationFrame(() => explore(action, './'))
}
