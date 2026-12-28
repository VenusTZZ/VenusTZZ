import { featuredActions, gardenAction, moreActions } from './garden.js'
import { explore } from './explore.js'
import { createGuide } from './guide.js'
import { icon, sprig } from './icons.js'
import { commandFor, effectCommands, playEffect } from './effects.js'

export function mountAsk({ data, home, label, t }) {
  const answer = createGuide(data)
  const host = document.createElement('aside')
  host.className = 'ask'
  host.innerHTML = `
    <button class="ask-launch" aria-haspopup="dialog" aria-controls="ask-dialog">
      ${sprig}<strong></strong><span></span><kbd>/</kbd>
    </button>
    <dialog id="ask-dialog" aria-labelledby="ask-heading">
      <div class="ask-top">
        <button class="ask-back" hidden>${icon('back')}</button>
        <img src="${home}venus.svg" alt="" width="34" height="34">
        <div><strong id="ask-heading"></strong><small></small></div>
        <button class="ask-reset">${icon('newChat')}<span></span></button>
        <button class="ask-close">${icon('close')}</button>
      </div>
      <div class="ask-history" role="log" aria-live="polite" tabindex="0"></div>
      <div class="ask-prompts" id="ask-prompts"></div>
      <form class="ask-form">
        <button type="button" class="ask-toggle" aria-controls="ask-prompts">${icon('plus')}</button>
        <input autofocus autocomplete="off" maxlength="240" enterkeyhint="send">
        <button class="ask-send" disabled>${icon('send')}</button>
      </form>
    </dialog>`
  const intro = document.querySelector('.intro')
  if (intro) intro.append(host)
  else document.querySelector('.library h1').after(host)
  const get = (s) => host.querySelector(s)
  const launch = get('.ask-launch')
  const dialog = get('dialog')
  const log = get('.ask-history')
  const back = get('.ask-back')
  const reset = get('.ask-reset')
  const welcome = element(log, 'div', '', 'ask-start')
  const trail = []
  let current = welcome
  const input = get('input')
  const send = get('.ask-send')
  const toggle = get('.ask-toggle')
  const prompts = get('.ask-prompts')
  let context = {}
  let finish
  let composing = false
  let shortcut = false
  let stopEffect

  function clearEffect() {
    stopEffect?.()
    stopEffect = null
  }

  function element(parent, tag, text, className) {
    const el = document.createElement(tag)
    if (className) el.className = className
    if (text) el.textContent = text
    parent.append(el)
    return el
  }

  function option(parent, text, query = text, prior) {
    const button = element(parent, 'button')
    element(button, 'span', text)
    button.insertAdjacentHTML('beforeend', icon('right'))
    button.onclick = () => ask(query, prior, button.closest('[lang]')?.lang.startsWith('zh'))
    return button
  }

  function link(parent, title, url) {
    const a = element(parent, 'a', title)
    a.href = url
    a.target = '_blank'
    a.rel = 'noopener noreferrer'
    a.insertAdjacentHTML('beforeend', icon('out'))
  }

  function showPrompts(show) {
    prompts.hidden = !show
    toggle.setAttribute('aria-expanded', String(show))
  }

  function localize() {
    const name = t('Ask Venus', '问问 Venus')
    launch.setAttribute('aria-label', name)
    get('.ask-launch strong').textContent = get('#ask-heading').textContent = name
    get('.ask-launch span').textContent = t('Find a PR or note…', '聊聊 PR 或技术笔记…')
    get('.ask-top small').textContent = t('Local guide', '本地问答') + ' · ' + data.asOf
    get('.ask-reset span').textContent = t('New chat', '新对话')
    reset.title = t('Clear this conversation and start a new chat', '清空当前记录，开始新对话')
    log.setAttribute('aria-label', t('Conversation', '对话记录'))
    for (const [button, text] of [
      [get('.ask-close'), t('Close', '收起对话')],
      [back, t('Go back', '返回上一级')],
      [toggle, t('Suggested questions', '推荐问题')],
      [send, t('Send', '发送')],
    ]) {
      button.title = text
      button.setAttribute('aria-label', text)
    }
    input.placeholder = t('Ask about a PR or topic…', '输入 PR 或问题…')
    input.setAttribute('aria-label', input.placeholder)
    prompts.replaceChildren()
    for (const question of [
      t('What did you work on in DeepSpeed?', '你在 DeepSpeed 做了哪些工作？'),
      t('How did you fix AutoTP?', 'AutoTP 的空分片是怎么修的？'),
      t('Explain the KV cache fix', 'KV 缓存做了哪些优化？'),
      t('Show me interactive notes', '有哪些交互笔记？'),
      t('How does the tree on this page work?', '首页的树是怎么动起来的？'),
    ]) {
      option(prompts, question, question, {})
    }
    const shortcuts = element(prompts, 'div', '', 'ask-shortcuts')
    const siteCommands = t(
      `${featuredActions.length} site commands`,
      `${featuredActions.length} 个主页玩法`,
    )
    const eggs = t(`${effectCommands.length} Easter eggs`, `${effectCommands.length} 个对话彩蛋`)
    option(shortcuts, siteCommands, '/help')
    option(shortcuts, eggs, '/eggs').className = 'ask-eggs'
    welcome.replaceChildren()
    element(welcome, 'p', t('What would you like to explore?', '想从哪里开始了解？'), 'ask-welcome')
    const hint = element(
      welcome,
      'p',
      t(
        `Ask about ${data.pulls.length} PRs and ${data.notes.length} notes, or try a number like #8962.`,
        `从本站 ${data.pulls.length} 个 PR 和 ${data.notes.length} 篇笔记中查找，也可以直接输入 #8962。`,
      ),
      'ask-hint',
    )
    element(hint, 'button', t('Commands · /help', '查看指令 · /help')).onclick = () => ask('/help')
  }

  // Keep the transcript scrollable. Back changes the reading position and
  // follow-up context without deleting replies or running a command again.
  function selectTurn(turn) {
    current.classList.remove('ask-current')
    current = turn
    current.classList.add('ask-current')
    welcome.hidden = turn !== welcome
    back.hidden = !trail.length
  }

  back.onclick = () => {
    const previous = trail.pop()
    if (!previous) return
    clearEffect()
    finish?.()
    context = previous.context
    selectTurn(previous.turn)
    showPrompts(previous.showPrompts)
    prompts.scrollTop = previous.promptScroll
    log.scrollTop = current.offsetTop + previous.offset
    if (back.hidden || input.value) input.focus({ preventScroll: true })
  }

  function sources(parent, reply, translate) {
    const { items, repos, item, more } = reply
    if (items || repos) {
      const group = element(parent, 'div', '', 'ask-options')
      for (const repo of repos || []) option(group, label(repo), repo)
      for (const p of items || []) {
        const note = p.note
        const title = reply.context.noteOnly
          ? translate(note.titleEn || note.title, note.title)
          : translate(p.en || p.title, p.zh || p.title)
        const query = p.number
          ? `${label(p.repo)} #${p.number}`
          : translate(note.titleEn || note.title, note.title)
        const button = option(group, title, query, reply.context)
        const id = p.number ? `${label(p.repo)} #${p.number}` : translate('Topic', '专题')
        const badge = document.createElement('small')
        badge.textContent = id
        button.prepend(badge)
      }
      if (more) {
        const next = translate('Show more', '更多')
        option(group, next, next, reply.context)
      }
    }
    if (item || reply.profile) {
      const links = element(parent, 'div', '', 'ask-links')
      if (reply.profile) link(links, 'VenusTZZ', 'https://github.com/VenusTZZ')
      if (item?.note) {
        const n = item.note
        link(
          links,
          translate('Interactive note', '原理图解'),
          home + 'notes/' + translate(n.hrefEn || n.href, n.href),
        )
      }
      if (item?.number) {
        link(links, 'PR #' + item.number, `https://github.com/${item.repo}/pull/${item.number}`)
        link(links, label(item.repo), home + '?repo=' + encodeURIComponent(item.repo) + '#pulls')
      }
      if (reply.related) {
        const question = translate('More details', '展开原理')
        option(links, question, question, reply.context)
      }
    }
  }

  function commandList(parent, entries, zh, featured = false) {
    const menu = element(parent, 'div', '', 'ask-garden')
    if (featured) menu.classList.add('ask-featured')
    for (const [id, en, cn] of entries) {
      const button = element(menu, 'button')
      element(button, 'code', '/' + id)
      element(button, 'span', zh ? cn : en)
      if (featured) button.insertAdjacentHTML('beforeend', icon('right'))
      button.onclick = () => ask('/' + id, context, zh)
    }
  }

  function ask(raw, prior = context, useChinese = t(false, true)) {
    const question = raw.trim()
    if (!question) return
    const action = gardenAction(question, shortcut)
    const eggs = action === 'eggs'
    const command = commandFor(question, shortcut)
    const prompt = (command || eggs) && shortcut && !/^[/／]/.test(question) ? '/' + question : question
    shortcut = false
    clearEffect()
    finish?.()
    input.value = ''
    send.disabled = true
    if (action && action !== 'help' && !eggs) {
      dialog.close()
      explore(action, home)
      return
    }
    trail.push({
      turn: current,
      context,
      showPrompts: !prompts.hidden,
      promptScroll: prompts.scrollTop,
      offset: Math.max(0, log.scrollTop - current.offsetTop),
    })
    showPrompts(false)
    input.focus({ preventScroll: true })
    const zh = /[\u4e00-\u9fff]/.test(question) || useChinese
    const turn = element(log, 'div', '', 'ask-turn')
    selectTurn(turn)
    element(turn, 'p', prompt, 'ask-question')
    const response = element(turn, 'div', '', 'ask-answer')
    response.lang = zh ? 'zh-CN' : 'en'
    if (eggs || action === 'help') {
      const instructions = eggs
        ? [
            'Pick an effect to play it, or type the full command for a preview.',
            '点选彩蛋播放，或输入完整指令预览特效。',
          ]
        : ['Tap or type a command to try it.', '点选体验，也可以直接输入指令。']
      element(response, 'p', instructions[Number(zh)])
      if (eggs) {
        commandList(
          response,
          effectCommands.map(({ title, hint }) => [title.toLowerCase(), ...hint]),
          zh,
        )
      } else {
        commandList(response, featuredActions, zh, true)
        const more = element(response, 'details', '', 'ask-more')
        element(more, 'summary', zh ? '更多主页指令' : 'More site commands')
        commandList(more, moreActions, zh)
        more.ontoggle = () => {
          if (more.open) more.scrollIntoView({ block: 'start' })
        }
      }
      alignHistory()
      return
    }
    if (command) {
      const stage = element(response, 'div', '', 'ask-scene')
      const title = element(stage, 'strong', command.title)
      element(response, 'p', zh ? command.zh : command.en, 'ask-caption')
      alignHistory()
      stopEffect = playEffect(title, command.name)
      return
    }
    const reply = answer(question, prior, zh)
    context = reply.context
    response.setAttribute('aria-busy', 'true')
    // Measure the complete reply once before streaming so links appearing
    // at the end won't move the question or interrupt a reader scrolling.
    const line = element(response, 'p', reply.text)
    sources(response, reply, (en, cn) => (zh ? cn : en))
    if (reply.suggest) showPrompts(true)
    alignHistory()
    line.className = 'ask-typing'
    line.textContent = '•••'
    // Reveal the local text in short groups. Announce only the complete reply.
    const chunks = reply.text.match(/[\u4e00-\u9fff]|[a-z0-9_]+\s*|./gis) || []
    let pos = 0
    let timer
    finish = () => {
      clearTimeout(timer)
      finish = null
      line.className = ''
      line.textContent = reply.text
      response.setAttribute('aria-busy', 'false')
      // A small keyboard viewport may only fit the answer above the suggestions.
      if (reply.suggest && turn === log.lastElementChild && turn.offsetHeight > log.clientHeight) {
        log.scrollTop = log.scrollHeight
      }
    }
    function stream() {
      pos += 3
      if (pos >= chunks.length) return finish()
      line.className = 'ask-stream'
      line.textContent = chunks.slice(0, pos).join('')
      timer = setTimeout(stream, 26)
    }
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) finish()
    else timer = setTimeout(stream, 230)
  }

  // Mobile browsers can overlay the keyboard without resizing the layout viewport.
  const viewport = window.visualViewport
  function fitKeyboard() {
    if (!viewport) return
    const cover = Math.max(0, window.innerHeight - viewport.height - viewport.offsetTop)
    dialog.style.bottom = cover ? cover + 8 + 'px' : ''
    dialog.style.maxHeight = cover ? Math.max(0, viewport.height - 16) + 'px' : ''
  }
  // Leave room below a short answer to start on a complete question or
  // list entry, even if the preceding page of choices was very tall.
  function alignHistory() {
    const last = log.lastElementChild
    if (current !== last || last === welcome) return
    const previous = last.previousElementSibling
    let top = last.offsetTop
    if (previous !== welcome && previous === trail.at(-1)?.turn) {
      const end = last.querySelector('.ask-answer')
      const limit = end.offsetTop + end.offsetHeight + 10 - log.clientHeight
      const starts = [previous, ...previous.querySelectorAll('.ask-options button')]
      // A lone trailing option just repeats the visitor's new question.
      const start = starts.find((el) => el.offsetTop >= limit)
      if (start === previous) top = previous.offsetTop
      else if (start?.nextElementSibling) top = start.offsetTop + start.clientTop
    }
    log.scrollTop = top
  }
  function open(fromShortcut = false) {
    if (document.documentElement.classList.contains('opening')) return
    if (!input.value) shortcut = fromShortcut
    dialog.showModal()
    viewport?.addEventListener('resize', fitKeyboard)
    viewport?.addEventListener('scroll', fitKeyboard)
    fitKeyboard()
    input.focus({ preventScroll: true })
    alignHistory()
  }
  launch.onclick = () => open()
  get('.ask-close').onclick = () => dialog.close()
  dialog.onclose = () => {
    viewport?.removeEventListener('resize', fitKeyboard)
    viewport?.removeEventListener('scroll', fitKeyboard)
    clearEffect()
    finish?.()
  }
  dialog.onclick = (event) => {
    if (event.target !== dialog) return
    const { left, top, right, bottom } = dialog.getBoundingClientRect()
    if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom)
      dialog.close()
  }
  reset.onclick = () => {
    clearEffect()
    shortcut = false
    finish?.()
    context = {}
    input.value = ''
    send.disabled = true
    trail.length = 0
    selectTurn(welcome)
    log.replaceChildren(welcome)
    showPrompts(true)
    prompts.scrollTop = 0
    input.focus()
  }
  toggle.onclick = () => showPrompts(prompts.hidden)
  function previewCommand() {
    send.disabled = !input.value.trim()
    if (input.dataset.fx) clearEffect()
    if (composing) return
    const command = commandFor(input.value, shortcut)
    if (command) {
      clearEffect()
      stopEffect = playEffect(input, command.name)
    }
  }
  input.oninput = previewCommand
  input.oncompositionstart = () => {
    composing = true
  }
  input.oncompositionend = () => {
    composing = false
    previewCommand()
  }
  get('form').onsubmit = (event) => {
    event.preventDefault()
    if (!composing) ask(input.value)
  }
  document.addEventListener('keydown', (event) => {
    if (
      event.key !== '/' ||
      event.ctrlKey ||
      event.metaKey ||
      event.altKey ||
      dialog.open ||
      event.target.matches('input, select, textarea, [contenteditable]')
    )
      return
    event.preventDefault()
    open(true)
  })
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      launch.classList.toggle('compact', !entry.isIntersecting && entry.boundingClientRect.bottom <= 0)
    }).observe(host)
  }
  localize()
  showPrompts(true)
  return localize
}
