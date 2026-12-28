import data from './data.js'
import { icon } from './icons.js'
import { mountAsk } from './ask.js'

const $ = (selector) => document.querySelector(selector)
const library = Boolean($('.library'))
const home = library ? '../' : './'
const github = 'https://github.com/VenusTZZ'
const entries = library ? data.notes : data.pulls
const repos = [...new Set(entries.map((p) => p.repo))]
const count = (repo) => entries.filter((p) => p.repo === repo).length
repos.sort((a, b) => count(b) - count(a))
const query = new URLSearchParams(location.search)
let repo = repos.includes(query.get('repo')) ? query.get('repo') : repos[0]
let status = 'all'
let zh = false
try {
  zh = localStorage.getItem('lang') === 'zh'
} catch {}
const t = (en, cn) => (zh ? cn : en)
const esc = (text) =>
  String(text)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
const external = 'target="_blank" rel="noopener noreferrer"'
const label = (r) =>
  ({ 'Ascend/docs': 'Ascend Docs', 'cosdt-ci-test/text-generation-inference': 'TGI' })[r] || r.split('/')[1]
const noteUrl = (note) => home + 'notes/' + (zh || !note.hrefEn ? note.href : note.hrefEn)
const states = () => ({
  all: t('All statuses', '全部状态'),
  merged: t('Merged', '已合并'),
  open: t('Open', '开放中'),
  closed: t('Closed', '已关闭'),
})

function updateThemeButton() {
  const light = document.documentElement.dataset.theme === 'light'
  const button = $('#theme')
  button.innerHTML = icon(light ? 'moon' : 'sun')
  button.title = light ? t('Switch to dark mode', '切换到黑夜模式') : t('Switch to light mode', '切换到白天模式')
  button.setAttribute('aria-label', button.title)
}

function toggleTheme(event) {
  const root = document.documentElement
  const apply = () => {
    root.dataset.theme = root.dataset.theme === 'light' ? 'dark' : 'light'
    updateThemeButton()
    try {
      localStorage.setItem('venus-theme', root.dataset.theme)
    } catch {}
  }
  if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) {
    apply()
    return
  }

  // Anchor both pointer and keyboard transitions to the centre of the icon.
  const button = event.currentTarget
  const { left, top, width, height } = button.getBoundingClientRect()
  root.style.setProperty('--theme-origin', `${left + width / 2}px ${top + height / 2}px`)
  const transition = document.startViewTransition(apply)

  // Some browsers hit-test the transition snapshot instead of the button.
  const repeat = ({ target, clientX, clientY }) => {
    if (target !== root) return
    const box = button.getBoundingClientRect()
    if (clientX >= box.left && clientX <= box.right && clientY >= box.top && clientY <= box.bottom) {
      button.click()
    }
  }
  root.addEventListener('click', repeat)
  transition.finished.finally(() => root.removeEventListener('click', repeat))
}

function restoreTheme() {
  try {
    document.documentElement.dataset.theme = localStorage.getItem('venus-theme') === 'light' ? 'light' : 'dark'
  } catch {}
  updateThemeButton()
}
window.addEventListener('pageshow', (event) => {
  if (event.persisted) restoreTheme()
})
window.addEventListener('storage', (event) => {
  if (event.key === 'venus-theme' || event.key === null) restoreTheme()
})

function shell() {
  document.documentElement.lang = t('en', 'zh-CN')
  document.title = library
    ? t('Interactive notes', '交互笔记') + ' · Venus'
    : 'Venus · ' + t('Engineering Journal', '技术手记')
  document.querySelectorAll('[data-en]').forEach((el) => {
    el.textContent = t(el.dataset.en, el.dataset.zh)
  })
  $('header').innerHTML = `
    <a class="brand" href="${home}"><img src="${home}venus.svg" alt="">Venus</a>
    <nav>
      <a class="home-link ${library ? '' : 'active'}" href="${home}">${t('Home', '首页')}</a>
      <a href="${library ? home : ''}#pulls">${t('Pull requests', '开源贡献')}</a>
      <a class="${library ? 'active' : ''}" href="${home}notes/">${t('Notes', '笔记')}</a>
    </nav>
    <button id="lang">${icon('globe')}${t('中文', 'EN')}</button>
    <button id="theme" type="button"></button>
    <a class="github" href="${github}" ${external} aria-label="GitHub">${icon('github')}<span>GitHub</span>${icon('out')}</a>`
  updateThemeButton()
  $('#theme').onclick = toggleTheme
  $('#lang').onclick = () => {
    zh = !zh
    try {
      localStorage.setItem('lang', t('en', 'zh'))
    } catch {}
    render()
    updateAsk()
    $('#lang').focus({ preventScroll: true })
  }
  $('footer').innerHTML =
    `<span>© 2026 Venus</span><span>${t('Selected repositories', '收录仓库')} · ${data.asOf}</span>`
  if (!library) {
    $('.stats').innerHTML = Object.entries(states())
      .map(
        ([key, name]) =>
          `<span class="${key}"><b>${key === 'all' ? data.pulls.length : data.pulls.filter((p) => p.state === key).length}</b> ${key === 'all' ? t('Total', '个 PR') : name}</span>`,
      )
      .join('')
  }
}

function filters() {
  const primary = repos.slice(0, 4)
  const other = repos.slice(4)
  const more = other.includes(repo) ? esc(label(repo)) : t('More projects', '更多项目')
  const select = (id, caption, options) => `<label class="select" id="${id}">
    ${id === 'status' ? icon('filter') : ''}<span>${caption}</span>${icon('chevron')}
    <select aria-label="${id === 'status' ? t('Status', '状态') : t('Project', '项目')}">${options}</select></label>`
  $('.projects').innerHTML =
    primary
      .map(
        (r) =>
          `<button aria-pressed="${repo === r}" data-repo="${esc(r)}" title="${esc(r)}">${esc(label(r))}<small>${count(r)}</small></button>`,
      )
      .join('') +
    (other.length
      ? select(
          'more',
          more,
          '<option disabled ' +
            (other.includes(repo) ? '' : 'selected') +
            '>' +
            t('More projects', '更多项目') +
            '</option>' +
            other
              .map(
                (r) =>
                  `<option value="${esc(r)}" ${repo === r ? 'selected' : ''}>${esc(r)} (${count(r)})</option>`,
              )
              .join(''),
        )
      : '') +
    (library
      ? ''
      : select(
          'status',
          states()[status],
          Object.entries(states())
            .map(
              ([key, name]) =>
                `<option value="${key}" ${status === key ? 'selected' : ''}>${name}</option>`,
            )
            .join(''),
        ))
  const choose = (r) => {
    repo = r
    status = 'all'
    const url = new URL(location.href)
    url.searchParams.set('repo', repo)
    history.replaceState(null, '', url)
    filters()
    results()
    $('.projects [aria-pressed="true"], #more select')?.focus({ preventScroll: true })
  }
  document.querySelectorAll('.projects [data-repo]').forEach((el) => {
    el.onclick = () => choose(el.dataset.repo)
  })
  if ($('#more')) {
    $('#more').classList.toggle('selected', other.includes(repo))
    $('#more select').onchange = (e) => choose(e.target.value)
  }
  if (!library)
    $('#status select').onchange = (e) => {
      status = e.target.value
      $('#status span').textContent = states()[status]
      results()
    }
}

function pull(p) {
  const note = data.notes.find((n) => n.repo === p.repo && Number(n.pr) === p.number)
  const title = t(p.en || p.title, p.zh || p.title)
  const summary = t(p.summary, p.summaryZh) || ''
  const url = 'https://github.com/' + p.repo + '/pull/' + p.number
  return `<article>
    <div class="meta"><span class="${p.state}">${states()[p.state]}</span><code>#${p.number}</code><time>${p.date}</time></div>
    <div class="text"><h3><a href="${esc(url)}" ${external}>${esc(title)}</a></h3><p>${esc(summary)}</p></div>
    <div class="links">${note ? `<a class="read" href="${esc(noteUrl(note))}" ${external}>${icon('book')}${t('Note', '原理图解')}</a>` : ''}
    <a href="${esc(url)}" aria-label="GitHub #${p.number}" ${external}>${icon('out')}</a></div>
  </article>`
}

function card(n) {
  const tags = t(n.tagsEn.length ? n.tagsEn : n.tags, n.tags)
  return `<a class="card" href="${esc(noteUrl(n))}" ${external}>
    <div>${icon('book')} ${esc(n.repo.split('/')[1])} · ${esc(n.pr ? '#' + n.pr : n.badge || t('Topic', '专题'))} ${icon('out')}</div>
    <h3>${esc(t(n.titleEn || n.title, n.title))}</h3>
    <p>${esc(t(n.descriptionEn || n.description, n.description))}</p>
    <div class="tags">${tags
      .slice(0, 4)
      .map((tag) => `<small>${esc(tag)}</small>`)
      .join('')}</div></a>`
}

function results() {
  const current = entries.filter((p) => p.repo === repo && (status === 'all' || status === p.state))
  $('#results').innerHTML =
    current.map(library ? card : pull).join('') ||
    `<p class="empty">${t('No matching pull requests in this repository.', '此仓库没有符合该状态的 PR。')}</p>`
  if (!library)
    $('.end').innerHTML =
      `<a href="https://github.com/${esc(repo)}/pulls?q=is%3Apr+author%3AVenusTZZ" ${external}>${esc(repo)} ${icon('out')}</a><span>${current.length} PRs</span>`
}
function render() {
  shell()
  filters()
  results()
}
document.querySelectorAll('i[data-icon]').forEach((el) => {
  el.outerHTML = icon(el.dataset.icon)
})
render()
const updateAsk = mountAsk({ data, home, label, t })
