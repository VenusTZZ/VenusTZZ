// Refresh only public metadata. Hand-written copy lives in abstracts.json.
import { writeFile } from 'node:fs/promises'

const pulls = []
for (let page = 1; ; page++) {
  const url = new URL('https://api.github.com/search/issues')
  url.search = new URLSearchParams({
    q: 'author:VenusTZZ is:public is:pr',
    sort: 'created',
    order: 'desc',
    per_page: 100,
    page,
  })
  const res = await fetch(url)
  if (!res.ok) throw Error('GitHub search: ' + res.status)
  const { items, total_count, incomplete_results } = await res.json()
  if (!items.length || incomplete_results || total_count > 1000) throw Error('Incomplete GitHub results')
  for (const item of items) {
    const repo = new URL(item.html_url).pathname.split('/').slice(1, 3).join('/')
    pulls.push({
      repo,
      number: item.number,
      date: item.created_at.slice(0, 10),
      state: item.pull_request.merged_at ? 'merged' : item.state,
      title: item.title.trim(),
    })
  }
  if (pulls.length === total_count) break
}
if (new Set(pulls.map((p) => p.repo + '#' + p.number)).size !== pulls.length) throw Error('Duplicate PR')
const asOf = new Date().toISOString().slice(0, 10)
await writeFile(
  new URL('../content/pulls.json', import.meta.url),
  JSON.stringify({ asOf, pulls }, null, 2) + '\n',
)
console.log('Updated', pulls.length, 'public PRs. Review new entries in content/abstracts.json.')
