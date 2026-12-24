# Local development and publishing · 本地开发与发布

Use Node.js 20+ and Python 3 for the translation check. Run commands at the repository root.

```sh
npm run dev       # http://127.0.0.1:4173/VenusTZZ/ — refresh after edits
npm test          # Validate the archive and compare bilingual documents
npm run build     # Generate dist/
npm run preview   # Serve the last build
```

| Path | Purpose |
| --- | --- |
| [site/](../site/) | Home page, project filters, Canvas illustration and note index |
| [content/repositories.json](../content/repositories.json) | Repositories included in the public portfolio. |
| [content/pulls.json](../content/pulls.json) | GitHub snapshot for the selected repositories. Run `npm run sync` to refresh it. |
| [content/abstracts.json](../content/abstracts.json) | Handwritten bilingual titles and summaries, keyed by repository and PR number |
| [content/notes/](../content/notes/) | Paired HTML documents under `<owner>/<repo>/` |
| [scripts/](../scripts/) | Build, local server, GitHub sync and bilingual checks |

After syncing, review the diff and add copy for new PRs. A push to `master` runs the checks and publishes `dist/` through [GitHub Actions](../.github/workflows/deploy.yml).

[新增交互笔记](./notes.md) · [中英文翻译规范](./notes-i18n.md)
