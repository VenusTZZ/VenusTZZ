# PR 学习笔记 · 交互页目录

把一对中英文 HTML 交互页放进 `content/notes/<owner>/<repo>/`，例如 `content/notes/deepspeedai/DeepSpeed/`。 `/notes/` 索引会在**构建时自动收录**，不需要改代码。

首页根据仓库全名和 `note:pr` 匹配到 PR。独立专题请使用 `note:badge`，避免在正文中使用会被自动识别的 PR 编号。原有 DeepSpeed 笔记的旧地址会在构建时生成跳转页。

## 卡片元信息（可选）

在页面的 `<head>` 里加 `note:*` meta，索引页会优先使用它们；没写也能自动推断：

| meta | 说明 |
| --- | --- |
| `note:title` | 卡片标题，缺省取页面 `<h1>` |
| `note:description` | 一两句话的摘要，缺省取 `<h1>` 后的第一段 |
| `note:pr` | PR 号（纯数字），缺省从标题或正文里的 `PR #xxxx` 推断 |
| `note:badge` | 专题徽标；没有 PR 号时可用它代替 `#xxxx`，例如 `SwiGLU` |
| `note:series` | 内容来源元数据，例如 `DeepSpeed · ZeRO++` |
| `note:tags` | 标签，用竖线或逗号分隔 |
| `note:accent` | 卡片强调色，形如 `#4fd1a5`；缺省按文件名稳定取色 |

英文元信息缺失时回退到中文。发布前需要补齐英文 HTML 副本。

| meta | 说明 |
| --- | --- |
| `note:title:en` | 英文卡片标题 |
| `note:description:en` | 英文摘要 |
| `note:series:en` | 英文来源标签 |
| `note:tags:en` | 英文标签，用竖线或逗号分隔 |

示例：

```html
<meta name="note:pr" content="8627">
<meta name="note:series" content="DeepSpeed · ZeRO++">
<meta name="note:accent" content="#4fd1a5">
<meta name="note:tags" content="hpZ int8|qgZ int4|payload −50%">
<meta name="note:description" content="一两句话的摘要。">
<meta name="note:title:en" content="English card title">
<meta name="note:description:en" content="One or two sentences in English.">
```

## 中英文切换

`/notes/` 右上角的按钮在中文 / English 之间切换，选择存在 `localStorage.lang`，和首页共用。
交互页正文也有英文副本，命名规则是 `<slug>.en.html`，与中文版同目录；索引在英文模式下会链接到英文副本。

交互页右下角的切换按钮由共享的 `lang-switch.css` / `lang-switch.js` 提供：

```bash
node scripts/inject-lang-switch.mjs content/notes/deepspeedai/DeepSpeed/foo.html content/notes/deepspeedai/DeepSpeed/foo.en.html
```

完整翻译规范见 `guides/notes-i18n.md`。

## 排序与命名

- 有 `note:pr` 的按 PR 号从大到小排；没有的排在后面，按标题排序。
- 文件名建议用 ASCII slug（如 `npu-quant-comm.html`）；中文文件名也能用，链接会自动做 URL 编码。
