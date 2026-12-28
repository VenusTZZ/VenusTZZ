// Answers only cite records in the public snapshot. A topic can span several PRs.
const topics = [
  [/autotp|gpt.?bigcode|多查询|multi.query|空分片|empty shard/, [8962]],
  [/kv ?cache|kv ?缓存|rope\b|旋转位置|qwen|解码|decode/, [8776]],
  [/zero\+\+|hpz|qgz|量化通信|quantized communication|fusedlion/, [8627]],
  [/zero[ -]?3|冻结|frozen|nontrainable/, [8995, 9305]],
  [/hybrid ?engine/, [8933, 8980]],
  [/graph.harvesting|空图|empty graph/, [8605]],
  [/graph ?capture|图捕获|图操作|执行图|重放|replay/, [8933, 8605, 8980]],
  [/triton/, [8868, 9065]],
  [/adam|偏差校正|bias correction/, [9385]],
  [/梯度同步|梯度归约|梯度累积|gradient accumulation|all.reduce/, [9064]],
  [/c\+\+|编译|compiler/, [8816, 9041]],
  [/反量化|dequant|lamb/, [9043, 8627]],
  [/越界|out.of.bounds/, [9307]],
  [/量化|quantiz|int[48]/, [8995, 8627, 9305, 9307, 9043]],
  [/\bzero\b/, [8627, 8995, 9064, 9305]],
]

// Short answers distilled from the linked DeepSpeed walkthroughs.
const explanations = {
  8605: [
    'An empty graph could replay successfully while skipping gradient clipping and weight updates. I implemented capture and replay on the NPU so those kernels actually run.',
    '当时 NPU 重放的是一张空图。训练没有报错，梯度裁剪和权重回写却被跳过了。我补上了 NPU 的图捕获和重放，让这些短内核真正执行。',
  ],
  8627: [
    'ZeRO++ can send weights in INT8 and gradients in INT4. I implemented the quantizer and fused Lion and LAMB optimizers in PyTorch for Ascend, matching the CUDA bit layout.',
    'ZeRO++ 可以用 INT8 传权重、用 INT4 传梯度。我在昇腾上用 PyTorch 实现了量化器和融合版 Lion、LAMB 优化器，量化数据的位布局与 CUDA 对齐。',
  ],
  8776: [
    'Each new token used to trigger a copy of the entire KV history. I preallocated the cache in the layout the attention kernel needs. Decoding now writes just one new row. The 32k context test in the note measured a 2.4× decode speedup.',
    '以前每生成一个 token，都要重新拷贝整段 K/V 历史。我按注意力算子需要的布局提前分配缓存，解码时只写入新增的一行。笔记里的 32k 上下文测试中，解码速度提升到了原来的 2.4 倍。',
  ],
  8868: [
    'I split Triton dispatch into three decisions. Can this device run Triton? Does it support this particular kernel? If either check fails, which fallback should run?',
    '我把 Triton 算子分发拆成三步。先检查设备能不能运行 Triton，再检查具体内核是否可用，最后为不支持的情况选择备用实现。',
  ],
  8933: [
    'HybridEngine checked for CUDA by name, so it skipped NPUs even when they supported graph capture. I routed capture and replay through the accelerator interface to reduce repeated CPU kernel launches.',
    'HybridEngine 原来按 CUDA 设备名判断，支持图捕获的 NPU 也会被跳过。我让加速器接口负责捕获和重放，把重复的内核启动合成一次图重放。',
  ],
  8962: [
    'GPTBigCode shares one KV head across query heads. Splitting by that single head left some ranks empty. I split by query heads and kept a full K/V copy on each rank. Non-contiguous gradients go through a contiguous buffer before reduction.',
    'GPTBigCode 的多个查询头共用一个 KV 头。按这一个头切分，部分卡就拿不到数据。我改成按查询头切分，每张卡保留完整的 K/V。遇到不连续的梯度，先拷到连续缓冲区再做归约。',
  ],
  8995: [
    'Some frozen weights turned into zeros because quantization ran before the weights reached their partition. I cleared the padding and copied the actual values into place before quantizing them to INT8.',
    '权重还没拷进分区就开始量化，会让部分冻结权重悄悄变成零。修复后先清零填充区、拷入真实权重，再把它们量化成 INT8。',
  ],
}

const projects = [
  [/vllm/, 'vllm-project/vllm-ascend'],
  [/ascend[ /-]?docs|文档|documentation/, 'Ascend/docs'],
  [/\btgi\b|text.generation.inference|910b/, 'cosdt-ci-test/text-generation-inference'],
  [/deep[ -]?speed|\bds\b/, 'deepspeedai/DeepSpeed'],
]

const states = {
  merged: ['Merged', '已合并'],
  open: ['Open', '开放中'],
  closed: ['Closed', '已关闭'],
}

function statusOf(query) {
  if (/closed|关闭/.test(query)) return 'closed'
  if (
    /\bopen\b(?![ -](?:source|the|a |my|note|diagram))|unmerged|pending|not merged|未合|没(?:有)?合|待合|开放/.test(
      query,
    )
  )
    return 'open'
  if (/\bmerge[d]?\b|合并|合入/.test(query)) return 'merged'
}

const pageSize = 3
export function createGuide({ pulls, notes }) {
  const records = pulls.map((p) => ({
    ...p,
    note: notes.find((n) => n.repo === p.repo && Number(n.pr) === p.number),
  }))
  const entries = [...records, ...notes.filter((n) => !n.pr).map((note) => ({ repo: note.repo, note }))]
  const repos = [...new Set(pulls.map((p) => p.repo))]

  return function answer(input, previous = {}, zh = /[\u4e00-\u9fff]/.test(input)) {
    const q = input.normalize('NFKC').trim().toLowerCase()
    const t = (en, cn) => (zh ? cn : en)
    const result = (text, extra = {}) => ({ text, context: previous, ...extra })
    const unknown = () =>
      result(
        t(
          'I couldn’t find that in my public PRs or notes. Try a project, a PR number or a topic like AutoTP.',
          '收录的 PR 和笔记里没有找到这个内容。可以换个项目名、PR 编号或技术关键词，比如 AutoTP。',
        ),
        { suggest: true },
      )

    function detail(item, explain = false) {
      const { note, number, repo, state } = item
      const summary = t(item.summary, item.summaryZh) || item.title
      const explanation = note && t(note.descriptionEn || note.description, note.description)
      const prefix = number ? `${repo.split('/')[1]} #${number} · ${t(...states[state])}\n` : ''
      const copy = repo === 'deepspeedai/DeepSpeed' && note && explanations[number]
      let body = copy ? t(...copy) : explanation || summary
      if (copy && number === 8776 && /rope\b|旋转位置/.test(q)) {
        body = t(
          'The NPU decoder ignored the sequence offset and rotated every token as if it were at position zero. I restored the absolute position, corrected the rotation layout and cached the inverse frequencies.',
          '原来的 NPU 解码路径忽略了序列偏移，导致每个 token 都按位置 0 旋转。我让它使用正确的绝对位置，修正旋转配对方式，并缓存了逆频率。',
        )
      }
      if (explain && explanation)
        body =
          t('In the interactive note, you can explore the details. ', '图解中可以看到更具体的过程。') +
          explanation
      if (explain && !note) {
        body =
          t('I only have a short summary for this PR. ', '这条 PR 暂时只有摘要，还没有单独的图解。') + summary
      }
      return result(prefix + body, {
        item,
        related: !explain && copy && !/status/.test(q),
        context: { ...(previous.matches?.includes(item) ? previous : {}), item },
      })
    }

    function list(matches, offset = 0, noteOnly = false, intro = '') {
      if (!matches.length) return unknown()
      if (matches.length === 1) return detail(matches[0])
      const items = matches.slice(offset, offset + pageSize)
      const more = offset + items.length < matches.length
      const count = matches.length
      const merged = matches.filter((p) => p.state === 'merged').length
      const lead = noteOnly
        ? t(`I found ${count} interactive notes.`, `找到了 ${count} 篇交互笔记。`)
        : merged === count
          ? t(`All ${count} matching PRs were merged.`, `这 ${count} 个 PR 都已合并。`)
          : t(`I found ${count} PRs. ${merged} merged.`, `找到了 ${count} 个 PR，其中 ${merged} 个已合并。`)
      const range =
        more || offset
          ? t(
              ` Showing ${offset + 1}–${offset + items.length}.`,
              `这里是第 ${offset + 1}–${offset + items.length} 条。`,
            )
          : ''
      return result((intro || lead) + range, { items, more, context: { matches, offset, noteOnly } })
    }

    const project =
      repos.find((repo) => q.includes(repo.toLowerCase())) ||
      projects.find(([pattern]) => pattern.test(q))?.[1]
    const number = q.match(/(?:#|\bpr\s*#?|\/pull\/)\s*(\d+)\b|^(\d+)$|\b(\d{4,6})\b/)
    if (number) {
      const id = Number(number[1] || number[2] || number[3])
      const found = records.filter((p) => p.number === id && (!project || p.repo === project))
      return found.length === 1 ? detail(found[0], /有图|图解|note|diagram/.test(q)) : list(found)
    }
    const { matches, offset, item } = previous
    if (matches) {
      if (/^(?:more|next|show more|还有呢|还有吗|下一页|继续|更多)[?？!。 ]*$/.test(q)) {
        if (offset + pageSize >= matches.length)
          return result(t('That’s the last page.', '已经是最后一页了。'))
        return list(matches, offset + pageSize, previous.noteOnly)
      }
      const ordinal = q.match(/第\s*([一二三123])|\b(first|second|third)\b/)
      if (ordinal && !project) {
        const index =
          ['一', '二', '三', '1', '2', '3', 'first', 'second', 'third'].indexOf(ordinal[1] || ordinal[2]) % 3
        return matches[offset + index] ? detail(matches[offset + index]) : unknown()
      }
    }
    if (/联系|邮箱|contact|github profile|邮件|email/.test(q) || q === 'github') {
      return result(
        t('You can find my public work and profile on GitHub.', '可以在 GitHub 上查看我的主页和公开项目。'),
        { profile: true },
      )
    }
    if (
      /这棵树|树.*动|水瓶|金星|月亮|星星|果实|树上|网站.*做|怎么做的.*网站|\b(tree|planet|moon|pitcher|animation|website)\b/.test(q)
    ) {
      return result(
        t(
          'The tree grows stroke by stroke on a canvas. Brush the branches to shake leaves loose. Click the pitcher to grow a flower or Venus behind the tree to reveal Aquarius. Try /fruit to see merged PRs on the branches or /fireflies to light up the night. Type /help for more.',
          '这棵树是用 Canvas 一笔笔画出来的。划过树冠能拨动树枝、抖落树叶。点水瓶浇水开花，点金星看水瓶座。输入 /fruit 让已合并的 PR 结成果实，或用 /fireflies 唤出萤火虫。输入 /help 可以查看更多玩法。',
        ),
        { context: {} },
      )
    }
    const wantsNotes = /笔记|图解|原理图|有图|教程|演示|notes?\b|diagram|walkthrough|tutorial/.test(q)
    const state = statusOf(q)
    const inference = /推理|inference/.test(q) && (!project || project === 'deepspeedai/DeepSpeed')
    const topic = topics.find(([pattern]) => pattern.test(q))
    const pinned = /pin(?:ned)?[ _-]?memory|pinned host|锁页|页锁定|aclrtmallochost/.test(q)
    const npu = /昇腾|升腾|\bnpu\b|\bascend\b/.test(q) && (!project || project === 'deepspeedai/DeepSpeed')
    const swiglu = /swi[ -]?glu|silu|门控线性/.test(q)
    const parallel = /张量并行|tensor parallel/.test(q)
    const specific = project || topic || pinned || npu || swiglu || parallel || inference
    const followUp =
      /这个|它|这条|原理|详细|怎么修|合入了吗|合并了吗|状态|有图|diagram|\bit\b|details|tell me more|status|^(?:为什么|why|explain|(?:a |any )?note)\??$/.test(
        q,
      )
    if (!specific && item && followUp && !/哪些|所有|全部|\ball\b/.test(q)) {
      if (item.number && /状态|合入|合并|status|merged|closed|open/.test(q)) {
        return result(`#${item.number} · ${t(...states[item.state])}`, { item })
      }
      return detail(item, wantsNotes || /原理|详细|details|explain/.test(q))
    }
    const filterPrevious = state || (wantsNotes && /其中|这些|哪些有|of (those|these|them)/.test(q))
    if (!specific && matches && filterPrevious && !/全部|所有|\ball\b/.test(q)) {
      const subset = matches.filter((p) => (!state || p.state === state) && (!wantsNotes || p.note))
      return subset.length
        ? list(subset, 0, wantsNotes)
        : result(t('None of those entries match that filter.', '刚才这组结果中没有符合条件的条目。'))
    }

    if (
      !specific &&
      !state &&
      !wantsNotes &&
      /你好|嗨|你是谁|介绍.*自己|个人介绍|你的经历|你是做什么|关于你|关于我|项目|仓库|开源贡献|做过什么|做了什么|\b(hi|hello|hey|projects?|repos?|repositories|yourself|portfolio)\b|who are you|about venus|your experience|your work|what (do|have|did) you/.test(
        q,
      )
    ) {
      return result(
        t(
          `Hi, I’m Venus. This journal covers ${pulls.length} PRs in ${repos.length} repositories and ${notes.length} interactive notes. Pick a project to explore my work.`,
          `你好，我是 Venus。这里收录了我在 ${repos.length} 个仓库的 ${pulls.length} 个 PR 和 ${notes.length} 篇交互笔记。选一个项目，就能看到我做过的改动。`,
        ),
        { repos, context: {} },
      )
    }

    let pool = wantsNotes || swiglu ? entries.filter((p) => p.note) : records
    if (project) pool = pool.filter((p) => p.repo === project)
    if (state) pool = pool.filter((p) => p.state === state)
    const has = (entry, pattern) =>
      pattern.test(
        [entry.title, entry.zh, entry.en, entry.summary, entry.summaryZh, entry.note?.title].join(' '),
      )
    if (swiglu) pool = pool.filter((p) => has(p, /swiglu/i))
    else if (pinned) pool = pool.filter((p) => has(p, /锁页|pin.memory/i))
    else if (topic) {
      const ids = topic[1]
      pool = pool
        .filter((p) => p.repo === 'deepspeedai/DeepSpeed' && ids.includes(p.number))
        .sort((a, b) => ids.indexOf(a.number) - ids.indexOf(b.number))
    } else if (inference) pool = pool.filter((p) => has(p, /推理|inference/i))
    else if (parallel) pool = pool.filter((p) => has(p, /张量并行|tensor.parallel/i))
    else if (npu) pool = pool.filter((p) => has(p, /npu|昇腾|ascend/i))
    else if (
      !project &&
      !wantsNotes &&
      !state &&
      !/贡献|最新|最近|全部|\b(prs?|pull requests?|latest|recent|contributions?)\b/.test(q)
    ) {
      // Match less common API and operator names directly in the bilingual index.
      const terms = q.match(/[a-z][a-z0-9_]{2,}|[\u4e00-\u9fff]{2,}/g) || []
      const keywords = terms.filter(
        (w) =>
          !/^(the|how|what|can|you|for|and|did|about|tell|does|this|that|your|are|show|with|was|why|from|have|any|which|use|work|help|where|when|explain)$/.test(
            w,
          ),
      )
      pool = pool.filter((p) =>
        keywords.some((word) => has(p, new RegExp(/^[a-z]/.test(word) ? '\\b' + word + '\\b' : word, 'i'))),
      )
    }
    const recent = /最新|最近|\blatest\b|\brecent\b/.test(q)
    if (recent)
      pool = pool
        .slice()
        .sort((a, b) => (b.date || '').localeCompare(a.date || ''))
        .slice(0, 3)
    let intro = ''
    if (!state && !wantsNotes && !recent) {
      if (project === 'deepspeedai/DeepSpeed' && !topic && !pinned && !parallel && !npu && !inference) {
        intro = t(
          `My ${pool.length} DeepSpeed PRs cover training and inference. I worked on AutoTP sharding, ZeRO++ communication and KV cache reuse on Ascend.`,
          `我在 DeepSpeed 上的 ${pool.length} 个 PR 涉及训练和推理，包括 AutoTP 张量分片、ZeRO++ 量化通信，以及昇腾上的 KV 缓存复用。`,
        )
      } else if (pinned) {
        intro = t(
          'I worked on two ways to pin host memory on Ascend. One registers existing buffers with CANN. The other allocates pinned memory directly with aclrtMallocHost.',
          '我在昇腾上做过两种锁页内存方案。一种把现有缓冲区注册给 CANN，另一种直接用 aclrtMallocHost 分配锁页内存。',
        )
      } else if (npu && !topic) {
        intro = t(
          'On Ascend I worked on graph replay, optimizer kernels and inference. The examples include both single-device runs and multi-device communication.',
          '在昇腾上，我做过图重放、优化器算子和推理适配，覆盖单卡运行和多卡通信。',
        )
      }
    }
    return list(pool, 0, wantsNotes, intro)
  }
}
