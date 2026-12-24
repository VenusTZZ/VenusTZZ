<a href="https://venustzz.github.io/VenusTZZ/"><img src="assets/hero.jpg" width="100%" alt="Venus — Planting seeds in code. Developer and open source contributor."></a>

<p align="center">
  <a href="https://venustzz.github.io/VenusTZZ/"><b>Engineering journal</b></a>
  &nbsp; · &nbsp;
  <a href="https://venustzz.github.io/VenusTZZ/#pulls">Pull requests</a>
  &nbsp; · &nbsp;
  <a href="https://venustzz.github.io/VenusTZZ/notes/">Interactive notes · 交互笔记</a>
</p>

I work on AI infrastructure, mostly **DeepSpeed** and **Ascend NPUs**. I like questions that start with a small discrepancy. Why does a checkpoint restore change the next optimizer step? How can a graph replay finish successfully without running the work inside it?

I turn some of those investigations into bilingual, interactive notes. You can change an input, step through a failure, and compare the result with the fix.

## From pull request to working model

| Investigation | Try it in the browser | Source |
| --- | --- | --- |
| **Graph replay** | [Step through a frozen gradient norm](https://venustzz.github.io/VenusTZZ/notes/deepspeedai/DeepSpeed/npu-graph-interactive.en.html) and compare it with the real value. | [DeepSpeed #8605](https://github.com/deepspeedai/DeepSpeed/pull/8605) |
| **Tensor parallelism** | [Split GPTBigCode attention across ranks](https://venustzz.github.io/VenusTZZ/notes/deepspeedai/DeepSpeed/gptbigcode-autotp-pr8962.en.html) and see where an empty shard comes from. | [DeepSpeed #8962](https://github.com/deepspeedai/DeepSpeed/pull/8962) |
| **Inference** | [Inspect RoPE positions and KV cache growth](https://venustzz.github.io/VenusTZZ/notes/deepspeedai/DeepSpeed/npu-inference-fix.en.html) during decoding. | [DeepSpeed #8776](https://github.com/deepspeedai/DeepSpeed/pull/8776) |
| **Quantization** | [Trace low-bit communication](https://venustzz.github.io/VenusTZZ/notes/deepspeedai/DeepSpeed/npu-quant-comm.en.html) through ZeRO++ on Ascend. | [DeepSpeed #8627](https://github.com/deepspeedai/DeepSpeed/pull/8627) |

[All eight notes in English and Chinese →](https://venustzz.github.io/VenusTZZ/notes/)

## Open source

**42 public pull requests** across **8 repositories** as of 2026-12-24. Of these, **33** were merged, **5** were open and **4** were closed without merging. [Check current activity on GitHub ↗](https://github.com/pulls?q=is%3Apr+is%3Apublic+author%3AVenusTZZ)

| Repository | PRs | Focus |
| --- | ---: | --- |
| [deepspeedai/DeepSpeed](https://venustzz.github.io/VenusTZZ/?repo=deepspeedai/DeepSpeed#pulls) | 19 | Optimizers, host memory, distributed training, Triton and inference |
| [Ascend/Ascend-CI](https://venustzz.github.io/VenusTZZ/?repo=Ascend/Ascend-CI#pulls) | 13 | Upstream test coverage, NPU runners and nightly audits |
| [cosdt-ci-test/workflows](https://venustzz.github.io/VenusTZZ/?repo=cosdt-ci-test/workflows#pulls) | 3 | TGI quick-start checks and documentation tracking |
| [sfc-gh-truwase/DeepSpeedExamples](https://venustzz.github.io/VenusTZZ/?repo=sfc-gh-truwase/DeepSpeedExamples#pulls) | 2 | Activation offload and pin-memory benchmarks |
| [Ascend/docs](https://venustzz.github.io/VenusTZZ/?repo=Ascend/docs#pulls) | 2 | TGI examples and continuous verification |
| [cosdt-ci-test/text-generation-inference](https://venustzz.github.io/VenusTZZ/?repo=cosdt-ci-test/text-generation-inference#pulls) | 1 | Single-device inference and multi-device HCCL on Ascend 910B |
| [sfc-gh-truwase/DeepSpeed](https://venustzz.github.io/VenusTZZ/?repo=sfc-gh-truwase/DeepSpeed#pulls) | 1 | Pinned offload measurements on Ascend |
| [vllm-project/vllm-ascend](https://venustzz.github.io/VenusTZZ/?repo=vllm-project/vllm-ascend#pulls) | 1 | A proposed benchmark workflow for NPU pinning |

## Inside the journal

The tree grows from seeded curves drawn on Canvas. Native SVG charts show the measurements in the notes. The site ships static HTML, CSS and JavaScript, with no framework, package install or live GitHub request on page load.

<details>
<summary><b>Local development and publishing · 本地开发与发布</b></summary>

Use Node.js 20+ and Python 3 for the translation check. Run commands at the repository root.

```sh
npm run dev       # http://127.0.0.1:4173/VenusTZZ/ — refresh after edits
npm test          # Validate the archive and compare bilingual documents
npm run build     # Generate dist/
npm run preview   # Serve the last build
```

| Path | Purpose |
| --- | --- |
| [site/](site/) | Home page, project filters, Canvas illustration and note index |
| [content/pulls.json](content/pulls.json) | Dated public GitHub snapshot. Run `npm run sync` to refresh it. |
| [content/abstracts.json](content/abstracts.json) | Handwritten bilingual titles and summaries, keyed by repository and PR number |
| [content/notes/](content/notes/) | Paired HTML documents under `<owner>/<repo>/` |
| [scripts/](scripts/) | Build, local server, GitHub sync and bilingual checks |

After syncing, review the diff, add copy for new PRs and refresh the dated figures above. A push to `master` runs the checks and publishes `dist/` through [GitHub Actions](.github/workflows/deploy.yml).

[新增交互笔记](guides/notes.md) · [中英文翻译规范](guides/notes-i18n.md)

</details>
