import { createServer } from 'node:http'
import { readFile, stat } from 'node:fs/promises'
import { watch } from 'node:fs'
import { extname, resolve, sep } from 'node:path'
import { build } from './build.mjs'

if (!process.argv.includes('--preview')) {
  build()
  let timer
  for (const dir of ['site', 'content']) {
    watch(dir, { recursive: true }, () => {
      clearTimeout(timer)
      timer = setTimeout(() => {
        try {
          build()
        } catch (error) {
          console.error(error)
        }
      }, 80)
    })
  }
}

const types = {
  '.html': 'text/html',
  '.svg': 'image/svg+xml',
  '.css': 'text/css',
  '.js': 'text/javascript',
}
const port = Number(process.env.PORT || 4173)
createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost')
    const path = decodeURIComponent(url.pathname).replace(/^\/VenusTZZ(?=\/|$)/, '')
    let file = resolve('dist', '.' + (path || '/'))
    if (file !== resolve('dist') && !file.startsWith(resolve('dist') + sep)) throw Error()
    if ((await stat(file)).isDirectory()) {
      if (!url.pathname.endsWith('/'))
        return res.writeHead(301, { Location: url.pathname + '/' + url.search }).end()
      file += '/index.html'
    }
    const body = await readFile(file)
    res.writeHead(200, {
      'Content-Type': (types[extname(file)] || 'application/octet-stream') + '; charset=utf-8',
      'Cache-Control': 'no-store',
    })
    res.end(body)
  } catch {
    res.writeHead(404).end('Not found')
  }
}).listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${port}/VenusTZZ/`))
