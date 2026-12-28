// Northern meteorological seasons, using the visitor's local calendar.
export const seasons = ['spring', 'summer', 'autumn', 'winter']
export function currentSeason(date = new Date()) {
  return seasons[Math.floor(((date.getMonth() + 10) % 12) / 3)]
}

// Meeus, Astronomical Algorithms §48. Approximate geocentric phase, independent
// of the observer. Angle 0 is new, increasing through first quarter to full.
export function lunarPhase(ms = Date.now()) {
  const rad = Math.PI / 180
  const t = (ms - Date.UTC(2000, 0, 1, 12)) / (36525 * 86400000)
  const d = (297.8501921 + 445267.1114034 * t - 0.0018819 * t ** 2) * rad
  const sun = (357.5291092 + 35999.0502909 * t - 0.0001536 * t ** 2) * rad
  const moon = (134.9633964 + 477198.8675055 * t + 0.0087414 * t ** 2) * rad
  const { sin, cos, PI } = Math
  const angle =
    d +
    rad *
      (6.289 * sin(moon) -
        2.1 * sin(sun) +
        1.274 * sin(2 * d - moon) +
        0.658 * sin(2 * d) +
        0.214 * sin(2 * moon) +
        0.11 * sin(d))
  return {
    index: ((Math.round((angle * 4) / PI) % 8) + 8) % 8,
    waxing: sin(angle) >= 0,
    fraction: (1 - cos(angle)) / 2,
  }
}

export const actions = [
  ['water', 'Water the tree', '给树浇水', /^(?:给树|给小树|给树根)?浇水$/],
  ['bloom', 'Make the tree bloom', '让树开花', /^(开花|让小树开花|bloom|flowers)$/],
  [
    'aquarius',
    'Connect the stars',
    '点亮水瓶座',
    /^(水瓶座|看看水瓶座|星座|金星|金星相位|venus phase|月相|moon phase|constellation)$/,
  ],
  [
    'meteor',
    'Watch a meteor shower',
    '看一场流星雨',
    /^(流星雨?|我想看流星雨?|看流星雨?|meteor shower|shooting stars?|stars)$/,
  ],
  ['fruit', 'Show PR fruit', '看看 PR 果实', /^(果实|看看果实|pr果实|fruits?)$/],
  ['fireflies', 'Fireflies', '萤火虫', /^(我想看萤火虫|firefly)$/],
  ['butterflies', 'Butterflies', '蝴蝶', /^(我想看蝴蝶|butterfly)$/],
  ['leaves', 'Falling leaves', '落叶', /^(吹落树叶|吹风|wind)$/],
  ['spring', 'Spring', '春天', /^春季?$/],
  ['summer', 'Summer', '夏天', /^夏季?$/],
  ['autumn', 'Switch to autumn', '切换到秋天', /^(秋季?|秋天|fall)$/],
  ['winter', 'Winter', '冬天', /^(冬季?|下雪|snow)$/],
  ['auto', 'Use current season', '恢复自然季节', /^(自动|恢复季节|自动季节|跟随季节|season by date)$/],
  ['day', 'Light mode', '切换到白天', /^(白天模式|白天|light|day mode)$/],
  ['night', 'Dark mode', '切换到黑夜', /^(黑夜模式|夜晚|黑夜|晚上|dark|night mode)$/],
  ['pulls', 'Browse pull requests', '浏览 PR', /^(打开|查看|带我看)\s*(pr|开源贡献)$/],
  ['notes', 'Browse notes', '打开交互笔记', /^(打开笔记|去看笔记|浏览笔记|open notes)$/],
  ['tour', 'Tour the homepage', '带我参观主页', /^(带我参观|带我参观一下|参观|take a tour|show me around)$/],
]

const featured = ['meteor', 'bloom', 'autumn', 'auto', 'tour']
export const featuredActions = featured.map((id) => actions.find(([key]) => key === id))
export const moreActions = actions.filter(([key]) => !featured.includes(key))

export function gardenAction(input, shortcut = false) {
  const q = input
    .normalize('NFKC')
    .trim()
    .toLowerCase()
    .replace(/^\/\s*/, '')
    .replace(/^(请|帮我|please )/, '')
    .replace(/^(切换到|切换成|switch to )/, '')
    .replace(/[!。！]+$/, '')
  if (['help', 'garden', 'commands', '帮助', '你有什么秘密', '你有什么秘密?'].includes(q)) return 'help'
  // Plain “notes” and “pulls” are questions for the guide, not navigation.
  const slash = shortcut || /^[/／]/.test(input.trim())
  if (q === '彩蛋' || (slash && q === 'eggs')) return 'eggs'
  if (slash && (q === 'venus' || q === 'moon')) return 'aquarius'
  return actions.find(
    ([key, en, zh, alias]) =>
      (q === key && (slash || !['notes', 'pulls'].includes(key))) ||
      q === en.toLowerCase() ||
      q === zh.toLowerCase() ||
      alias.test(q),
  )?.[0]
}
