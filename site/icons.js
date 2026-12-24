const paths = {
  down: 'M12 4v16m-6-6 6 6 6-6',
  out: 'M5 19 19 5M6 5h13v13',
  chevron: 'm6 9 6 6 6-6',
  book: 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  globe: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M2 12h20M12 2q-9 10 0 20 9-10 0-20',
  pr: 'M7 5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M4.5 7.5v9M7 19a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M21 19a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M18.5 16.5V9q0-4-4-4H11m3-3-3 3 3 3',
  replay: 'M3 4v6h6M3 10a9 9 0 1 1 1 7',
  repo: 'M4 18V5q0-2 2-2h13v18h-3M4 18q0-2 2-2h13M4 18q0 3 2 3h1M8 7h5M10 19v3l1.5-1 1.5 1v-3',
  filter: 'M3 7h6m4 0h8M3 17h11m4 0h3M9 4v6m9 4v6',
  stack: 'm2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',
  cube: 'm3 7 9-5 9 5v10l-9 5-9-5ZM3 7l9 5 9-5m-9 5v10',
  grid: 'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z',
  github:
    'M9 22v-3.5C5 20 5 16 3 16m12 6v-3.5q0-1.6-1-2.4c4-.5 7-2 7-7q0-2-2-4 .7-1.7-.2-3.5-1.8 0-4.2 1.6-2.6-.7-5.2 0Q7 1.6 5.2 1.6 4.3 3.4 5 5.1 3 7 3 9.1c0 5 3 6.5 7 7q-1 .8-1 2.4',
}
export function icon(name) {
  return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`
}
