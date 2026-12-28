const paths = {
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5',
  moon: 'M20.8 14A9 9 0 0 1 10 3.2 9 9 0 1 0 20.8 14Z',
  newChat: 'M7 19H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-7l-5 3zM8 11h8m-4-4v8',
  back: 'M20 12H4m7-7-7 7 7 7',
  close: 'M5 5l14 14M19 5 5 19',
  plus: 'M4 12h16M12 4v16',
  send: 'M12 20V4m-7 7 7-7 7 7',
  down: 'M12 4v16m-7-7 7 7 7-7',
  out: 'M5 19 19 5M6 5h13v13',
  right: 'M4 12h16m-7-7 7 7-7 7',
  chevron: 'm6 9 6 6 6-6',
  book: 'M12 6Q7 2 2 4v15q5-2 10 1 5-3 10-1V4q-5-2-10 2v14',
  globe: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M2 12h20M12 2q-9 10 0 20 9-10 0-20',
  pr: 'M7 5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M4.5 7.5v9M7 19a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M21 19a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M18.5 16.5V9q0-4-4-4H11m3-3-3 3 3 3',
  filter: 'M3 7h6m4 0h8M3 17h11m4 0h3M9 4v6m9 4v6',
  grid: 'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z',
  github:
    'M9 22v-3.5C5 20 5 16 3 16m12 6v-3.5q0-1.6-1-2.4c4-.5 7-2 7-7q0-2-2-4 .7-1.7-.2-3.5-1.8 0-4.2 1.6-2.6-.7-5.2 0Q7 1.6 5.2 1.6 4.3 3.4 5 5.1 3 7 3 9.1c0 5 3 6.5 7 7q-1 .8-1 2.4',
}
export function icon(name) {
  return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`
}

// A small cutting from the tree, with the midribs cut into the leaves.
export const sprig = `<svg class="sprig" aria-hidden="true" viewBox="0 0 44 44" fill="currentColor">
  <path d="M3 40Q14 28 21 22T39 6C30 19 18 23 4 42Z"/>
  <path d="M12 31C12 20 3 21 7 9C10 16 18 16 12 31ZM19 24C23 17 13 12 22 3C21 10 29 12 19 24ZM28 17Q30 5 42 4Q40 13 28 17Z"/>
  <path d="M11 32C19 26 24 36 33 30Q26 41 11 32ZM21 23C29 17 34 23 42 18Q34 29 21 23Z"/>
  <path d="M12 28L9 17M20 21L22 11M30 15L39 7M15 32L27 33M24 23L35 22" fill="none" stroke="var(--bg)" stroke-width=".9"/>
</svg>`
