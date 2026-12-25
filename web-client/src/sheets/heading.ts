/** A sheet whose title follows from what it found. The seam gives one fixed title (request B5), so the frame's heading is found from inside. */
export function retitle(root: HTMLElement, title: string): void {
  const heading = root.closest('[data-sheet]')?.querySelector('h2')
  if (heading && heading.textContent !== title) heading.textContent = title
}

/** Another sheet, such as the method of a number, lies on top of this one. */
export const covered = (root: HTMLElement): boolean => root.closest('[hidden]') !== null
