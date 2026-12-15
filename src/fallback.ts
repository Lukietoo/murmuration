import { githubLink, h, titleBlock } from './ui/dom';

export type FallbackReason = 'unsupported' | 'failed';

const NOTES: Record<FallbackReason, string> = {
  unsupported: 'Your browser can’t run WebGPU, so here’s a recording. Try Chrome, Edge or Safari 26+.',
  failed: 'WebGPU didn’t start on this device, so here’s a recording. Try Chrome, Edge or Safari 26+.',
};

function mediaUrl(file: string): string {
  // Absolute, because the URL also lands in a CSS custom property, where relative URLs are ambiguous.
  return new URL(`${import.meta.env.BASE_URL}media/${file}`, document.baseURI).href;
}

/**
 * No-WebGPU path: a looping recording of the simulation. Layered so it still looks deliberate when
 * files are missing: the dusk gradient, the poster over it, and the video over both.
 */
export function showFallback(reason: FallbackReason): void {
  const video = h('video', { 'aria-label': 'Recording of the murmuration simulation' });
  // Properties, not just attributes: autoplay policies check the live `muted` state.
  video.muted = true;
  video.defaultMuted = true;
  video.loop = true;
  video.autoplay = true;
  video.playsInline = true;
  video.poster = mediaUrl('poster.jpg');
  video.src = mediaUrl('fallback.mp4');
  // Without a playable file, drop the element rather than risk a broken-video placeholder.
  video.addEventListener('error', () => video.remove());

  const root = h(
    'div',
    { class: 'fallback' },
    video,
    titleBlock('a million starlings, flocking on the GPU'),
    h('p', { class: 'panel note' }, NOTES[reason]),
    githubLink(),
  );
  root.style.setProperty('--poster', `url("${mediaUrl('poster.jpg')}")`);
  document.body.append(root);
  // Blocked autoplay (e.g. iOS Low Power Mode) just leaves the poster showing.
  video.play().catch(() => undefined);
}

/** The GPU device was lost mid-flight (driver reset, sleep, eviction): offer a reload. */
export function showDeviceLost(): void {
  const reload = h('button', { class: 'toggle', type: 'button' }, 'Reload');
  reload.addEventListener('click', () => location.reload());
  const dialog = h(
    'div',
    { class: 'lost', role: 'alertdialog', 'aria-modal': 'true', 'aria-labelledby': 'lost-title', 'aria-describedby': 'lost-text' },
    h(
      'div',
      { class: 'panel' },
      h('h2', { id: 'lost-title' }, 'the GPU stepped away'),
      h('p', { id: 'lost-text' }, 'The graphics driver reset or reclaimed the GPU, so the flock stopped. Reloading brings it back.'),
      reload,
    ),
  );
  document.body.append(dialog);
  reload.focus();
}
