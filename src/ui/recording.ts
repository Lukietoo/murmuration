/** Connect an explicit play/pause button to a fallback recording.
 * Keep the control usable when browser autoplay is blocked, and do not
 * initiate motion for visitors who have requested reduced motion.
 */
export function recordingControls(
  video: HTMLVideoElement,
  button: HTMLButtonElement,
  motion: MediaQueryList,
): { start: () => void } {
  let pending = false;
  const sync = () => {
    button.textContent = video.paused ? 'Play recording' : 'Pause recording';
  };
  const play = async () => {
    if (pending) return;
    pending = true;
    try {
      await video.play();
    } catch {
      // Autoplay may be denied. The user can start it via the same button.
    } finally {
      pending = false;
      sync();
    }
  };
  button.addEventListener('click', () => {
    if (video.paused) void play();
    else video.pause();
  });
  video.addEventListener('play', sync);
  video.addEventListener('pause', sync);
  video.addEventListener('ended', sync);
  motion.addEventListener('change', () => {
    if (motion.matches) {
      video.autoplay = false;
      video.pause();
    }
    // Do not restart on a preference change or after a deliberate pause.
    sync();
  });
  sync();
  return {
    start: () => {
      if (!motion.matches) void play();
    },
  };
}
