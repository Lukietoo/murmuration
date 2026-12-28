import { describe, expect, it } from 'vitest';
import { recordingControls } from '../../src/ui/recording';

class Recorder extends EventTarget {
  paused = true;
  autoplay = false;
  plays = 0;
  reject = false;
  async play(): Promise<void> {
    ++this.plays;
    if (this.reject) throw new Error('autoplay blocked');
    this.paused = false;
    this.dispatchEvent(new Event('play'));
  }
  pause(): void {
    this.paused = true;
    this.dispatchEvent(new Event('pause'));
  }
}
class Button extends EventTarget {
  textContent = '';
  click(): void { this.dispatchEvent(new Event('click')); }
}
class Preference extends EventTarget {
  constructor(public matches: boolean) { super(); }
  set(value: boolean): void {
    this.matches = value;
    this.dispatchEvent(new Event('change'));
  }
}
const flush = async () => { await Promise.resolve(); await Promise.resolve(); };
function setup(reduce = false, blocked = false) {
  const video = new Recorder();
  video.reject = blocked;
  const button = new Button();
  const preference = new Preference(reduce);
  const controls = recordingControls(
    video as unknown as HTMLVideoElement,
    button as unknown as HTMLButtonElement,
    preference as unknown as MediaQueryList,
  );
  return { video, button, preference, controls };
}
describe('fallback recording controls', () => {
  it('plays automatically for visitors without a reduced-motion preference and pauses on request', async () => {
    const { video, button, controls } = setup();
    controls.start();
    await flush();
    expect(video.plays).toBe(1);
    expect(button.textContent).toBe('Pause recording');
    button.click();
    expect(video.paused).toBe(true);
    expect(button.textContent).toBe('Play recording');
  });
  it('does not start motion when requested; explicit play still works', async () => {
    const { video, button, controls } = setup(true);
    controls.start();
    expect(video.plays).toBe(0);
    expect(button.textContent).toBe('Play recording');
    button.click();
    await flush();
    expect(video.plays).toBe(1);
    expect(button.textContent).toBe('Pause recording');
  });
  it('offers a retry after blocked autoplay', async () => {
    const { video, button, controls } = setup(false, true);
    controls.start();
    await flush();
    expect(video.paused).toBe(true);
    expect(button.textContent).toBe('Play recording');
    video.reject = false;
    button.click();
    await flush();
    expect(video.paused).toBe(false);
    expect(button.textContent).toBe('Pause recording');
  });
  it('pauses on a changed reduced-motion preference and does not unexpectedly resume', async () => {
    const { video, button, preference, controls } = setup();
    controls.start();
    await flush();
    preference.set(true);
    expect(video.paused).toBe(true);
    expect(button.textContent).toBe('Play recording');
    preference.set(false);
    expect(video.plays).toBe(1);
    expect(video.paused).toBe(true);
  });
});
