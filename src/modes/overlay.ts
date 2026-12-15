import { h } from '../ui/dom';

/** One-line status readout for ?bench and ?record, where the stats line normally sits. */
export function createStatus(): (text: string) => void {
  const line = h('p', { class: 'panel mode-status', role: 'status' });
  document.body.append(line);
  return (text) => {
    line.textContent = text;
  };
}
