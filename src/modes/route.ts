/** URL routing: the live page by default, `?bench`, or `?record=fallback|gif|poster`. */

export type RecordKind = 'fallback' | 'gif' | 'poster';

export type Route =
  | { kind: 'live'; count: number | null }
  | { kind: 'bench' }
  | { kind: 'record'; record: RecordKind; count: number | null };

/** Canvas backing size of each recording in pixels (recordings always run at DPR 1). */
export const RECORD_SIZES: Readonly<Record<RecordKind, readonly [number, number]>> = {
  fallback: [1280, 720],
  gif: [720, 405],
  poster: [1600, 900],
};

function isRecordKind(value: string): value is RecordKind {
  return Object.hasOwn(RECORD_SIZES, value);
}

/** `?count=N` pins the bird count (and skips auto-tuning on the live page). */
function parseCount(raw: string | null): number | null {
  const n = Number(raw);
  return raw !== null && Number.isInteger(n) && n > 0 ? n : null;
}

export function parseRoute(search: string): Route {
  const params = new URLSearchParams(search);
  const count = parseCount(params.get('count'));
  if (params.has('bench')) return { kind: 'bench' };
  const record = params.get('record');
  if (record !== null && isRecordKind(record)) return { kind: 'record', record, count };
  return { kind: 'live', count };
}
