export type Piece = { id: string; kind: string; title: string; maker: string; date: string; source: string; w: number; h: number; image: string };
export type Choice = "a" | "b" | "both" | "neither";
export type GridEvent = { type: "grid"; shown: string[]; liked: string[] };
export type PairEvent = { type: "pair"; a: string; b: string; choice: Choice; check: boolean; guess: number };
export type TasteEvent = GridEvent | PairEvent;
export type Weights = Record<string, number>;
export type Screen = { type: "grid"; items: Piece[]; ms: number } | { type: "pair"; items: [Piece, Piece]; check: boolean; guess: number; ms: number };
export type Recommendation = Piece & { because: Piece };
export type Profile = { sides: Piece[][]; loose: Piece[]; recommendations: Recommendation[]; map: number[]; sure: number; ms: number };
export type MapPoints = { points: [number, number][]; ids: string[] };

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`The server answered ${r.status}`);
  return r.json();
}
const preload = (items: Piece[]) => items.forEach((p) => { new Image().src = p.image; });

/* While someone looks at a pair we already fetch the screen that follows each likely answer, photos included. */
const cache = new Map<string, Promise<Screen>>();
export function nextScreen(seed: number, events: TasteEvent[], weights: Weights): Promise<Screen> {
  const key = JSON.stringify([seed, events, weights]);
  let hit = cache.get(key);
  if (!hit) {
    hit = post<Screen>("/api/next", { seed, events, weights }).then((s) => (preload(s.items), s));
    hit.catch(() => cache.delete(key));
    cache.set(key, hit);
    if (cache.size > 40) cache.delete(cache.keys().next().value!);
  }
  return hit;
}
export const getProfile = (seed: number, events: TasteEvent[], weights: Weights, kind: string | null) => post<Profile>("/api/profile", { seed, events, weights, kind });
export const getMap = () => fetch("/api/map").then((r) => r.json() as Promise<MapPoints>);
