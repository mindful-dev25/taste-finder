import { useCallback, useEffect, useMemo, useState } from "react";
import { Choice, nextScreen, PairEvent, Screen, TasteEvent, Weights } from "./api";
import { Grid, Pair } from "./Discover";
import { Results } from "./Results";

const GRIDS = 2, SUGGESTED = 16, MIN_PAIRS = 4, KEY = "taste-finder-1";
type Saved = { seed: number; events: TasteEvent[]; weights: Weights; view: "discover" | "results" };
const fresh = (): Saved => ({ seed: Math.floor(Math.random() * 1e9), events: [], weights: {}, view: "discover" });
const restore = (): Saved => { try { const s = JSON.parse(localStorage.getItem(KEY)!); return s?.events ? s : fresh(); } catch { return fresh(); } };

export function App() {
  const [s, setS] = useState<Saved>(restore);
  const [screen, setScreen] = useState<{ step: number; data: Screen } | null>(null);
  const [error, setError] = useState(false);
  const [retry, setRetry] = useState(0);
  useEffect(() => localStorage.setItem(KEY, JSON.stringify(s)), [s]);

  useEffect(() => {
    if (s.view !== "discover") return;
    let live = true; setError(false);
    nextScreen(s.seed, s.events, s.weights).then((data) => { if (live) setScreen({ step: s.events.length, data }); }, () => live && setError(true));
    return () => { live = false; };
  }, [s, retry]);

  const pairs = useMemo(() => s.events.filter((e): e is PairEvent => e.type === "pair"), [s.events]);
  const add = useCallback((e: TasteEvent) => setS((p) => {
    const events = [...p.events, e], done = events.length === GRIDS + SUGGESTED;
    return { ...p, events, view: done ? "results" : p.view };
  }), []);
  const undo = () => setS((p) => ({ ...p, events: p.events.slice(0, -1) }));
  const show = (view: Saved["view"]) => { setS((p) => ({ ...p, view })); scrollTo(0, 0); };
  const restart = () => { setScreen(null); setS(fresh()); scrollTo(0, 0); };

  // fetch what follows the two likely answers while they are still looking
  useEffect(() => {
    if (screen?.data.type !== "pair" || screen.step !== s.events.length) return;
    const { items: [a, b], check, guess } = screen.data;
    for (const choice of ["a", "b"] as Choice[]) nextScreen(s.seed, [...s.events, { type: "pair", a: a.id, b: b.id, choice, check, guess }], s.weights).catch(() => {});
  }, [screen, s]);

  const ready = screen && screen.step === s.events.length ? screen.data : null;
  const left = Math.max(0, SUGGESTED - pairs.length);
  return (
    <>
      <header>
        <strong>Taste finder</strong>
        <nav>
          {s.view === "discover" && s.events.length > 0 && <button className="link" onClick={undo}>Undo</button>}
          {s.view === "discover" && pairs.length >= MIN_PAIRS && <button className="link" onClick={() => show("results")}>See my taste</button>}
          {s.events.length > 0 && <button className="link" onClick={restart}>Start over</button>}
        </nav>
      </header>
      {s.view === "results"
        ? <Results seed={s.seed} events={s.events} weights={s.weights} setWeights={(weights) => setS((p) => ({ ...p, weights }))} more={() => show("discover")} />
        : <main className="discover">
            {error && <p className="notice" role="alert">We couldn't load the next photos. <button onClick={() => setRetry(retry + 1)}>Try again</button></p>}
            {!error && !ready && <div className="loading" aria-label="Loading photos" />}
            {ready?.type === "grid" && <Grid key={s.events.length} step={s.events.length} items={ready.items} done={(liked) => { add({ type: "grid", shown: ready.items.map((i) => i.id), liked }); scrollTo(0, 0); }} />}
            {ready?.type === "pair" && <Pair key={s.events.length} items={ready.items} left={left} total={SUGGESTED}
              choose={(choice) => add({ type: "pair", a: ready.items[0].id, b: ready.items[1].id, choice, check: ready.check, guess: ready.guess })} />}
          </main>}
    </>
  );
}
