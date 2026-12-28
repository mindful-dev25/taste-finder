import { useEffect, useRef, useState } from "react";
import { getMap, getProfile, MapPoints, PairEvent, Piece, Profile, TasteEvent, Weights } from "./api";
import { Photo } from "./Discover";

const KINDS = ["chair", "sofa", "table", "lamp", "lighting", "rug", "storage", "stool", "vase", "mirror", "bed", "bench", "desk", "ottoman"];
const PLURAL: Record<string, string> = { lighting: "Lighting", storage: "Storage", bench: "Benches" };
const plural = (k: string) => PLURAL[k] ?? k[0].toUpperCase() + k.slice(1) + "s";
const LEVELS: [string, number][] = [["Less", 0.4], ["Normal", 1], ["More", 2.5]];

export function Results({ seed, events, weights, setWeights, more }: { seed: number; events: TasteEvent[]; weights: Weights; setWeights: (w: Weights) => void; more: () => void }) {
  const [kind, setKind] = useState<string | null>(null);
  const [data, setData] = useState<(Profile & { forWeights: Weights }) | null>(null);
  const [edit, setEdit] = useState<{ side: string; count: number; before: Set<string> } | null>(null);   // the last Less/Normal/More click, and what was recommended before it
  const recs = useRef<HTMLHeadingElement>(null);
  const [error, setError] = useState(false);
  const [map, setMap] = useState<MapPoints | null>(null);
  useEffect(() => { getMap().then(setMap, () => {}); }, []);
  useEffect(() => {
    let live = true; setError(false);
    getProfile(seed, events, weights, kind).then((d) => live && setData({ ...d, forWeights: weights }), () => live && setError(true));
    return () => { live = false; };
  }, [seed, events, weights, kind]);

  const checks = events.filter((e): e is PairEvent => e.type === "pair" && e.check && (e.choice === "a" || e.choice === "b"));
  const right = checks.filter((e) => e.guess > 0.5 === (e.choice === "a")).length;
  const set = (items: Piece[], w: number) => { const next = { ...weights }; for (const p of items) if (w === 1) delete next[p.id]; else next[p.id] = w; setWeights(next); };
  const removed = Object.values(weights).filter((w) => w === 0).length;

  if (error) return <main><p className="notice" role="alert">We couldn't load your results. <button onClick={() => setWeights({ ...weights })}>Try again</button></p></main>;
  if (!data) return <main><div className="loading" aria-label="Loading your results" /></main>;
  const n = data.sides.length, enough = checks.length >= 3;
  const updating = data.forWeights !== weights;
  const isNew = (p: Piece) => !!edit && !updating && !edit.before.has(p.id);
  const from = (items: Piece[]) => { const ids = new Set(items.map((p) => p.id)); return data.recommendations.filter((p) => ids.has(p.because.id)); };
  const level = (items: Piece[], v: number) => { if ((weights[items[0].id] ?? 1) === v) return; setEdit({ side: items[0].id, count: from(items).length, before: new Set(data.recommendations.map((p) => p.id)) }); set(items, v); };
  const jump = () => recs.current?.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  const Strip = ({ items }: { items: Piece[] }) => (
    <div className="strip">{items.map((p) => <figure key={p.id} className="tile small"><Photo p={p} /><button aria-label={`Remove ${p.title}`} title="Remove" onClick={() => { setEdit(null); set([p], 0); }}>×</button></figure>)}</div>
  );
  if (!n && !data.loose.length) return <main className="empty"><h1>Nothing to go on yet</h1><p className="sub">Pick at least one piece you like and we'll take it from there.</p><button className="primary" onClick={more}>Show me more</button></main>;
  return (
    <main>
      <h1>{n === 0 ? "Still getting to know you" : n === 1 ? "One clear taste" : `Your taste has ${["", "", "two", "three", "four"][n]} sides`}</h1>
      <p className="sub">Built only from what you picked. Turn a side up or down, or remove a piece that isn't you.</p>
      {n > 0 && <section className="groups" aria-label="Your taste">
        {data.sides.map((items) => {
          const w = weights[items[0].id] ?? 1, own = from(items);
          return (
            <article key={items[0].id}>
              <Strip items={items} />
              <div className="levels" role="group" aria-label="How much of this">
                {LEVELS.map(([label, v]) => <button key={label} aria-pressed={w === v} onClick={() => level(items, v)}>{label}</button>)}
              </div>
              <div className={"from" + (updating ? " wait" : "")}>
                <p role="status">{own.length ? <><b>{own.length} of your {data.recommendations.length} matches</b> come from this side.</> : "None of your matches come from this side."}
                  {edit?.side === items[0].id && !updating && <em> {edit.count === own.length ? "Same as before" : `Was ${edit.count}`}</em>}</p>
                {own.length > 0 && <div className="peek">{own.slice(0, 6).map((p) => <img key={p.id} src={p.image} alt={p.title} title={p.title} className={isNew(p) ? "fresh" : ""} />)}<button className="link" onClick={jump}>See all</button></div>}
              </div>
            </article>
          );
        })}
      </section>}
      {data.loose.length > 0 && <section className="one-offs"><h3>{n ? "You also liked" : "You liked"}</h3><Strip items={data.loose} /></section>}
      {removed > 0 && <p className="hint">{removed} removed. <button className="link" onClick={() => { setEdit(null); setWeights(Object.fromEntries(Object.entries(weights).filter(([, w]) => w > 0))); }}>Put back</button></p>}

      <h2 ref={recs}>Pieces we think you'll love</h2>
      <div className="filters" role="group" aria-label="Type of furniture">
        <button aria-pressed={!kind} onClick={() => { setEdit(null); setKind(null); }}>Everything</button>
        {KINDS.map((k) => <button key={k} aria-pressed={kind === k} onClick={() => { setEdit(null); setKind(k); }}>{plural(k)}</button>)}
      </div>
      <div className="recs">
        {data.recommendations.map((p) => (
          <figure key={p.id}>
            <div className="tile"><Photo p={p} />{isNew(p) && <b className="new">New</b>}</div>
            <figcaption><span title={p.title}>{p.title}</span><small>{[p.maker, p.date].filter(Boolean).join(", ") || p.source}</small>
              <small className="because"><img src={p.because.image} alt="" />Because you picked this</small></figcaption>
          </figure>
        ))}
      </div>

      <section className="proof">
        <div>
          <h2>How well do we know you?</h2>
          {enough && <p className="score">{right} of {checks.length}</p>}
          <p>{enough
            ? "Every fourth pair was a random test. We wrote down our guess before you answered, and this is how many we got right. It's a small sample, so more pairs give a fairer picture."
            : "Every fourth pair is a random test, where we guess your answer before you give it. Answer a few more pairs and we'll show you our score."}</p>
          <button className="primary" onClick={more}>Teach it more</button>
        </div>
        {map && <TasteMap map={map} heat={data.map} liked={new Set([...data.sides.flat(), ...data.loose].map((p) => p.id))} />}
      </section>
      <footer>Demo by Luis Rasgado. Photos from <a href="https://amazon-berkeley-objects.s3.amazonaws.com/index.html">Amazon Berkeley Objects</a> (CC BY 4.0, resized) and the <a href="https://www.clevelandart.org/open-access">Cleveland Museum of Art</a> (CC0).</footer>
    </main>
  );
}

function TasteMap({ map, heat, liked }: { map: MapPoints; heat: number[]; liked: Set<string> }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!, g = c.getContext("2d")!, S = 720, pad = 18; c.width = c.height = S; g.clearRect(0, 0, S, S);
    const lo = Math.min(...heat), hi = Math.max(...heat), at = (i: number) => [pad + map.points[i][0] * (S - 2 * pad), pad + map.points[i][1] * (S - 2 * pad)] as const;
    const order = heat.map((_, i) => i).sort((a, b) => heat[a] - heat[b]);
    for (const i of order) {
      const t = ((heat[i] - lo) / (hi - lo + 1e-9)) ** 2, [x, y] = at(i);
      g.fillStyle = `color-mix(in oklab, #c9402a ${Math.round(t * 100)}%, #d3d8d4)`; g.beginPath(); g.arc(x, y, 4 + 3 * t, 0, 7); g.fill();
    }
    g.lineWidth = 3; g.strokeStyle = "#1b2420";
    map.ids.forEach((id, i) => { if (liked.has(id)) { const [x, y] = at(i); g.beginPath(); g.arc(x, y, 10, 0, 7); g.stroke(); } });
  }, [map, heat, liked]);
  return <figure className="map"><canvas ref={ref} role="img" aria-label="Map of the whole catalogue. Similar pieces sit together, and redder dots are a better match for you." /><figcaption>Every dot is a piece, and similar ones sit together. Redder means a better match. Circles are your picks.</figcaption></figure>;
}
