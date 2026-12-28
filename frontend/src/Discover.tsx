import { useEffect, useState } from "react";
import { Choice, Piece } from "./api";

export const Photo = ({ p, eager }: { p: Piece; eager?: boolean }) => <img src={p.image} alt={p.title} width={p.w} height={p.h} loading={eager ? "eager" : "lazy"} draggable={false} />;

export function Grid({ items, step, done }: { items: Piece[]; step: number; done: (liked: string[]) => void }) {
  const [liked, setLiked] = useState<string[]>([]);
  const toggle = (id: string) => setLiked((l) => (l.includes(id) ? l.filter((x) => x !== id) : [...l, id]));
  return (
    <>
      <h1>{step === 0 ? "Pick the pieces you'd love to live with" : "And from these?"}</h1>
      <p className="sub">{step === 0 ? "Go with your gut. Choose as many as you like, or none." : "They can be nothing like your first picks."}</p>
      <div className="grid">
        {items.map((p) => (
          <button key={p.id} className="tile" aria-pressed={liked.includes(p.id)} aria-label={p.title} onClick={() => toggle(p.id)}><Photo p={p} eager /></button>
        ))}
      </div>
      <div className="bar"><button className="primary" onClick={() => done(liked)}>{liked.length ? `Continue with ${liked.length}` : "None of these"}</button></div>
    </>
  );
}

const KEYS: Record<string, Choice> = { ArrowLeft: "a", ArrowRight: "b", ArrowUp: "both", ArrowDown: "neither" };
export function Pair({ items, left, total, choose }: { items: [Piece, Piece]; left: number; total: number; choose: (c: Choice) => void }) {
  const [picked, setPicked] = useState<Choice | null>(null);
  const pick = (c: Choice) => { if (picked) return; setPicked(c); setTimeout(() => choose(c), 170); };   // long enough to see the choice land
  useEffect(() => {
    const on = (e: KeyboardEvent) => { const c = KEYS[e.key]; if (c && !e.repeat) { e.preventDefault(); pick(c); } };
    addEventListener("keydown", on); return () => removeEventListener("keydown", on);
  });
  const state = (me: Choice) => (!picked ? "" : picked === me || picked === "both" ? " won" : " lost");
  return (
    <>
      <h1>Which one is more you?</h1>
      <div className="progress" role="progressbar" aria-label="Pairs answered" aria-valuemin={0} aria-valuemax={total} aria-valuenow={total - left}><i style={{ width: `${((total - left) / total) * 100}%` }} /></div>
      <div className="pair">
        {items.map((p, i) => { const c: Choice = i ? "b" : "a"; return <button key={p.id} className={"tile big" + state(c)} aria-label={p.title} onClick={() => pick(c)}><Photo p={p} eager /></button>; })}
      </div>
      <div className="bar split"><button onClick={() => pick("both")}>Love both</button><button onClick={() => pick("neither")}>Neither</button></div>
      <p className="hint">Arrow keys work too. Up for both, down for neither.</p>
    </>
  );
}
