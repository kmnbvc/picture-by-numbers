import type { Preset } from "../lib/types";

type Props = {
  numbers: any[];
  presets: Preset[];
  presetId: string;
  setPresetId: (v: string) => void;
  savePalette: () => void;
  finalize: () => void;
};

export function PaletteSection({ numbers, presets, presetId, setPresetId, savePalette, finalize }: Props) {
  const preset = presets.find(p => p.id === presetId);
  return (
    <section className="card">
      <h2><span className="step">4</span>Map numbers to colors</h2>
      <div className="row">
        <label>Preset<select value={presetId} onChange={e => setPresetId(e.target.value)}>{presets.map((p: any) => <option key={p.id} value={p.id}>{p.name}</option>)}</select></label>
        <button onClick={() => {
          const p = presets.find((x: any) => x.id === presetId); if (!p) return;
          const keys = Object.keys(p.entries || {});
          for (const n of numbers) { const e = p.entries[String(n.number)] || (keys.length ? p.entries[keys[(n.number - 1) % keys.length]] : null); const c = document.getElementById(`color-${n.number}`) as HTMLInputElement; const nm = document.getElementById(`name-${n.number}`) as HTMLInputElement; if (c && e) c.value = e.hex; if (nm && e) nm.value = e.name || `Color ${n.number}`; }
        }}>Apply preset</button>
      </div>
      <div className="palette-rows">
        {numbers.map((n: any) => {
          const e = preset?.entries?.[String(n.number)] || { hex: "#CCCCCC", name: `Color ${n.number}` };
          return <div className="palette-row" key={n.number}>
            <b style={{ minWidth: 90 }}>Number {n.number}</b>
            <span className="hint">{n.count} regions</span>
            <input id={`color-${n.number}`} type="color" defaultValue={e.hex} />
            <input id={`name-${n.number}`} type="text" defaultValue={e.name} style={{ flex: 1 }} />
          </div>;
        })}
      </div>
      <div className="row"><button onClick={savePalette}>Save palette</button><button className="primary" onClick={finalize}>Finalize template</button></div>
    </section>
  );
}
