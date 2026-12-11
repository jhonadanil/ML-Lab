export function Slider({ label, value, set, min, max, step = 1, fmt = (v) => v, disabled }) {
  return (
    <label className="ctrl">
      <span>{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} disabled={disabled} onChange={(e) => set(+e.target.value)} />
      <output>{fmt(value)}</output>
    </label>
  );
}

export function Select({ label, value, set, options }) {
  return (
    <label className="ctrl">
      <span>{label}</span>
      <select value={value} onChange={(e) => set(e.target.value)}>
        {options.map(([k, v]) => <option key={k} value={k}>{v}</option>)}
      </select>
    </label>
  );
}
