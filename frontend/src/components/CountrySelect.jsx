export default function CountrySelect({ countries, selected, onChange }) {
    return (
      <div style={{ marginBottom: 12 }}>
        <label>
          Country:&nbsp;
          <select value={selected ?? ""} onChange={(e) => onChange(e.target.value)}>
            <option value="" disabled>Select…</option>
            {countries.map(c => <option key={c} value={c}>{c}</option>)}
          </select>
        </label>
      </div>
    );
  }
  