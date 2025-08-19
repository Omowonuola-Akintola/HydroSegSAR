import { useState } from "react";

export default function SegmentationControls({ onRunSegmentation, busy }) {
  const [num, setNum] = useState(500);
  const [comp, setComp] = useState(20);

  return (
    <div style={{ display: "flex", gap: 16, marginBottom: 16 }}>
      <label>
        Superpixels:
        <input
          type="number"
          value={num}
          onChange={(e) => setNum(Number(e.target.value))}
          min={50}
          max={5000}
          step={50}
        />
      </label>

      <label>
        Compactness:
        <input
          type="number"
          value={comp}
          onChange={(e) => setComp(Number(e.target.value))}
          min={1}
          max={50}
        />
      </label>

      <button onClick={() => onRunSegmentation({ numsuperpixels: num, compactness: comp })} disabled={busy}>
        {busy ? "Running..." : "Run SNIC"}
      </button>
    </div>
  );
}
