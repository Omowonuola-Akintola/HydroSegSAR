import React, { useEffect, useRef } from "react";

// Pack/unpack labels: id = R + (G<<8) + (B<<16)
function rgbToId(r, g, b) {
  return r + (g << 8) + (b << 16);
}

/**
 * Props:
 * - baseImageUrl: string  (original image)
 * - maskUrl:      string  (snic overlay png)
 * - idmapUrl:     string|null (rgb-encoded labels png)
 * - onPick:       (segmentId:number) => void
 * - labeledSegments: Map<number, 0|1>   // 0 = Non-water, 1 = Water
 */
export default function ImageOverlay({
  baseImageUrl,
  maskUrl,
  idmapUrl,
  onPick,
  labeledSegments
}) {
  const containerRef = useRef(null);
  const baseImgRef = useRef(null);

  // Offscreen canvas that holds the idmap pixels at full resolution
  const idmapCanvasRef = useRef(null);

  // Onscreen transparent canvas used to tint selected segments
  const highlightCanvasRef = useRef(null);

  // --- Load idmap image into an offscreen canvas (once per URL) ---
  useEffect(() => {
    if (!idmapUrl) {
      idmapCanvasRef.current = null;
      renderHighlights(); // will clear
      return;
    }

    const img = new Image();
    img.crossOrigin = "anonymous"; // safe for relative URLs
    img.onload = () => {
      // draw idmap to an offscreen canvas at its natural size
      const c = document.createElement("canvas");
      c.width = img.naturalWidth || img.width;
      c.height = img.naturalHeight || img.height;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0);
      idmapCanvasRef.current = c;

      // size highlight canvas' bitmap to idmap (CSS size will follow base image)
      if (highlightCanvasRef.current) {
        highlightCanvasRef.current.width = c.width;
        highlightCanvasRef.current.height = c.height;
      }

      renderHighlights(); // initial clear
    };
    img.onerror = () => {
      console.warn("[idmap] failed to load:", idmapUrl);
      idmapCanvasRef.current = null;
      renderHighlights();
    };
    img.src = idmapUrl;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [idmapUrl]);

  // --- Re-render highlights whenever labels change ---
  useEffect(() => {
    renderHighlights();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [labeledSegments]);

  // --- Draw transparent color over labeled segments ---
  function renderHighlights() {
    const hi = highlightCanvasRef.current;
    const idc = idmapCanvasRef.current;

    if (!hi) return;

    const hctx = hi.getContext("2d");
    // Clear completely first
    hctx.clearRect(0, 0, hi.width, hi.height);

    if (!idc || !labeledSegments || labeledSegments.size === 0) {
      return; // nothing to paint
    }

    const w = idc.width, h = idc.height;
    const idctx = idc.getContext("2d");
    const idData = idctx.getImageData(0, 0, w, h).data;

    const imgData = hctx.createImageData(w, h);
    const data = imgData.data;

    // Build a quick lookup { id: label }
    const labeledObj = Object.fromEntries(labeledSegments);

    // Choose your tint colors here (RGBA)
    const colors = {
      1: [50, 120, 255, 110],   // Water = blue-ish
      0: [255, 140, 20, 110],   // Non-water = orange-ish
    };

    for (let i = 0; i < w * h; i++) {
      const r = idData[i * 4 + 0];
      const g = idData[i * 4 + 1];
      const b = idData[i * 4 + 2];
      const id = rgbToId(r, g, b);
      const lbl = labeledObj[id];
      if (lbl === 0 || lbl === 1) {
        const [R, G, B, A] = colors[lbl];
        data[i * 4 + 0] = R;
        data[i * 4 + 1] = G;
        data[i * 4 + 2] = B;
        data[i * 4 + 3] = A;
      }
    }

    hctx.putImageData(imgData, 0, 0);
  }

  // --- Click: map mouse to idmap pixel, decode id, call onPick ---
  function handleClick(e) {
    if (!onPick || !idmapCanvasRef.current || !baseImgRef.current) return;

    const baseEl = baseImgRef.current;
    const rect = baseEl.getBoundingClientRect();

    // mouse position relative to base image on screen
    const xCss = e.clientX - rect.left;
    const yCss = e.clientY - rect.top;
    if (xCss < 0 || yCss < 0 || xCss > rect.width || yCss > rect.height) return;

    // map to idmap pixel coords (natural resolution)
    const idc = idmapCanvasRef.current;
    const scaleX = idc.width / rect.width;
    const scaleY = idc.height / rect.height;
    const x = Math.floor(xCss * scaleX);
    const y = Math.floor(yCss * scaleY);

    const ctx = idc.getContext("2d");
    const pix = ctx.getImageData(x, y, 1, 1).data; // [r,g,b,a]
    const segId = rgbToId(pix[0], pix[1], pix[2]);

    if (segId) onPick(segId);
  }

  // Keep highlight canvas visually the same size as the base image (CSS)
  useEffect(() => {
    const baseEl = baseImgRef.current;
    const hi = highlightCanvasRef.current;
    if (!baseEl || !hi) return;

    function syncSize() {
      const rect = baseEl.getBoundingClientRect();
      // The canvas bitmap size is already the idmap resolution.
      // Here we match its CSS size to the displayed base image size.
      hi.style.width = rect.width + "px";
      hi.style.height = rect.height + "px";
    }

    syncSize();
    window.addEventListener("resize", syncSize);
    return () => window.removeEventListener("resize", syncSize);
  }, [baseImageUrl]);

  return (
    <div
      ref={containerRef}
      style={{ position: "relative", display: "inline-block" }}
      onClick={handleClick}
    >
      {/* Base image */}
      {baseImageUrl && (
        <img
          ref={baseImgRef}
          src={baseImageUrl}
          alt="base"
          style={{ display: "block", maxWidth: "100%" }}
        />
      )}

      {/* SNIC overlay mask */}
      {maskUrl && (
        <img
          src={maskUrl}
          alt="overlay"
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            pointerEvents: "none",
            opacity: 0.8
          }}
        />
      )}

      {/* Transparent highlight layer (tints labeled segments) */}
      <canvas
        ref={highlightCanvasRef}
        style={{
          position: "absolute",
          top: 0,
          left: 0,
          pointerEvents: "none"
        }}
      />
    </div>
  );
}
