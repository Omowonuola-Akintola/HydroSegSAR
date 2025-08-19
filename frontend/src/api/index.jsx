async function handle(res) {
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

export async function getCountries() {
  return handle(await fetch('/api/countries')); // { countries: [...] }
}

export async function getImagesByCountry(country) {
  return handle(await fetch(`/api/images?country=${encodeURIComponent(country)}`)); // { images: [...] }
}

export async function runSegmentation(imageId, params = {}) {
  const res = await fetch('/api/segment', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId, params })
  });
  if (!res.ok) {
    throw new Error(`Segmentation failed: ${res.status} ${res.statusText}`);
  }
  return res.json(); // returns { overlay_url }
}

export async function getSegmentFeatures(imageId, { n, c, segmentId }) {
  const params = new URLSearchParams({
    image_id: imageId,
    n: String(n),
    c: String(c),
    segment_id: String(segmentId),
  });
  const res = await fetch(`/api/segment_features?${params.toString()}`, { method: 'GET' });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`Features fetch failed: ${res.status} ${res.statusText}${text ? ` – ${text}` : ''}`);
  }
  return res.json(); // returns one object with stats
}

export async function classify(imageId, params, labels) {
  // params must be { n, c }; labels is an array [{ segment_id, cls }, ...]
  const res = await fetch("/api/classify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: imageId, params, labels }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Classify failed: ${res.status} ${text}`);
  }
  return res.json(); // { oob_score, classified_url }
}
