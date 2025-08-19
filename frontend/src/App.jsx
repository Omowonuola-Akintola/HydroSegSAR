import { useEffect, useRef, useState } from "react";
import { getCountries, getImagesByCountry, runSegmentation, getSegmentFeatures, classify} from "./api";
import CountrySelect from "./components/CountrySelect.jsx";
import ImageGallery from "./components/ImageGallery.jsx";
import SegmentationControls from "./components/SegmentationControls.jsx";
import ImageOverlay from "./components/ImageOverlay.jsx";

export default function App() {
  const [countries, setCountries] = useState([]);
  const [country, setCountry] = useState("");
  const [images, setImages] = useState([]);
  const [selectedImage, setSelectedImage] = useState(null);
  const [maskUrl, setMaskUrl] = useState(null);
  const [idmapUrl, setIdmapUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");
  const [selectedSegmentInfo, setSelectedSegmentInfo] = useState(null);
  const segCacheRef   = useRef(new Map());    
  const lastParamsRef = useRef({ numsuperpixels: 500, compactness: 20 }); // remember last SNIC params
  const [labelsMap, setLabelsMap] = useState(new Map());
  const labelsMapRef = useRef(new Map());
  const [selectedSegId, setSelectedSegId] = useState(null);
  const [classUrl, setClassUrl] = useState(null);   // classification overlay
  //const bust = (u) => (u ? `${u}${u.includes("?") ? "&" : "?"}t=${Date.now()}` : u);


  function toRelative(u) {
    if (!u) return u;
    if (u.startsWith('/')) return u;      // already relative (/static/..., /api/...)
    try {
      const a = new URL(u);               // works if backend returned absolute URL
      return a.pathname + a.search + a.hash;
    } catch {
      return u;                           // leave as-is if it's not a full URL
    }
  }

  useEffect(() => {
    getCountries()
      .then(d => setCountries(d.countries || []))
      .catch(e => setErr(e.message));
  }, []);

  useEffect(() => {
    if (!country) return;
    setErr(""); setImages([]); setSelectedImage(null); setMaskUrl(null);
    getImagesByCountry(country)
      .then(d => {
        setImages(d.images || []);
        if (d.images?.length) setSelectedImage(d.images[0].id);
      })
      .catch(e => setErr(e.message));
  }, [country]);

  const baseImageUrl = images.find(i => i.id === selectedImage)?.preview_url ?? null;

  async function handleRunSegmentation(params) {

    lastParamsRef.current = {
      numsuperpixels: params.numsuperpixels,
      compactness: params.compactness,
    };

    if (!selectedImage) return;
    setLoading(true); setErr("");
    try {
      const { overlay_url, idmap_url} = await runSegmentation(selectedImage, params);
      const ovRel = toRelative(overlay_url);
      const idRel = toRelative(idmap_url);

    // Add timestamp to avoid stale cache
      const ovB = `${ovRel}${ovRel.includes('?') ? '&' : '?'}t=${Date.now()}`;
      const idB = idRel ? `${idRel}${idRel.includes('?') ? '&' : '?'}t=${Date.now()}` : null;

      setMaskUrl(ovB);
      setIdmapUrl(idB);
      //const bust = overlay_url.includes('?') ? '&' : '?';
    
      //setMaskUrl(`${overlay_url}${overlay_url.includes('?') ? '&' : '?'}t=${Date.now()}`);
      //setIdmapUrl(`${idmap_url}${idmap_url.includes('?') ? '&' : '?'}t=${Date.now()}`: null);

      lastParamsRef.current = {
      numsuperpixels: params.numsuperpixels,
      compactness: params.compactness
    };
      
      console.log('overlay_url:', overlay_url); // debug
      console.log('idmap_url:', idmap_url); // debug
    } catch (e) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  }  

  async function handlePickSegment(segmentId) {
    setSelectedSegId(segmentId);

    try {
      const imageId = 
        typeof selectedImage == 'string' && selectedImage.includes(':')
          ? selectedImage
          : '${country}:${selectedImage}';

      //const lastParamsRef = useRef({ numsuperpixels: 500, compactness: 20 });
      //lastParamsRef.current = { numsuperpixels: params.n, compactness: params.c };

      const p = lastParamsRef.current || { numsuperpixels: 500, compactness: 20 };
      const n = Number(p.numsuperpixels);
      const c = Number(p.compactness);

      if (segCacheRef.current.has(segmentId)) {
        setSelectedSegmentInfo(segCacheRef.current.get(segmentId));
        return;
      }
      
      const info = await getSegmentFeatures(imageId, { n, c, segmentId });
      segCacheRef.current.set(segmentId, info);
      setSelectedSegmentInfo(info);
    } catch (e) {
      console.error(e);
      setSelectedSegmentInfo({ error: e.message, segment_id: segmentId });
    
      }
    }

    async function handleSubmitLabels() {
      try {
        // Build the imageId the same way you use for SNIC
        const imageId =
          typeof selectedImage === 'string' && selectedImage.includes(':')
            ? selectedImage
            : `${country}:${selectedImage}`;
    
        // Use the last run’s params so backend can tie labels to (image, n, c)
        const p = lastParamsRef.current || { numsuperpixels: 500, compactness: 20 };
        const n = Number(p.numsuperpixels ?? p.n ?? 500);
        const c = Number(p.compactness ?? p.c ?? 20);
    
        // Convert Map -> array of { segment_id, label }
        const labels = Array.from(labelsMap.entries()).map(([segment_id, label]) => ({
          segment_id: Number(segment_id),
          label: Number(label),
        }));
    
        // POST to backend
        const res = await fetch('/api/submit_labels', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image_id: imageId, n, c, labels }),
        });
        if (!res.ok) {
          const text = await res.text().catch(() => '');
          throw new Error(`Submit failed: ${res.status} ${res.statusText}${text ? ` — ${text}` : ''}`);
        }
    
        // Optional: clear after submit
        // setLabelsMap(new Map());
        alert('Labels submitted!');
    
      } catch (e) {
        console.error(e);
        alert(e.message || 'Failed to submit labels');
      }
    }    

    function labelSelected(value /* 1=Water, 0=Non-water */) {
      if (selectedSegId == null) return;
      setLabelsMap(prev => {
        const next = new Map(prev);
        next.set(selectedSegId, value);
        return next;
      });
      // (optional) clear the current selection after labeling
      // setSelectedSegId(null);
    }
    
    function clearLabel(segmentId) {
      setLabelsMap(prev => {
        const next = new Map(prev);
        next.delete(segmentId);
        return next;
      });
    }  

    async function handleSubmitThenClassify() {
      try {
        setLoading(true);
        setErr("");
    
        // 1) Snapshot labels BEFORE submit
        const snapshot = new Map(labelsMapRef.current); // <= ref version
    
        // 2) Submit using your existing function
        await handleSubmitLabels();
    
        // 3) Restore snapshot so colors remain
        labelsMapRef.current = snapshot;
        setLabelsMap(snapshot); // if your overlay uses state to re-render
    
        // 4) Build classify inputs
        const imageId =
          typeof selectedImage === "string" && selectedImage.includes(":")
            ? selectedImage
            : `${country}:${selectedImage}`;
    
        const p = lastParamsRef.current || { numsuperpixels: 500, compactness: 20 };
        const n = Number(p.n ?? p.numsuperpixels ?? 500);
        const c = Number(p.c ?? p.compactness ?? 20);
    
        const labelsArray = Array.from(snapshot.entries()).map(([segment_id, cls]) => ({
          segment_id: Number(segment_id),
          cls: Number(cls),
        }));
    
        const { oob_score, classified_url } = await classify(imageId, { n, c }, labelsArray);
        console.log("OOB:", oob_score, "classified:", classified_url);
    
        if (classified_url) {
          const bust = (u) => `${u}${u.includes("?") ? "&" : "?"}t=${Date.now()}`;
          setClassUrl(bust(classified_url));
        }
      } catch (e) {
        console.error(e);
        setErr(e.message || "Submit + classify failed");
      } finally {
        setLoading(false);
      }
    }
    
    
  return (
    <div style={{ padding: 16 }}>
      <h2>SAR Segmentation</h2>
      {err && <div style={{ color: 'crimson', marginBottom: 8 }}>{err}</div>}

      <CountrySelect countries={countries} selected={country} onChange={setCountry} />

      <ImageGallery
        images={images.map(i => ({ id: i.id, thumb_url: i.preview_url || i.full_url }))}
        selectedImage={selectedImage}
        onSelect={(id) => { setSelectedImage(id); setMaskUrl(null); }}
      />

      <SegmentationControls
        onRunSegmentation={handleRunSegmentation}
        //disabled={!selectedImage || loading}
        busy={loading}
      />

      <ImageOverlay 
      baseImageUrl={baseImageUrl} 
      maskUrl={maskUrl} 
      idmapUrl={idmapUrl}
      onPick={handlePickSegment}
      labeledSegments={labelsMap}
      classUrl={classUrl}          // NEW
      classOpacity={0.8}  
      />  

    { selectedSegmentInfo && !selectedSegmentInfo.error && (
      <div style={{
       marginTop: 0,
       padding: 0,
       border: '1px solid #e2e2e2',
       borderRadius: 0,
       maxWidth: 0,
       background: '#fff'
  }}>
    <div style={{ fontWeight: 700, marginBottom: 6 }}>
      Segment {selectedSegmentInfo.segment_id}
    </div>

    <ul style={{ margin: 0, paddingLeft: 18, lineHeight: 1.4 }}>
      {/* Show your common fields if present */}
      {'mean' in selectedSegmentInfo && (
        <li>Mean: {selectedSegmentInfo.mean}</li>
      )}
      {'entropy' in selectedSegmentInfo && (
        <li>Entropy: {selectedSegmentInfo.entropy}</li>
      )}
      {'rectangularity' in selectedSegmentInfo && (
        <li>Rectangularity: {selectedSegmentInfo.rectangularity}</li>
      )}

      {/* Fallback: show a few other fields */}
      {Object.entries(selectedSegmentInfo)
        .filter(([k]) => !['segment_id', 'mean', 'entropy', 'rectangularity'].includes(k))
        .slice(0, 6)
        .map(([k, v]) => (
          <li key={k}>{k}: {String(v)}</li>
        ))}
    </ul>
  </div>
)}

{selectedSegmentInfo?.error && (
  <div style={{ color: 'crimson', marginTop: 12 }}>
    {selectedSegmentInfo.error}
  </div>
)}

<div style={{
  position: 'fixed', right: 16, bottom: 16, zIndex: 10000,
  display: 'flex', gap: 8, background: '#fff', padding: 8,
  border: '1px solid #e5e7eb', borderRadius: 8, boxShadow: '0 6px 18px rgba(0,0,0,0.1)'
}}>
  <button
    onClick={() => labelSelected(1)}
    disabled={selectedSegId == null}
    title="Mark as Water (1)"
  >
    Water (1)
  </button>
  <button
    onClick={() => labelSelected(0)}
    disabled={selectedSegId == null}
    title="Mark as Non-water (0)"
  >
    Non-water (0)
  </button>
  <button
    onClick={handleSubmitThenClassify}
    disabled={((labelsMap?.size ?? 0) === 0 && (labelsMapRef?.current?.size ?? 0) === 0) || loading}
    title="Send labels and classify"
  >
    {loading ? "Submitting + Classifying..." : "Classify (send)"}
  </button>
</div>

      {classUrl && (
        <div style={{ marginTop: "10px" }}>
          <p>Classification ready!</p>
          <a href={classUrl} download>
            <button>Download Classified Image</button>
          </a>
        </div>
      )}

    </div>
  );
}
