// DIET PLANNER — free on-phone food recognition.
// Runs Apple's MobileCLIP-S1 image model in the browser (no server, no API key, no cost).
// The phone downloads the model once (about 45 MB), then it works offline from the browser cache.
// Each dish on the menu has a pre-computed text fingerprint (embeds.json); the photo's fingerprint
// is compared against all of them and the closest dishes are returned.
import { AutoProcessor, CLIPVisionModelWithProjection, RawImage } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODEL = "Xenova/mobileclip_s1";
let loading = null;
let state = null;
let lastPct = null;
const listeners = new Set();

function report(pct) {
  lastPct = pct;
  listeners.forEach(fn => { try { fn(pct); } catch (e) { /* ignore */ } });
}

function decode(e) {
  const bin = atob(e.b64);
  const vecs = [];
  for (let r = 0; r < e.n; r++) {
    const v = new Float32Array(e.dim);
    for (let i = 0; i < e.dim; i++) {
      const b = bin.charCodeAt(r * e.dim + i);
      v[i] = (b > 127 ? b - 256 : b) * e.scales[r];
    }
    let n = 0; for (let i = 0; i < e.dim; i++) n += v[i] * v[i];
    n = Math.sqrt(n); for (let i = 0; i < e.dim; i++) v[i] /= n;
    vecs.push(v);
  }
  return vecs;
}

async function load(onProgress) {
  if (onProgress) { listeners.add(onProgress); if (lastPct !== null) onProgress(lastPct); }
  try {
    if (!loading) {
      loading = (async () => {
        const [dishes, emb] = await Promise.all([
          fetch("dishes.json").then(r => r.json()),
          fetch("embeds.json").then(r => r.json()),
        ]);
        const vecs = decode(emb);
        const files = {};
        const progress_callback = p => {
          if (p && p.status === "progress" && p.file && p.total) {
            files[p.file] = [p.loaded || 0, p.total];
            let a = 0, b = 0; Object.values(files).forEach(([l, t]) => { a += l; b += t; });
            report(Math.min(99, Math.round(a / b * 100)));
          }
        };
        const processor = await AutoProcessor.from_pretrained(MODEL, { progress_callback });
        const vision = await CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: "fp16", progress_callback });
        report(100);
        state = { dishes, vecs, nDishes: emb.nDishes, processor, vision };
        return state;
      })();
    }
    return await loading;
  } catch (err) {
    loading = null;
    throw err;
  } finally {
    if (onProgress) listeners.delete(onProgress);
  }
}

async function identify(file, onProgress) {
  const { dishes, vecs, nDishes, processor, vision } = await load(onProgress);
  const url = URL.createObjectURL(file);
  let image;
  try { image = await RawImage.fromURL(url); } finally { URL.revokeObjectURL(url); }
  const { image_embeds } = await vision(await processor(image));
  const iv = image_embeds.normalize(2, -1).tolist()[0];
  const sims = vecs.map(v => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * iv[i]; return s; });
  const max = Math.max(...sims);
  const ex = sims.map(s => Math.exp(100 * (s - max)));
  const Z = ex.reduce((a, b) => a + b, 0);
  const order = sims.map((s, i) => i).sort((a, b) => sims[b] - sims[a]);
  // Not food when the best match is a "not food" label, or food labels together score under 25%.
  const foodShare = ex.slice(0, nDishes).reduce((a, b) => a + b, 0) / Z;
  if (order[0] >= nDishes || foodShare < 0.25) return { notFood: true, candidates: [] };
  const candidates = order.filter(i => i < nDishes).slice(0, 4)
    .map(i => ({ ...dishes[i], conf: Math.round(ex[i] / Z * 100) }));
  return { notFood: false, candidates };
}

window.FoodAI = {
  preload: load,
  identify,
  dishes: () => (state ? state.dishes : []),
  isReady: () => !!state,
};
window.dispatchEvent(new Event("foodai-ready"));
