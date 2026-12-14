"""Token length of a training row as the trainer computes it, and the cache file the trainer loads.
Self-test: python3 -I token_length.py <model_dir> <cache_dir> <sample.jsonl> <metadata_length_validation.json>"""
import hashlib, json, math, os, re, sys
SPECIAL = re.compile(r"(<\|[a-z_]+\|>)")
NEW = ["<|sense_hi|>", "<|sense_lo|>", "<|silence|>", "<|start|>", "<|append|>", "<|carry|>"]
TS = re.compile(r"<([\d.]+) seconds>")
def smart_resize(h, w, factor=32, min_pixels=4 * 32 * 32, max_pixels=98 * 32 * 32):
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels); hb, wb = math.floor(h / beta / factor) * factor, math.floor(w / beta / factor) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w)); hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb
class Cache:
    """Trainer rule: canonical <stem>__<sha1(path)[:12]> first, else the plain name; strict policy needs the recorded source to match."""
    def __init__(self, cache_dir): self.dir = cache_dir; self.files = set(os.listdir(cache_dir)); self.memo = {}
    def marker(self, name):
        return dict(l.split("=", 1) for l in open(os.path.join(self.dir, name + ".done")).read().splitlines() if "=" in l)
    def resolve(self, video):
        if video in self.memo: return self.memo[video]
        stem = os.path.splitext(os.path.basename(video))[0]; canon = f"{stem}__{hashlib.sha1(os.path.abspath(video).encode()).hexdigest()[:12]}.compact.avi"; plain = stem + ".compact.avi"
        name = canon if canon in self.files and canon + ".done" in self.files else (plain if plain in self.files and plain + ".done" in self.files else None)
        out = dict(name=name, ok=False, frames=0, tokens=0, why="no cache")
        if name:
            m = self.marker(name); src = m.get("source_path", "")
            same = bool(src) and (os.path.abspath(src) == os.path.abspath(video) or src.split("Streamo-Instruct-465K-video/")[-1] == video.split("Streamo-Instruct-465K-video/")[-1])
            fps = abs(float(m.get("extraction_fps", "nan")) - 3.0) < 1e-9 if m.get("extraction_fps") else False
            if "width" in m: w, h = int(m["width"]), int(m["height"])
            else:
                import cv2
                c = cv2.VideoCapture(os.path.join(self.dir, name)); w, h = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)); c.release()
            hb, wb = smart_resize(h, w)
            out = dict(name=name, ok=same and fps, frames=int(m.get("frames", 0)), tokens=hb * wb // 1024, why="" if same and fps else ("recorded source differs" if not same else "fps"), source=src, wh=(w, h))
        self.memo[video] = out; return out
class Length:
    def __init__(self, model_dir):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir); self.tok.add_special_tokens({"additional_special_tokens": NEW}); self.memo = {}
    def n(self, text):
        if text not in self.memo: self.memo[text] = len(self.tok.encode(text, add_special_tokens=False))
        return self.memo[text]
    def row(self, messages, image_tokens):
        total = 0
        for m in messages:
            c = m["content"]
            if m["role"] == "user": c = c.replace("<|video_pad|>", "<|image_pad|>"); total += image_tokens - 1
            total += self.n(f"<|im_start|>{m['role']}\n{c}<|im_end|>\n")
        return total
if __name__ == "__main__":
    L = Length(sys.argv[1]); C = Cache(sys.argv[2]); rows = [json.loads(l) for l in open(sys.argv[3])]; want = {c["sample_id"]: c for c in json.load(open(sys.argv[4]))["cases"]}
    for i in (0, 1, 2, 3, 32, 33, 34, 35, 64, 65, 66, 67):
        r = rows[i]; c = C.resolve(r["videos"][0]); w = want.get(str(r["sample_id"]))
        print(r["sample_id"], r["source"], "frames", len(r["messages"]) // 2, c["wh"], "tokens/frame", c["tokens"], "mine", L.row(r["messages"], c["tokens"]), "exact", w and w["length"], c["ok"], c["why"])
