#!/usr/bin/env python3
"""Unpacks the StreamingBench Real-Time Visual Understanding archives (standard library only).
usage: unpack_sb.py <videos dir> <zip> [<zip> ...]
Each archive holds sample_<N>/video.mp4. As the benchmark's own move_video.py does, the video becomes
<videos dir>/sample_<N>_real.mp4. Nothing else is taken from the archive (no __MACOSX, no other file types), member
names are checked before use, and the archive's CRC is checked while copying. Safe to run again: finished videos are skipped."""
import os, re, shutil, sys, zipfile

dest = sys.argv[1]
os.makedirs(dest, exist_ok=True)
MEMBER = re.compile(r"^sample_(\d+)/video\.mp4$")
done = skipped = 0
for path in sys.argv[2:]:
    with zipfile.ZipFile(path) as z:
        members = [i for i in z.infolist() if MEMBER.match(i.filename)]
        other = [i.filename for i in z.infolist() if not i.is_dir() and not MEMBER.match(i.filename)
                 and not i.filename.startswith("__MACOSX/") and not i.filename.endswith(".DS_Store")]
        if other:                                              # e.g. sample_<N>/raw_questions.json: left in the archive
            print(f"{os.path.basename(path)}: {len(other)} other members not unpacked, e.g. {other[:2]}", flush=True)
        for i in members:
            n = MEMBER.match(i.filename).group(1)
            out = os.path.join(dest, f"sample_{n}_real.mp4")
            if os.path.exists(out) and os.path.getsize(out) == i.file_size:
                skipped += 1; continue
            tmp = out + ".part"
            with z.open(i) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 16 << 20)        # zipfile raises on a CRC mismatch at the end of the read
            if os.path.getsize(tmp) != i.file_size:
                raise SystemExit(f"{path}: {i.filename} size differs")
            os.replace(tmp, out); done += 1
        print(f"{os.path.basename(path)}: {len(members)} videos", flush=True)
print(f"unpacked {done}, already there {skipped}; videos in {dest}: {len([f for f in os.listdir(dest) if f.endswith('_real.mp4')])}")
