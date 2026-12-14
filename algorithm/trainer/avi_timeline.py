"""Restore AVI frame ticks only where validated index entries explicitly drop a frame."""
import json,os,struct,time
from pathlib import Path

def indexed_video_sizes(path,expected):
    """Read a single RIFF AVI idx1 and validate each referenced video chunk."""
    path=Path(path)
    with path.open('rb') as f:
        head=f.read(12)
        if len(head)!=12 or head[:4]!=b'RIFF' or head[8:]!=b'AVI ':raise ValueError('Unsupported AVI container')
        end=struct.unpack_from('<I',head,4)[0]+8
        if end!=path.stat().st_size:raise ValueError('AVI size mismatch/truncation')
        pos=12;index=None;movi=None
        while pos<end:
            f.seek(pos);h=f.read(8)
            if len(h)!=8:raise ValueError('Truncated chunk header')
            tag,size=struct.unpack('<4sI',h)
            if pos+8+size>end:raise ValueError('Chunk exceeds container')
            if tag==b'LIST' and f.read(4)==b'movi':movi=pos+8
            if tag==b'idx1':
                if size%16:raise ValueError('Malformed AVI index')
                index=f.read(size)
            pos+=8+size+(size%2)
        if index is None or movi is None:raise ValueError('AVI index or movie list missing')
        entries=[struct.unpack_from('<4sIII',index,i) for i in range(0,len(index),16)]
        video=[e for e in entries if e[0] in (b'00dc',b'00db')]
        if len(video)!=expected:raise ValueError(f'Index count {len(video)} != declared {expected}')
        sizes=[]
        for tag,flags,offset,size in video:
            position=movi+offset
            if position+8+size>end:raise ValueError('Indexed chunk exceeds container')
            f.seek(position)
            if f.read(8)!=struct.pack('<4sI',tag,size):raise ValueError('Index/chunk mismatch')
            sizes.append(size)
        return sizes

def restore_timeline(frames,sizes):
    if not sizes or sizes[0]==0:raise ValueError('No initial image for dropped-frame timeline')
    if sum(s>0 for s in sizes)!=len(frames):raise ValueError('Decoded count differs from nonempty indexed chunks')
    restored=[];i=0
    for size in sizes:
        if size:
            restored.append(frames[i]);i+=1
        else:restored.append(restored[-1])
    return restored

def install(vision_utils):
    if getattr(vision_utils,'_stream_avi_timeline_fix',False):return
    original=vision_utils._avi_load_frames
    def load(path):
        frames=original(path)
        marker=Path(str(path)+'.done')
        if not marker.is_file():raise ValueError(f'Cache provenance missing: {path}')
        metadata=dict(line.split('=',1) for line in marker.read_text().splitlines() if '=' in line)
        expected=int(metadata['frames'])
        if len(frames)==expected:return frames
        sizes=indexed_video_sizes(path,expected)
        restored=restore_timeline(frames,sizes)
        directory=os.environ.get('STREAMO_AVI_REPAIR_LOG_DIR')
        if directory:
            p=Path(directory);p.mkdir(parents=True,exist_ok=True)
            with (p/f'avi_timeline.{os.getpid()}.jsonl').open('a') as f:
                f.write(json.dumps(dict(path=str(path),decoded=len(frames),timeline=len(restored),
                    dropped_indices=[i for i,s in enumerate(sizes) if not s],time=time.time()))+'\n')
        return restored
    vision_utils._avi_load_frames=load
    vision_utils._stream_avi_timeline_fix=True
