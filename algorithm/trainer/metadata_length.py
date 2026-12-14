"""Exact Qwen3-VL image-token lengths without decoding full videos.

Only used inside the eager length preflight. Real training never uses the
surrogate images or processor. Cache dimensions are checked against AVI headers.
"""
import threading
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import torch
from PIL import Image

_state = threading.local()


@lru_cache(maxsize=100000)
def dimensions(path):
    import cv2
    metadata = dict(line.split('=', 1) for line in Path(path + '.done').read_text().splitlines() if '=' in line)
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot inspect AVI header: {path}')
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if width <= 0 or height <= 0:
        raise ValueError(f'Invalid dimensions: {path}')
    if 'width' in metadata and (width, height) != (int(metadata['width']), int(metadata['height'])):
        raise ValueError(f'AVI header disagrees with cache marker: {path}')
    return width, height, int(metadata['frames'])


@lru_cache(maxsize=128)
def blank(width, height):
    return Image.new('RGB', (width, height))


class LengthProcessor:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, key):
        return getattr(self.original, key)

    def __call__(self, *, text, images, return_tensors, do_resize, **kwargs):
        if return_tensors != 'pt' or do_resize or kwargs:
            raise ValueError('Unsupported processor call in metadata length preflight')
        expected = '\n'.join(['<|vision_start|><|image_pad|><|vision_end|>'] * len(images))
        if text != [expected]:
            raise ValueError('Unexpected multimodal prompt in metadata length preflight')
        patch = self.original.image_processor.patch_size
        merge = self.original.image_processor.merge_size
        grids, rendered = [], []
        for image in images:
            w, h = image.size
            if w % (patch * merge) or h % (patch * merge):
                raise ValueError('Image was not resized to the expected patch grid')
            grids.append([1, h // patch, w // patch])
            n = (h // patch) * (w // patch) // merge**2
            rendered.append('<|vision_start|>' + '<|image_pad|>' * n + '<|vision_end|>')
        ids = self.original.tokenizer.encode('\n'.join(rendered), add_special_tokens=False)
        return dict(input_ids=torch.tensor([ids]), image_grid_thw=torch.tensor(grids))


def install_image_hooks():
    from swift.llm.template.base import Template
    from swift.llm.template import vision_utils
    if getattr(Template, '_stream_metadata_hooks', False):
        return
    from avi_timeline import install as install_timeline
    install_timeline(vision_utils)
    original_load = Template._load_image
    original_frame = vision_utils._avi_get_frame

    def load(image, load_images):
        if getattr(_state, 'active', False):
            value = image.get('path') if isinstance(image, dict) else image
            if not isinstance(value, str) or '::' not in value:
                raise ValueError('Metadata preflight requires compact AVI frame references')
            path, index = value.rsplit('::', 1)
            w, h, count = dimensions(path)
            if not 0 <= int(index) < count:
                raise ValueError('Frame index exceeds cache metadata')
            return blank(w, h)
        return original_load(image, load_images)

    def strict_frame(path, index):
        if index < 0:
            raise IndexError('Negative frame index')
        frame = original_frame(path, index)
        frames = vision_utils._avi_tl.cache[path]
        if index >= len(frames):
            raise IndexError(f'Requested frame {index}, decoded only {len(frames)} frames: {path}')
        return frame

    Template._load_image = staticmethod(load)
    vision_utils._avi_get_frame = strict_frame
    Template._stream_metadata_hooks = True


@contextmanager
def metadata_length_context(template):
    import qwen_vl_utils
    install_image_hooks()
    original = template.processor
    if original.__class__.__name__ != 'Qwen3VLProcessor':
        raise ValueError('Metadata length optimization is validated only for Qwen3VLProcessor')
    if getattr(_state, 'active', False):
        raise RuntimeError('Nested metadata preflight')
    _state.active = True
    template.processor = LengthProcessor(original)
    original_fetch = qwen_vl_utils.fetch_image
    resized = {}

    def fetch(element, **kwargs):
        if set(element) != {'image'} or not isinstance(element['image'], Image.Image):
            raise ValueError('Unexpected image element in metadata preflight')
        key = (element['image'].size, tuple(sorted(kwargs.items())))
        if key not in resized:
            resized[key] = original_fetch(element, **kwargs)
        return resized[key]

    qwen_vl_utils.fetch_image = fetch
    try:
        yield
    finally:
        qwen_vl_utils.fetch_image = original_fetch
        template.processor = original
        _state.active = False
