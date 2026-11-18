"""Opt-in local chat preprocessing; never called for image generation/edits.

Original request is untouched. No disk cache or private image persistence.
Pixel budget bounds overview work, not a promise about model vision tokens.
"""
import base64
import copy
import io
import math

CHAT_MODELS = {'davidau-turbo-735', 'qwen3.8-27b', 'gemma4-26b-a4b', 'strata-flash-iq3s'}
DEFAULT_PIXELS = 786432
DEFAULT_SIDE = 1024


def prepare_chat(req, path):
    policy = req.get('pc_vision')
    if policy is None:
        return req
    if path.split('?')[0].rstrip('/') != '/v1/chat/completions' or req.get('model') not in CHAT_MODELS:
        raise ValueError('pc_vision is only supported by local-PC chat')
    if not isinstance(policy, dict):
        raise ValueError('pc_vision must be an object')
    mode = policy.get('mode', 'detail')
    if mode not in ('overview', 'crop', 'detail'):
        raise ValueError('pc_vision.mode must be overview, crop or detail')
    result = copy.deepcopy(req)
    result.pop('pc_vision')
    if mode == 'detail':
        return result
    from PIL import Image, ImageOps
    max_pixels = policy.get('max_pixels', DEFAULT_PIXELS)
    max_side = policy.get('max_side', DEFAULT_SIDE)
    if type(max_pixels) is not int or not 1 <= max_pixels <= DEFAULT_PIXELS:
        raise ValueError('overview max_pixels exceeds budget')
    if type(max_side) is not int or not 1 <= max_side <= DEFAULT_SIDE:
        raise ValueError('overview max_side exceeds budget')
    images = [part for msg in result.get('messages', [])
              for part in (msg.get('content', []) if isinstance(msg.get('content'), list) else [])
              if part.get('type') == 'image_url']
    if len(images) > 8:
        raise ValueError('at most eight overview images per request')
    if mode == 'overview' and max_pixels < len(images):
        raise ValueError('pixel budget smaller than image count')
    image_pixel_budget = max(1, max_pixels // max(1, len(images)))
    if mode == 'crop' and len(images) != 1:
        raise ValueError('crop requires exactly one original image')
    for part in images:
        url = part['image_url']['url']
        if not url.startswith(('data:image/png;base64,', 'data:image/jpeg;base64,')):
            raise ValueError('overview/crop requires inline PNG/JPEG; no remote fetch')
        data = base64.b64decode(url.split(',', 1)[1], validate=True)
        if len(data) > 50 * 1024 * 1024:
            raise ValueError('image exceeds 50 MiB')
        with Image.open(io.BytesIO(data)) as original:
            if original.width * original.height > 40_000_000:
                raise ValueError('image exceeds decode budget')
            image = ImageOps.exif_transpose(original)
            if mode == 'crop':
                box = policy.get('box')
                if (not isinstance(box, list) or len(box) != 4 or
                        any(type(x) is not int for x in box) or
                        not (0 <= box[0] < box[2] <= image.width and
                             0 <= box[1] < box[3] <= image.height)):
                    raise ValueError('crop box must be integer [left, top, right, bottom] in original pixels')
                image = image.crop(tuple(box))  # full detail: NO overview downscale
            else:
                scale = min(1, max_side / max(image.size),
                            math.sqrt(image_pixel_budget / (image.width * image.height)))
                if scale < 1:
                    image = image.resize((max(1, int(image.width * scale)),
                                          max(1, int(image.height * scale))), Image.Resampling.LANCZOS)
            output = io.BytesIO()
            image.save(output, format='PNG')
        part['image_url']['url'] = 'data:image/png;base64,' + base64.b64encode(output.getvalue()).decode()
    return result
