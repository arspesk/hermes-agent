"""PC router wire policy. Route identity, never model names, selects privacy policy."""
from urllib.parse import urlsplit


def is_pc_local(base_url, provider=None):
    url = urlsplit(str(base_url or ''))
    # Only the known Mac router origin. Provider labels cannot bless remote URLs.
    return (url.scheme == 'http' and url.hostname in ('127.0.0.1', 'localhost', '::1')
            and url.port == 9095 and url.path.rstrip('/') in ('', '/v1'))


def request_headers(base_url, provider=None, headers=None):
    result = {k: v for k, v in (headers or {}).items()
              if k.lower() not in ('x-pc-cancel-on-eof', 'x-pc-request-id')}
    if is_pc_local(base_url, provider):
        result['X-PC-Cancel-On-EOF'] = 'true'
    return result


def apply_call_policy(kwargs, provider, base_url, task):
    """Consume explicit overview semantics after resolving the actual endpoint.

    Original messages and originals on disk are preserved. Cloud calls never
    receive router extension fields. Native attachments require explicit
    pc_vision per request at the main chat call site; their default is detail.
    """
    result = dict(kwargs)
    body = dict(result.get('extra_body') or {})
    overview = body.pop('pc_vision_overview', False)
    if body:
        result['extra_body'] = body
    else:
        result.pop('extra_body', None)
    headers = request_headers(base_url, provider, result.get('extra_headers'))
    if headers:
        result['extra_headers'] = headers
    else:
        result.pop('extra_headers', None)
    if overview and task == 'vision' and is_pc_local(base_url, provider):
        body.update(pc_vision={'mode': 'overview'},
                    pc_auxiliary_task='image_overview_description')
        result['extra_body'] = body
        result['max_tokens'] = min(result.get('max_tokens') or 512, 512)
    return result


def private_image_call(kwargs, base_url):
    return is_pc_local(base_url) and any(
        isinstance(part, dict) and part.get('type') in ('image_url', 'image', 'input_image')
        for msg in kwargs.get('messages', [])
        for part in (msg.get('content', []) if isinstance(msg.get('content'), list) else []))
