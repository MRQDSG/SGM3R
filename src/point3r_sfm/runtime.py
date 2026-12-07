from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[2]
def bootstrap():
    point=Path(os.environ.get('POINT3R_SOURCE',ROOT/'third_party/point3r')).resolve()
    slot=Path(os.environ.get('SLOT3R_SOURCE',ROOT/'third_party/slot3r')).resolve()
    for p in [point/'src/croco',point/'src',slot]:
        if str(p) not in sys.path:sys.path.insert(0,str(p))
    return point,slot

def load_config(path):
    import json
    from .b_holdout import MODES
    cfg=json.loads(Path(path).read_text())
    allowed={'method','data_root','checkpoint','checkpoint_sha256','output_root','max_frames','scenes','dataset','schedule','keyframe_interval','query_interval','query_reference_limit','pnp_max_error','audit_B','b_holdout','local_extension'}
    extra=set(cfg)-allowed
    if extra:raise ValueError('unknown config keys: '+', '.join(sorted(extra)))
    if cfg.get('method','SGM3R') not in ('AR','SGM3R'):raise ValueError('only the frozen SGM3R (historical AR) main method is supported')
    if 'max_frames' in cfg and cfg['max_frames'] not in [300,400,500]:raise ValueError('use the frozen300/400/500 protocols')
    if cfg.get('dataset','nrgbd') not in ('nrgbd','7scenes'):
        raise ValueError('dataset must be nrgbd or 7scenes')
    if cfg.get('schedule','adaptive') not in ('adaptive','map4_query4','map8_query4'):
        raise ValueError('schedule must be adaptive, map4_query4, or map8_query4')
    for key in ('keyframe_interval', 'query_interval'):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < 1):
            raise ValueError(f'{key} must be a positive integer')
    if 'query_interval' in cfg and cfg.get('schedule', 'adaptive') == 'adaptive':
        raise ValueError('query_interval requires a fixed query schedule')
    limit = cfg.get("query_reference_limit")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("query_reference_limit must be a positive integer")
    max_error = cfg.get('pnp_max_error', 12.0)
    if type(max_error) not in (int, float) or not 0 < max_error < float('inf'):
        raise ValueError('pnp_max_error must be a positive finite number of pixels')
    if type(cfg.get("audit_B", True)) is not bool:
        raise ValueError("audit_B must be a boolean")
    if cfg.get('b_holdout', 'off') not in MODES:
        raise ValueError('b_holdout must be off, reserve, or selective')
    if type(cfg.get('local_extension', False)) is not bool:
        raise ValueError('local_extension must be a boolean')
    return cfg

def load_point3r_checkpoint(model_class, path):
    """Handle both released checkpoint metadata formats."""
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch

    original = torch.load
    def load(*args, **kwargs):
        checkpoint = original(*args, **kwargs)
        if isinstance(checkpoint.get('args'), dict):
            checkpoint['args'] = SimpleNamespace(**checkpoint['args'])
        return checkpoint

    with patch.object(torch, 'load', load):
        return model_class.from_pretrained(str(path))
