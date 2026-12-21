"""Depth16 SDK scale is millimeters per stored unit; GUI uses meters."""
import json
import math
from pathlib import Path

def meters_per_unit(depth):
    fmt=str(depth.get('pixel_format','')).split('.')[-1].lower()
    if fmt!='depth16':
        return None
    try:
        scale=float(depth['scale_unit_sdk'])
    except (KeyError,TypeError,ValueError):
        return None
    return scale*.001 if math.isfinite(scale) and scale>0 else None

def load_scale(root,sn):
    try:
        entry=json.loads((Path(root)/'Config/depth_scale.json').read_text(encoding='utf-8'))['cameras'][sn]
        return meters_per_unit(entry)
    except (OSError,ValueError,KeyError,TypeError):
        return None

def save_scale(root,sn,depth,source):
    if meters_per_unit(depth) is None:
        return
    p=Path(root)/'Config/depth_scale.json'
    try:
        data=json.loads(p.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        data={}
    data.setdefault('cameras',{})[sn]={
        'pixel_format':depth['pixel_format'],
        'scale_unit_sdk':float(depth['scale_unit_sdk']),
        'meters_per_unit':meters_per_unit(depth),
        'source':str(source),
        'unit_definition':'Depth16 raw * SDK scale = millimeters (local Vcamera SDK header)',
        'geometry_confirmed':False}
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(p)
