import json
from pathlib import Path
from datetime import datetime
import numpy as np

ROOT=Path(__file__).resolve().parent.parent

def new_run(kind):
    p=ROOT/'Data'/kind/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    p.mkdir(parents=True,exist_ok=False)
    return p

def write_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def check(status,label):
    if not status: raise RuntimeError(label+': '+status.message())

def discover():
    import vcamera as v
    check(v.CameraUtils.Init(True),'SDK initialization')
    return v, v.CameraUtils.DiscoverCameras()

def connect(sn):
    v,infos=discover()
    matches=[i for i in infos if i.serial_number==sn] if sn else infos
    if not matches: raise RuntimeError('Camera not discovered. Check power/network and close Viewer before connecting.')
    if len(matches)!=1: raise RuntimeError('Multiple cameras: select --sn explicitly.')
    info=matches[0]
    cam=v.CameraFactory.GetCameraBySerialNumber(info.serial_number)
    check(cam.Connect(),'Camera connection')
    return v,cam,info

def device_info(i):
    return {k:str(getattr(i,k)) for k in ['model','serial_number','firmware_version']}

def calibration(c):
    return {'width':int(c.intrinsic.width),'height':int(c.intrinsic.height),
      'K':np.asarray(c.intrinsic.matrix).tolist(),
      'dist':np.asarray(c.distortion.coefficients).tolist(),
      'extrinsic_sdk':np.asarray(c.extrinsic.matrix).tolist(),
      'note':'SDK extrinsic direction and length units must be checked; this is not a hand-eye matrix.'}
