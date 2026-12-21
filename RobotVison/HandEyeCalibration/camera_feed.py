import queue,threading,time
from vision_common import connect,check,calibration,device_info

def get_snapshot(img):
    return {'array':img.to_numpy().copy(),'timestamp_sdk':int(img.time_stamp()),
      'frame_index':int(img.frame_index()),'pixel_format':str(img.pixel_format()),
      'width':int(img.width()),'height':int(img.height()),'scale_unit_sdk':float(img.scale_unit()),
      'calibration':calibration(img.calib_info())}

class CameraFeed:
    def __init__(self,events,sn):
        self.events=events; self.sn=sn; self.stop=threading.Event(); self.lock=threading.Lock()
        self.latest=None; self.worker=None
    def start(self):
        self.worker=threading.Thread(target=self.run,daemon=True); self.worker.start()
    def current(self):
        with self.lock: return self.latest
    def run(self):
        cam=None; started=False; callback_error=queue.Queue(maxsize=1)
        try:
            v,cam,info=connect(self.sn)
            mode,status=cam.GetFeature('AcquisitionMode'); check(status,'AcquisitionMode'); check(mode.SetValue(2),'Continuous capture')
            for s in [v.SensorType.Depth,v.SensorType.Texture]: check(cam.SetSensorEnabled(s,True),'Enable RGB-D')
            for s in [v.SensorType.Left,v.SensorType.Right]:
                exists,status=cam.HasSensor(s)
                if status and exists: check(cam.SetSensorEnabled(s,False),'Disable IR')
            check(cam.SetMapDepthToTextureEnabled(False),'Reset depth alignment')
            check(cam.SetMapTextureToDepthEnabled(False),'Reset texture alignment')
            check(cam.SetUndistortionEnabled(v.SensorType.Texture,False),'Texture undistortion setting')
            check(cam.SetMapDepthToTextureEnabled(True),'Enable depth-to-color alignment')
            def callback(fs):
                if self.stop.is_set(): return
                try:
                    d=fs.GetImage(v.SensorType.Depth); c=fs.GetImage(v.SensorType.Texture)
                    if not d.IsValid() or not c.IsValid(): return
                    pair=(get_snapshot(d),get_snapshot(c),time.time_ns(),time.monotonic())
                    if pair[0]['array'].ndim!=2 or pair[1]['array'].ndim!=3: raise ValueError('Unexpected decoded image format')
                    with self.lock: self.latest=pair
                except Exception as exc:
                    if callback_error.empty(): callback_error.put(str(exc))
            cam.RegisterFrameSetCallback(callback); check(cam.StartCapture(),'Start capture'); started=True
            self.events.put(('connected',device_info(info))); start=time.monotonic()
            while not self.stop.wait(.1):
                if not callback_error.empty(): raise RuntimeError(callback_error.get())
                pair=self.current()
                if time.monotonic()-(pair[3] if pair else start)>15: raise TimeoutError('15秒未收到完整RGB-D帧，请检查相机连接')
        except Exception as exc: self.events.put(('camera_error',str(exc)))
        finally:
            try:
                if cam is not None:
                    if started: cam.StopCapture()
            except Exception as exc: self.events.put(('log','停止采集：'+str(exc)))
            finally:
                if cam is not None:
                    try: cam.Disconnect()
                    except Exception: pass
                self.events.put(('disconnected',None))

