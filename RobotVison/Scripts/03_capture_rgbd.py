"""Press S to save a paired frame; Q to quit. Raw depth is saved as NPY."""
import argparse,queue,time,traceback
import numpy as np
import cv2
from vision_common import connect,check,device_info,new_run,write_json,calibration

def snapshot(img):
    return {'array':img.to_numpy().copy(),'timestamp_sdk':int(img.time_stamp()),
      'frame_index':int(img.frame_index()),'pixel_format':str(img.pixel_format()),
      'width':int(img.width()),'height':int(img.height()),'scale_unit_sdk':float(img.scale_unit()),
      'calibration':calibration(img.calib_info())}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sn',default='207000120550')
    p.add_argument('--alignment',choices=['none','depth-to-color'],default='none')
    p.add_argument('--max-seconds',type=float,default=300)
    a=p.parse_args()
    if a.max_seconds<=0: p.error('max-seconds must be positive')
    v,cam,info=connect(a.sn); q=queue.Queue(maxsize=2); errors=queue.Queue(); started=False
    run=None; count=0
    def callback(fs):
        try:
            d=fs.GetImage(v.SensorType.Depth); c=fs.GetImage(v.SensorType.Texture)
            if not d.IsValid() or not c.IsValid(): return
            if q.full(): return
            # Copy pixel buffers inside callback, avoiding reuse by the SDK.
            q.put_nowait((snapshot(d),snapshot(c),time.time_ns()))
        except Exception:
            if errors.empty(): errors.put(traceback.format_exc())
    try:
        mode,status=cam.GetFeature('AcquisitionMode'); check(status,'Get acquisition mode'); check(mode.SetValue(2),'Continuous mode')
        for sensor in [v.SensorType.Depth,v.SensorType.Texture]: check(cam.SetSensorEnabled(sensor,True),'Enable sensor')
        for sensor in [v.SensorType.Left,v.SensorType.Right]:
            has,status=cam.HasSensor(sensor)
            if status and has: check(cam.SetSensorEnabled(sensor,False),'Disable unused IR stream')
        check(cam.SetMapDepthToTextureEnabled(False),'Disable depth mapping')
        check(cam.SetMapTextureToDepthEnabled(False),'Disable color mapping')
        # Internal calibration uses original texture pixels, not rectified pixels.
        check(cam.SetUndistortionEnabled(v.SensorType.Texture,False),'Disable texture undistortion')
        if a.alignment=='depth-to-color': check(cam.SetMapDepthToTextureEnabled(True),'Align depth to color')
        run=new_run('rgbd'); write_json(run/'session.json',{
          'device':device_info(info),'sdk_version':v.GetVersionString(),'alignment_requested':a.alignment,
          'texture_undistortion_requested':False,'timestamp_unit':'SDK unit not yet verified; host timestamp is Unix ns',
          'depth_scale_note':'scale_unit_sdk recorded verbatim; do not assume it is meters per unit',
          'pairing':'same SDK FrameSet; per-channel index/timestamp retained, physical synchronization not independently verified',
          'resolution':'current camera mode; script does not change resolution/exposure/gain'})
        cam.RegisterFrameSetCallback(callback); check(cam.StartCapture(),'Start capture'); started=True
        start=time.monotonic(); last=start
        cv2.namedWindow('Color - S save Q quit',cv2.WINDOW_NORMAL); cv2.namedWindow('Depth preview',cv2.WINDOW_NORMAL)
        print('Preview rotated 180 degrees; saved pixels and calibration remain in SDK orientation.')
        print('S saves CURRENT displayed pair in original SDK orientation. Q quits. Output:',run)
        while time.monotonic()-start<a.max_seconds:
            if not errors.empty(): raise RuntimeError(errors.get())
            try: depth,color,host=q.get(timeout=.03)
            except queue.Empty:
                if cv2.waitKey(1)&255==ord('q'): break
                if time.monotonic()-last>15: raise TimeoutError('No complete RGB-D frames for 15 seconds')
                continue
            last=time.monotonic(); d=depth['array']; c=color['array']
            if d.ndim!=2: raise ValueError('Expected 2D numeric depth')
            if c.ndim!=3 or c.shape[2]!=3: raise ValueError('SDK texture is not decoded 3-channel BGR; inspect pixel format')
            valid=np.isfinite(d)&(d>0); vis=np.zeros(d.shape,np.uint8)
            if valid.any():
                low,high=np.percentile(d[valid],[2,98]); vis[valid]=np.clip((d[valid]-low)/max(float(high-low),1)*255,0,255).astype(np.uint8)
            colored=cv2.applyColorMap(vis,cv2.COLORMAP_TURBO); colored[~valid]=0
            # Rotate previews only. Save original SDK pixels with original calibration.
            cv2.imshow('Color - S save Q quit',cv2.rotate(c,cv2.ROTATE_180))
            cv2.imshow('Depth preview',cv2.rotate(colored,cv2.ROTATE_180))
            key=cv2.waitKey(1)&255
            if key==ord('q'): break
            if key==ord('s'):
                frame=run/f'{count:06d}'; frame.mkdir(exist_ok=False)
                np.save(frame/'depth_raw.npy',d,allow_pickle=False)
                np.save(frame/'color_bgr.npy',c,allow_pickle=False)
                ok,buf=cv2.imencode('.png',c)
                if not ok: raise RuntimeError('PNG encoding failed')
                buf.tofile(frame/'color.png')
                meta={'host_received_unix_ns':host,'alignment':a.alignment,
                  'depth':{k:x for k,x in depth.items() if k!='array'},
                  'color':{k:x for k,x in color.items() if k!='array'},
                  'depth_dtype':str(d.dtype),'nonzero_finite_ratio':float(valid.mean()),
                  'validity_note':'Finite and >0 only; device-specific invalid sentinels still require verification'}
                write_json(frame/'metadata.json',meta); count+=1; print('Saved:',frame)
    finally:
        try:
            if started: cam.StopCapture()
        finally:
            cam.Disconnect(); cv2.destroyAllWindows()
            if run: write_json(run/'summary.json',{'saved_pairs':count,'hardware_accuracy_verified':False})

if __name__=='__main__': main()
