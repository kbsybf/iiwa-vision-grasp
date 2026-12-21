"""Single image-channel chessboard calibration; no camera or robot control."""
import argparse, csv, json
from pathlib import Path
import cv2
import numpy as np

def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images', required=True, type=Path)
    ap.add_argument('--cols', required=True, type=int, help='Inner corners across columns')
    ap.add_argument('--rows', required=True, type=int, help='Inner corners across rows')
    ap.add_argument('--square-mm', required=True, type=float)
    ap.add_argument('--output', required=True, type=Path, help='New empty output directory')
    a=ap.parse_args()
    if a.cols<3 or a.rows<3 or a.square_mm<=0: ap.error('Invalid board dimensions')
    if not a.images.is_dir(): ap.error('Image directory does not exist')
    if a.output.exists() and any(a.output.iterdir()): ap.error('Use a new empty output directory')
    files=sorted(p for p in a.images.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'})
    if not files: ap.error('No supported images')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'corners').mkdir(exist_ok=True)
    obj=np.zeros((a.cols*a.rows,3),np.float32)
    obj[:,:2]=np.mgrid[0:a.cols,0:a.rows].T.reshape(-1,2)*(a.square_mm/1000.0)
    objects=[]; points=[]; accepted=[]; rejected=[]; size=None
    for f in files:
        image=cv2.imdecode(np.fromfile(f,dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            rejected.append({'file':f.name,'reason':'Unreadable image'}); continue
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY); current=(gray.shape[1],gray.shape[0])
        if size is not None and current!=size:
            rejected.append({'file':f.name,'reason':'Resolution differs'}); continue
        ok,corners=cv2.findChessboardCornersSB(gray,(a.cols,a.rows),cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            rejected.append({'file':f.name,'reason':'Board not found'}); continue
        size=current; objects.append(obj.copy()); points.append(corners); accepted.append(f.name)
        cv2.drawChessboardCorners(image,(a.cols,a.rows),corners,True)
        success,encoded=cv2.imencode('.png',image)
        if success: encoded.tofile(a.output/'corners'/(f.name+'.png'))
    (a.output/'rejected.json').write_text(json.dumps(rejected,ensure_ascii=False,indent=2),encoding='utf-8')
    if len(points)<10: ap.error('Need at least 10 valid images; inspect rejected.json and collect diverse views')
    rms,K,dist,rvecs,tvecs=cv2.calibrateCamera(objects,points,size,None,None)
    rows=[]; total=0; count=0
    for name,op,ip,rv,tv in zip(accepted,objects,points,rvecs,tvecs):
        projected,_=cv2.projectPoints(op,rv,tv,K,dist)
        d=ip.reshape(-1,2)-projected.reshape(-1,2)
        squares=np.sum(d*d,axis=1); total+=float(squares.sum()); count+=len(squares)
        rows.append([name,float(np.sqrt(squares.mean())),float(np.sqrt(squares).max()),len(squares)])
    result={'model':'opencv_pinhole_5_coefficients','image_width':size[0],'image_height':size[1],
      'K':K.tolist(),'dist':dist.ravel().tolist(),'dist_order':['k1','k2','p1','p2','k3'],
      'board_inner_cols':a.cols,'board_inner_rows':a.rows,'square_m':a.square_mm/1000,
      'opencv_rms_px':float(rms),'recomputed_rms_px':float(np.sqrt(total/count)),
      'valid_images':len(points),'translation_unit':'m','images':accepted,
      'note':'Training reprojection error only; does not establish metric depth or hand-eye accuracy'}
    (a.output/'intrinsics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (a.output/'per_image_error.csv').open('w',newline='',encoding='utf-8-sig') as out:
        w=csv.writer(out); w.writerow(['file','rmse_px','max_corner_error_px','corner_count']); w.writerows(rows)
    print('Valid images:',len(points),'RMS px:',result['recomputed_rms_px'])
    print('Saved:',a.output.resolve())

if __name__=='__main__': run()
