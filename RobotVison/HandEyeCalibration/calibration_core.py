"""Eye-to-hand calibration. T_a_b maps points from b to a. All stored lengths: mm."""
import json, math
from pathlib import Path
import cv2
import numpy as np

def write_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def transform(R,t):
    T=np.eye(4); T[:3,:3]=R; T[:3,3]=np.asarray(t).reshape(3); return T

def robot_matrix(values,length_unit,angle_unit):
    v=np.asarray(values,float)
    if v.shape!=(6,) or not np.isfinite(v).all(): raise ValueError('XYZABC must be six finite numbers')
    if length_unit not in ('mm','m') or angle_unit not in ('deg','rad'): raise ValueError('Select length and angle units')
    x,y,z=v[:3]*(1000 if length_unit=='m' else 1)
    a,b,c=v[3:]*(math.pi/180 if angle_unit=='deg' else 1)
    ca,sa,cb,sb,cc,sc=math.cos(a),math.sin(a),math.cos(b),math.sin(b),math.cos(c),math.sin(c)
    R=np.array([[ca,-sa,0],[sa,ca,0],[0,0,1]])@np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])@np.array([[1,0,0],[0,cc,-sc],[0,sc,cc]])
    return transform(R,[x,y,z])

def board_points(settings):
    cols,rows=int(settings['cols']),int(settings['rows']); size=float(settings['square_mm'])
    if min(cols,rows)<3 or not math.isfinite(size) or size<=0: raise ValueError('Invalid chessboard dimensions')
    obj=np.zeros((cols*rows,3),np.float64); obj[:,:2]=np.mgrid[:cols,:rows].T.reshape(-1,2)*size
    return obj

def detect(image,calib,settings):
    if image.shape[:2]!=(int(calib['height']),int(calib['width'])): raise ValueError('Image/calibration size mismatch')
    K=np.asarray(calib['K'],float).reshape(3,3); dist=np.asarray(calib['dist'],float).reshape(-1)
    if not np.isfinite(K).all() or not np.isfinite(dist).all() or min(K[0,0],K[1,1])<=0: raise ValueError('Invalid camera intrinsics')
    if len(dist) not in (4,5,8,12,14): raise ValueError('Unsupported OpenCV distortion coefficients')
    obj=board_points(settings)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    found,corners=cv2.findChessboardCornersSB(gray,(settings['cols'],settings['rows']),flags=cv2.CALIB_CB_NORMALIZE_IMAGE|cv2.CALIB_CB_EXHAUSTIVE)
    if not found: raise ValueError('未检测到完整棋盘格。检查内角点数、清晰度、反光和遮挡。')
    ok,r,t=cv2.solvePnP(obj,corners,K,dist,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: raise ValueError('PnP failed')
    R=cv2.Rodrigues(r)[0]; pts=(R@obj.T+t).T
    if (pts[:,2]<=0).any(): raise ValueError('Board behind camera')
    projected=cv2.projectPoints(obj,r,t,K,dist)[0]
    rmse=float(np.sqrt(np.mean(np.sum((projected.reshape(-1,2)-corners.reshape(-1,2))**2,axis=1))))
    if rmse>2: raise ValueError(f'Reprojection error too large: {rmse:.3f} px (>2 px)')
    overlay=image.copy(); cv2.drawChessboardCorners(overlay,(settings['cols'],settings['rows']),corners,True)
    cv2.drawFrameAxes(overlay,K,dist,r,t,settings['square_mm']*2)
    return {'T_camera_board':transform(R,t).tolist(),'reprojection_rmse_px':rmse,'corners_raw_px':corners.reshape(-1,2).tolist(),'calibration':calib},overlay

def mean_transform(items):
    U,_,Vt=np.linalg.svd(sum(T[:3,:3] for T in items))
    R=U@np.diag([1,1,np.linalg.det(U@Vt)])@Vt
    return transform(R,np.mean([T[:3,3] for T in items],axis=0))

def coverage(robot):
    vectors=np.array([cv2.Rodrigues(robot[0][:3,:3].T@T[:3,:3])[0].ravel() for T in robot[1:]])
    singular=np.linalg.svd(vectors,compute_uv=False)
    if len(singular)<2 or singular[1]<0.15: raise ValueError('姿态变化不足：需要绕至少两个不同方向明显倾斜，不能只平移或绕单轴旋转。')
    return singular.tolist()

def solve_samples(samples,settings):
    train=[s for s in samples if s['split']=='train']; val=[s for s in samples if s['split']=='validation']
    if len(train)<10: raise ValueError('至少需要10组训练样本，建议20–30组，并另采至少3组验证样本。')
    G=[np.asarray(s['T_world_end'],float) for s in train]; C=[np.asarray(s['T_camera_board'],float) for s in train]
    singular=coverage(G)
    # External fixed camera: feed inverse robot poses (World -> end) to OpenCV.
    invG=[np.linalg.inv(T) for T in G]
    R,t=cv2.calibrateHandEye([T[:3,:3] for T in invG],[T[:3,3] for T in invG],
        [T[:3,:3] for T in C],[T[:3,3] for T in C],method=cv2.CALIB_HAND_EYE_PARK)
    X=transform(R,t)
    if not np.isfinite(X).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1,atol=1e-5): raise ValueError('Hand-eye solver returned invalid transform')
    # G_i @ Y = X @ C_i ; Y is the constant board -> end transform.
    Y=mean_transform([np.linalg.inv(g)@X@c for g,c in zip(G,C)])
    obj=board_points(settings); h=np.c_[obj,np.ones(len(obj))]
    residuals=[]
    for s in samples:
        g=np.asarray(s['T_world_end']); c=np.asarray(s['T_camera_board'])
        left=g@Y; right=X@c
        errors=np.linalg.norm((left@h.T-right@h.T)[:3],axis=0)
        angle=math.degrees(np.linalg.norm(cv2.Rodrigues(left[:3,:3].T@right[:3,:3])[0]))
        residuals.append({'sample_id':s['sample_id'],'split':s['split'],'corner_rmse_mm':float(np.sqrt(np.mean(errors**2))),'max_corner_error_mm':float(errors.max()),'rotation_error_deg':float(angle)})
    def stats(split):
        r=[x for x in residuals if x['split']==split]
        return {'count':len(r),'mean_corner_rmse_mm':float(np.mean([x['corner_rmse_mm'] for x in r])) if r else None,'max_corner_error_mm':max([x['max_corner_error_mm'] for x in r],default=None)}
    vs=stats('validation'); passed=len(val)>=3 and vs['max_corner_error_mm']<20
    return {'schema_version':1,'setup':'eye-to-hand','status':'validation_consistent' if passed else 'provisional_needs_validation',
        'matrix_definition':'T_world_camera maps camera optical coordinates to the selected robot World reference',
        'translation_unit':'mm','T_world_camera':X.tolist(),'T_camera_world':np.linalg.inv(X).tolist(),'T_end_board':Y.tolist(),
        'settings':settings,'train':stats('train'),'validation':vs,'residuals':residuals,'rotation_excitation_singular_values_rad':singular,
        'method':'OpenCV PARK; inverse(T_world_end) supplied as gripper2base',
        'validation_note':'Held-out board consistency only. Not independent robot pointing accuracy. Max <20mm is a provisional screening threshold.',
        'robot_executable':False,'warning':'Verify real pointing accuracy, World definition, TCP and grasp geometry before use. No robot commands sent.'}

def solve_session(folder):
    folder=Path(folder); settings=json.loads((folder/'session.json').read_text(encoding='utf-8'))
    samples=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((folder/'samples').glob('*/sample.json'))]
    if not samples: raise ValueError('No samples')
    first=samples[0]['calibration']
    for s in samples:
        cal=s['calibration']
        if cal['width']!=first['width'] or cal['height']!=first['height'] or not np.allclose(cal['K'],first['K']) or not np.allclose(cal['dist'],first['dist']): raise ValueError('Camera intrinsics changed within session; create a new session')
    return solve_samples(samples,settings)
