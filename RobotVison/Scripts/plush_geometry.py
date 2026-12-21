"""Surface grasp candidate heuristic; no robot control, no rigid object pose."""
import numpy as np
import cv2

def largest_component(mask):
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    if n<=1: raise ValueError('Empty segmentation')
    index=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    return labels==index

def surface_candidate(mask,depth,K,dist,scale,min_z=.15,max_z=4.,min_ratio=.35):
    mask=largest_component(mask)
    if mask.shape!=depth.shape or depth.ndim!=2: raise ValueError('Depth/mask size mismatch')
    if not np.isfinite(scale) or scale<=0: raise ValueError('Invalid meters-per-depth-unit scale')
    K=np.asarray(K,dtype=np.float64).reshape(3,3); dist=np.asarray(dist,dtype=np.float64).ravel()
    if not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0: raise ValueError('Invalid intrinsics')
    area=int(mask.sum())
    if area<100: raise ValueError('Object mask too small')
    if mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any(): raise ValueError('Object touches image boundary')
    z=depth.astype(np.float64)*scale
    valid=np.isfinite(z)&(z>=min_z)&(z<=max_z)&mask
    ratio=float(valid.sum()/area)
    if ratio<min_ratio: raise ValueError('Insufficient valid object depth')
    # Prefer thick interior regions; this does not identify anatomical torso semantics.
    distance=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    interior=mask&(distance>=max(2.,float(distance.max())*.35))
    candidates=interior&valid
    if candidates.sum()<25: raise ValueError('Too few interior depth samples')
    median=float(np.median(z[candidates]))
    mad=float(np.median(np.abs(z[candidates]-median)))
    stable=candidates&(np.abs(z-median)<=max(.02,3*1.4826*mad))
    if stable.sum()<25: raise ValueError('Unstable interior depth')
    # The pixel is always selected automatically from the network mask.
    scores=distance.copy(); scores[~stable]=-1
    v,u=np.unravel_index(np.argmax(scores),scores.shape)
    y0,y1=max(0,v-3),min(z.shape[0],v+4); x0,x1=max(0,u-3),min(z.shape[1],u+4)
    patch=z[y0:y1,x0:x1]; keep=stable[y0:y1,x0:x1]
    zz=float(np.median(patch[keep]))
    ray=cv2.undistortPoints(np.array([[[u,v]]],np.float64),K,dist).reshape(2)
    point=np.array([ray[0]*zz,ray[1]*zz,zz])
    ys,xs=np.nonzero(stable)
    stride=max(1,len(xs)//10000); xs=xs[::stride]; ys=ys[::stride]
    rays=cv2.undistortPoints(np.stack([xs,ys],axis=1).astype(np.float64).reshape(-1,1,2),K,dist).reshape(-1,2)
    xyz=np.column_stack([rays*z[ys,xs,None],z[ys,xs]])
    xy=xyz[:,:2]; cov=np.cov(xy.T); eig,vec=np.linalg.eigh(cov)
    major=vec[:,-1]; minor=np.array([-major[1],major[0]])
    yaw=float(np.arctan2(minor[1],minor[0])%np.pi)
    projection=(xy-np.median(xy,axis=0))@minor
    width=float(np.percentile(projection,95)-np.percentile(projection,5))
    aspect=float(eig[-1]/max(eig[0],1e-12))
    return {'frame':'camera_optical','unit':'m','position_m':dict(zip(['x','y','z'],point.tolist())),
      'pixel_uv':[int(u),int(v)],'closing_axis_yaw_camera_xy_rad':yaw,
      'yaw_period_rad':float(np.pi),'orientation_reliable':aspect>=1.5,
      'interior_projected_width_estimate_m':width,'valid_depth_ratio':ratio,
      'method':'network mask + thick interior + robust depth; camera-XY PCA orientation',
      'limitations':['surface point, not object center of mass','orientation is not a validated 6D grasp pose',
       'torso, table clearance, finger collisions, compliance and reachability not verified']}
