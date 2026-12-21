"""Local RGB-D preview; visualization only, never changes network candidates."""
import json
from pathlib import Path
import cv2
import numpy as np


class GraspPreview:
    def __init__(self, output):
        self.output=Path(output)
        self.report=json.loads((self.output/'graspnet/graspnet_report.json').read_text(encoding='utf-8'))
        segment=json.loads((self.output/'grasp.json').read_text(encoding='utf-8'))
        frame=Path(segment['source_image']).parent
        self.color=cv2.imread(str(frame/'color.png'))
        self.mask=cv2.imread(str(self.output/'mask.png'),0)>0
        meta=json.loads((frame/'metadata.json').read_text(encoding='utf-8-sig'))
        self.K=np.asarray(meta['color']['calibration']['K'],float)
        self.dist=np.asarray(meta['color']['calibration']['dist'],float)
        with np.load(self.output/'graspnet/scene.npz',allow_pickle=False) as data:
            points=data['points_m']
        uv,_=cv2.projectPoints(points.astype(float),np.zeros(3),np.zeros(3),self.K,self.dist)
        pix=np.rint(uv.reshape(-1,2)).astype(int)
        h,w=self.mask.shape
        inside=(pix[:,0]>=0)&(pix[:,0]<w)&(pix[:,1]>=0)&(pix[:,1]<h)
        belongs=np.zeros(len(points),bool)
        belongs[inside]=self.mask[pix[inside,1],pix[inside,0]]
        target=points[belongs]
        if len(target)<3: raise ValueError('No target cloud to preview')
        self.center=np.median(target,axis=0)
        lo,hi=np.percentile(target,[1,99],axis=0)
        self.span=max(float(np.max(hi-lo)),.08)
        # Geometry only: voxel-sample target XYZ, with no RGB texture or scene backdrop.
        _,indices=np.unique(np.floor(target/.002).astype(np.int64),axis=0,return_index=True)
        self.points=target[indices]
        self.target_begin=0

    def wire(self,index):
        c=self.report['candidates'][index]
        width=c['width_mm']/1000; depth=c['depth_mm']/1000
        R=np.asarray(c['rotation_camera_grasp']); t=np.asarray(c['camera_mm'])/1000
        segments=[]
        for side in [-1,1]:
            for z in [-.01,.01]:
                segments.append([[depth-.06,side*width/2,z],[depth,side*width/2,z]])
            for x in [depth-.06,depth]:
                segments.append([[x,side*width/2,-.01],[x,side*width/2,.01]])
        segments.append([[depth-.06,-width/2,0],[depth-.06,width/2,0]])
        return np.asarray(segments)@R.T+t

    def render(self,index=0,yaw=0,elevation=15):
        c=self.report['candidates'][index]; lines=self.wire(index)
        # The photo tab remains separate from the geometry-only point-cloud tab.
        color=cv2.rotate(self.color,cv2.ROTATE_180)
        def image_uv(points):
            uv,_=cv2.projectPoints(np.asarray(points,float).reshape(-1,3),np.zeros(3),np.zeros(3),self.K,self.dist)
            return np.rint(np.array([self.color.shape[1]-1,self.color.shape[0]-1])-uv.reshape(-1,2)).astype(int)
        for line in lines:
            a,b=image_uv(line); cv2.line(color,tuple(a),tuple(b),(0,100,255),3,cv2.LINE_AA)
        uv=image_uv(np.asarray(c['camera_mm'])/1000)[0]
        cv2.drawMarker(color,tuple(uv),(0,0,255),cv2.MARKER_CROSS,22,2)
        cv2.putText(color,f"#{index+1}  score={c['score']:.3f}  width={c['width_mm']:.1f} mm",(20,35),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2,cv2.LINE_AA)
        W,H=1000,650; canvas=np.full((H,W,3),(38,29,23),np.uint8)
        a,b=np.deg2rad([yaw,elevation])
        Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
        Rx=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]])
        # Camera is mounted upside-down: displayed right is -X, displayed up is +Y.
        # Flip Z too to preserve a proper rotation (determinant +1).
        rotation=Rx@Ry@np.diag([-1,1,-1])
        extent=max(self.span,float(np.max(np.abs(lines-self.center)))*2,.10)
        factor=min(W*.72,H*.66)/extent
        def project(points):
            v=(np.asarray(points)-self.center)@rotation.T
            return np.column_stack([W/2+v[...,0]*factor,H*.55-v[...,1]*factor]),v[...,2]
        xy,z=project(self.points)
        # Keep visible gaps between projected samples; never fill triangles or use a photo.
        occupied=set()
        for i in np.argsort(z)[::-1]:
            x,y=np.rint(xy[i]).astype(int)
            cell=(x//5,y//5)
            if 0<=x<W and 55<=y<H-65 and cell not in occupied:
                occupied.add(cell)
                cv2.circle(canvas,(x,y),1,(245,210,125),-1)
        for line in lines:
            xy,_=project(line)
            cv2.line(canvas,tuple(np.rint(xy[0]).astype(int)),tuple(np.rint(xy[1]).astype(int)),(0,125,255),3,cv2.LINE_AA)
        origin=np.asarray(c['camera_mm'])/1000
        xy,_=project([origin]); cv2.drawMarker(canvas,tuple(np.rint(xy[0]).astype(int)),(0,230,255),cv2.MARKER_CROSS,16,2)
        for i,(label,tint) in enumerate([('X',(90,90,255)),('Y',(90,255,90)),('Z',(255,150,70))]):
            ends=np.array([self.center,self.center+np.eye(3)[i]*extent*.16])
            xy,_=project(ends); xy=np.rint(xy).astype(int)
            cv2.arrowedLine(canvas,tuple(xy[0]),tuple(xy[1]),tint,2,cv2.LINE_AA)
            cv2.putText(canvas,label,tuple(xy[1]+5),cv2.FONT_HERSHEY_SIMPLEX,.5,tint,1,cv2.LINE_AA)
        cv2.putText(canvas,f"Target cloud | Candidate #{index+1} | score {c['score']:.3f}",(25,35),cv2.FONT_HERSHEY_SIMPLEX,.7,(240,240,240),2,cv2.LINE_AA)
        cv2.putText(canvas,'Cyan: XYZ samples only (no photo texture) | Orange: generic gripper',(25,H-45),cv2.FONT_HERSHEY_SIMPLEX,.55,(210,210,210),1,cv2.LINE_AA)
        cv2.putText(canvas,'Camera frame | Visualization only | NOT a calibrated TCP target',(25,H-20),cv2.FONT_HERSHEY_SIMPLEX,.55,(210,210,210),1,cv2.LINE_AA)
        return color,canvas
