"""Offline-only GraspNet runner. Never connects to a camera or robot."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'Software/GraspNet/graspnet-baseline'


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frame', type=Path)
    p.add_argument('--official-demo', action='store_true')
    p.add_argument('--mask', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--checkpoint', type=Path, default=ROOT/'Models/graspnet/checkpoint-rs-mirror.safetensors')
    p.add_argument('--confirm-depth-geometry', action='store_true')
    p.add_argument('--depth-scale-m', type=float, default=.001)
    p.add_argument('--max-opening-m', type=float)
    p.add_argument('--min-depth-ratio', type=float, default=.35)
    a = p.parse_args()
    if bool(a.frame) == a.official_demo:
        p.error('Choose exactly one of --frame and --official-demo')
    if a.output.exists() and any(a.output.iterdir()):
        p.error('Output must be new or empty')
    if not np.isfinite(a.depth_scale_m) or a.depth_scale_m <= 0:
        p.error('Depth scale must be finite and positive')
    if not 0 < a.min_depth_ratio <= 1:
        p.error('min-depth-ratio must be in (0, 1]')
    if a.max_opening_m is not None and (not np.isfinite(a.max_opening_m) or a.max_opening_m <= 0):
        p.error('Opening must be finite and positive')
    a.output.mkdir(parents=True, exist_ok=True)
    report = dict(backend='graspnet_baseline', executable=False, valid=False,
                  source='official_demo' if a.official_demo else 'recorded',
                  grasp={'status':'blocked','reason':'no_measured_extrinsics_and_tcp'},
                  physical_validation=False, gripper_geometry_verified=False,
                  top_grasp_verified=False, scene_collision_verified=False)
    try:
        if a.official_demo:
            import scipy.io
            folder = REPO/'doc/example_data'
            color = cv2.imread(str(folder/'color.png'))
            depth = cv2.imread(str(folder/'depth.png'), cv2.IMREAD_UNCHANGED)
            meta = scipy.io.loadmat(folder/'meta.mat')
            K = meta['intrinsic_matrix']
            scale = 1/float(np.asarray(meta['factor_depth']).item())
            dist = np.zeros(5)
            target = cv2.imread(str(folder/'workspace_mask.png'),0)>0
        else:
            if not a.confirm_depth_geometry:
                raise ValueError('depth_geometry_unconfirmed')
            if a.mask is None:
                raise ValueError('SAM target mask required for recorded input')
            folder = a.frame
            meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8-sig'))
            if meta.get('alignment') != 'depth-to-color':
                raise ValueError('depth_to_color_alignment_required')
            cal = meta['color']['calibration']
            K = np.asarray(cal['K'], dtype=float)
            dist = np.asarray(cal['dist'],dtype=float)
            color = cv2.imread(str(folder/'color.png'))
            depth = np.load(folder/'depth_raw.npy',allow_pickle=False)
            target_image = cv2.imread(str(a.mask),0)
            if target_image is None: raise ValueError('cannot_read_target_mask')
            target = target_image>0
            if color is None or (cal['width'],cal['height']) != (color.shape[1],color.shape[0]):
                raise ValueError('intrinsic_resolution_mismatch')
            scale = a.depth_scale_m
        if color is None or depth is None or depth.ndim != 2 or target.shape != depth.shape or color.shape[:2] != depth.shape:
            raise ValueError('input_shape_mismatch')
        if K.shape != (3,3) or not np.isfinite(K).all() or K[0,0] <= 0 or K[1,1] <= 0:
            raise ValueError('invalid_intrinsics')
        z = depth.astype(float)*scale
        valid = np.isfinite(z)&(z>=.15)&(z<=4.)
        count = int(target.sum())
        ratio = float((valid&target).sum()/max(count,1))
        report.update(input_frame=str(folder), depth_scale_m=scale, target_pixels=count,
                      target_valid_depth_ratio=ratio)
        if count < 100 or ratio < a.min_depth_ratio:
            raise ValueError('insufficient_valid_target_depth')
        # Keep all observed scene points for collision checking; only sample target vicinity.
        v,u = np.nonzero(valid)
        rays = cv2.undistortPoints(np.stack([u,v],1).astype(float).reshape(-1,1,2),K,dist).reshape(-1,2)
        scene = np.column_stack([rays*z[v,u,None],z[v,u]]).astype(np.float32)
        colors = color[v,u,::-1].astype(float)/255
        vicinity = cv2.dilate(target.astype(np.uint8),np.ones((41,41),np.uint8))>0
        pool = scene[vicinity[v,u]]
        if len(pool)<100: raise ValueError('too_few_input_points')
        np.savez_compressed(a.output/'scene.npz',points_m=scene,colors_rgb=colors)
        if not a.checkpoint.exists() or a.checkpoint.stat().st_size < 1_000_000:
            raise ValueError('verified_pretrained_checkpoint_missing')
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA_required_for_pointnet2')
        for folder_name in ['models','utils','knn','pointnet2']:
            sys.path.insert(0,str(REPO/folder_name))
        from graspnet import GraspNet,pred_decode
        from collision_detector import ModelFreeCollisionDetector
        # Import only grasp containers, avoiding unrelated dataset evaluation dependencies.
        import importlib.util
        import types
        api_path = ROOT/'Software/GraspNet/graspnetAPI/graspnetAPI'
        package = types.ModuleType('graspnetAPI'); package.__path__=[str(api_path)]
        sys.modules['graspnetAPI']=package
        from graspnetAPI.grasp import GraspGroup
        net=GraspNet(input_feature_dim=0,num_view=300,num_angle=12,num_depth=4,
                     cylinder_radius=.05,hmin=-.02,hmax_list=[.01,.02,.03,.04],is_training=False).cuda().eval()
        if a.checkpoint.suffix != '.safetensors':
            raise ValueError('Use a verified, converted safetensors checkpoint')
        from safetensors.torch import load_file
        checkpoint=load_file(str(a.checkpoint))
        net.load_state_dict(checkpoint,strict=True)
        report['checkpoint']=str(a.checkpoint)
        report['checkpoint_origin']='third_party_mirror_not_authenticated_against_official'
        del checkpoint
        rng=np.random.default_rng(0)
        chosen=rng.choice(len(pool),20000,replace=len(pool)<20000)
        torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        with torch.inference_mode():
            output=pred_decode(net({'point_clouds':torch.from_numpy(pool[chosen][None]).cuda()}))[0].cpu().numpy()
        torch.cuda.synchronize()
        report.update(inference_seconds=time.perf_counter()-start,
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
                      raw_candidates=len(output),torch_version=torch.__version__)
        np.save(a.output/'raw_grasps.npy',output,allow_pickle=False)
        if not len(output): raise ValueError('network_returned_no_candidate')
        # Project with the same distortion model used to form the point cloud.
        keep=np.isfinite(output).all(1)&(output[:,13:16][:,2]>0)
        uv,_=cv2.projectPoints(output[:,13:16].astype(float),np.zeros(3),np.zeros(3),K,dist)
        pixels=np.rint(uv.reshape(-1,2)).astype(int)
        inside=(pixels[:,0]>=0)&(pixels[:,0]<target.shape[1])&(pixels[:,1]>=0)&(pixels[:,1]<target.shape[0])
        belongs=np.zeros(len(output),bool)
        belongs[inside]=target[pixels[inside,1],pixels[inside,0]]
        keep &= belongs&(output[:,1]>0)
        if a.max_opening_m is not None: keep &= output[:,1]<=a.max_opening_m
        gg=GraspGroup(output[keep])
        if len(gg):
            detector=ModelFreeCollisionDetector(scene,voxel_size=.005)
            # Chunking avoids allocating candidate_count x full_scene arrays at once.
            groups=[]
            for begin in range(0,len(gg),32):
                g=gg[begin:begin+32]
                groups.append(g.grasp_group_array[~detector.detect(g,approach_dist=.05,collision_thresh=.01)])
            gg=GraspGroup(np.concatenate(groups,axis=0))
            gg.nms(); gg.sort_by_score()
        np.save(a.output/'filtered_grasps.npy',gg.grasp_group_array,allow_pickle=False)
        import open3d as o3d
        cloud=o3d.geometry.PointCloud()
        cloud.points=o3d.utility.Vector3dVector(scene)
        cloud.colors=o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(str(a.output/'scene.ply'),cloud)
        mesh=o3d.geometry.TriangleMesh()
        for geometry in gg[:20].to_open3d_geometry_list(): mesh+=geometry
        if len(mesh.vertices): o3d.io.write_triangle_mesh(str(a.output/'grippers.ply'),mesh)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig=plt.figure(figsize=(10,8)); ax=fig.add_subplot(111,projection='3d')
        stride=max(1,len(scene)//15000)
        ax.scatter(*scene[::stride].T,c=colors[::stride],s=.5,alpha=.6)
        for g in gg[:10]:
            for side in [-1,1]:
                # Generic parallel-jaw wireframes, in GraspNet's X-approach frame.
                for zz in [-g.height/2,g.height/2]:
                    local=np.array([[g.depth-.06,side*g.width/2,zz],
                                    [g.depth,side*g.width/2,zz]])
                    world=local@g.rotation_matrix.T+g.translation
                    ax.plot(*world.T,color='red',linewidth=1)
            local=np.array([[g.depth-.06,-g.width/2,0],[g.depth-.06,g.width/2,0]])
            world=local@g.rotation_matrix.T+g.translation
            ax.plot(*world.T,color='red',linewidth=1)
        ax.set(xlabel='Camera X (m)',ylabel='Camera Y (m)',zlabel='Camera Z (m)',
               title='Offline GraspNet candidates | generic gripper | NOT EXECUTABLE')
        low,high=np.percentile(pool,[2,98],axis=0)
        span=np.maximum(high-low,.05); low-=span*.1; high+=span*.1
        ax.set_xlim(low[0],high[0]); ax.set_ylim(low[1],high[1]); ax.set_zlim(low[2],high[2])
        ax.set_box_aspect(high-low)
        ax.view_init(elev=-65,azim=-90)
        fig.tight_layout(); fig.savefig(a.output/'candidates_3d.png',dpi=150); plt.close(fig)
        overlay=color.copy(); candidates=[]
        for index,g in enumerate(gg[:20]):
            xyz=g.translation
            point,_=cv2.projectPoints(xyz.reshape(1,3),np.zeros(3),np.zeros(3),K,dist)
            px=tuple(np.rint(point.reshape(2)).astype(int)); cv2.circle(overlay,px,5,(0,0,255),2)
            if index<5:
                cv2.putText(overlay,f'{index+1}: w={g.width*1000:.1f}mm s={g.score:.2f}',
                            (px[0]+6,px[1]-6),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,255),1,cv2.LINE_AA)
            candidates.append(dict(camera_mm=(xyz*1000).tolist(),rotation_camera_grasp=g.rotation_matrix.tolist(),
                                   width_mm=float(g.width*1000),depth_mm=float(g.depth*1000),score=float(g.score)))
        cv2.imwrite(str(a.output/'overlay.png'),overlay)
        report.update(status='offline_network_candidates' if candidates else 'no_candidate',
                      candidates=candidates,filtered_candidates=len(gg),
                      collision_check='official_generic_gripper_observed_scene_only',
                      opening_check='unverified' if a.max_opening_m is None else 'max_width_only',
                      note='Network grasp origins are not validated surface points or TCP targets; no team execution JSON emitted.')
    except Exception as exc:
        report.update(status='rejected',reason=str(exc))
        import traceback
        (a.output/'details.txt').write_text(traceback.format_exc(),encoding='utf-8')
    save(a.output/'graspnet_report.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report.get('status')=='offline_network_candidates' else 2


if __name__=='__main__':
    raise SystemExit(main())
