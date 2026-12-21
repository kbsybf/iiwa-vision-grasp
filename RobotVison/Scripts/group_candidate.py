"""Adapt local neural results to the team's camera-point contract (millimeters)."""
import math
from pathlib import Path

def team_candidate(report):
    frame=Path(report.get('frame_metadata') or report.get('source_image','unknown')).parent
    result={'source':'recorded','frame_id':frame.parent.name+'/'+frame.name,
      'backend':'grounding_dino_sam2','source_result_status':report.get('status'),
      'intrinsics_mode':'factory_sdk_frame_parameters',
      'autonomous_intrinsic_calibration_completed':False,
      'executable':False}
    if report.get('valid') is not True or report.get('status')!='camera_surface_candidate':
        result.update(status='reject',reason=report.get('error') or report.get('reason') or report.get('status','invalid'),
          grasp={'status':'blocked','reason':'no_candidate'})
        return result
    c=report['candidate']
    if c.get('frame')!='camera_optical' or c.get('unit')!='m':
        raise ValueError('Expected camera_optical position in meters')
    point=[float(c['position_m'][k])*1000 for k in ['x','y','z']]
    if not all(math.isfinite(v) for v in point) or point[2]<=0:
        raise ValueError('Invalid camera position')
    result.update(status='candidate',uv_px=c['pixel_uv'],camera_mm=point,
      valid_depth_ratio=c['valid_depth_ratio'],
      camera_closing_axis_yaw_rad=c['closing_axis_yaw_camera_xy_rad'],
      orientation_reliable=c['orientation_reliable'],
      grasp={'status':'blocked','reason':'no_extrinsics'},
      pending=['measured T_world_camera in mm','measured T_grasp_tcp in mm','World-frame grasp yaw and approach definition'],
      note='Camera candidate only. Camera yaw is not World yaw. No World/TCP point or plan is fabricated.')
    return result
