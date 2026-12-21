"""Grounding DINO + SAM2.1 neural segmentation; optional RGB-D surface candidate."""
import os
from pathlib import Path
os.environ.setdefault('HF_HOME',str(Path(__file__).resolve().parent.parent/'Models'/'huggingface'))
import argparse,json,gc,traceback,inspect
from datetime import datetime,timezone
import numpy as np
import cv2
from plush_geometry import largest_component,surface_candidate
from group_candidate import team_candidate

DETECTOR='IDEA-Research/grounding-dino-tiny'
SEGMENTER='facebook/sam2.1-hiera-tiny'

def neural_segment(bgr,prompt,device,threshold):
    import torch
    from PIL import Image
    from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,Sam2Processor,Sam2Model
    if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use --device cpu or install CUDA PyTorch')
    image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    text=prompt.lower().strip()
    if not text.endswith('.'): text+='.'
    print('Loading neural detector:',DETECTOR,flush=True)
    processor=AutoProcessor.from_pretrained(DETECTOR, revision='a2bb814dd30d776dcf7e30523b00659f4f141c71')
    model=AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR, revision='a2bb814dd30d776dcf7e30523b00659f4f141c71').to(device).eval()
    inputs=processor(images=image,text=text,return_tensors='pt').to(device)
    with torch.inference_mode(): outputs=model(**inputs)
    post=processor.post_process_grounded_object_detection
    # Transformers renamed box_threshold to threshold between versions.
    kw={'box_threshold' if 'box_threshold' in inspect.signature(post).parameters else 'threshold':threshold}
    result=post(outputs,inputs.input_ids,text_threshold=.25,target_sizes=[image.size[::-1]],**kw)[0]
    boxes=result['boxes'].detach().cpu().numpy(); scores=result['scores'].detach().cpu().numpy()
    labels=result.get('text_labels',result.get('labels',[]))
    if len(boxes)==0: raise ValueError('No plush toy detected; try a clearer image or a more specific English --prompt')
    order=np.argsort(-scores); selected=int(order[0])
    if len(order)>1:
        b1,b2=boxes[order[0]],boxes[order[1]]
        overlap=np.maximum(0,np.minimum(b1[2:],b2[2:])-np.maximum(b1[:2],b2[:2])).prod()
        union=np.maximum(0,b1[2:]-b1[:2]).prod()+np.maximum(0,b2[2:]-b2[:2]).prod()-overlap
        if scores[order[1]]>=scores[order[0]]*.85 and overlap/max(union,1e-9)<.3:
            raise ValueError('Multiple similarly scored targets; first version requires one separated plush toy')
    box=boxes[selected].tolist(); confidence=float(scores[selected]); label=str(labels[selected]) if len(labels)>selected else text
    del model,inputs,outputs,processor,result; gc.collect()
    if device=='cuda': torch.cuda.empty_cache()
    print('Loading neural segmenter:',SEGMENTER,flush=True)
    processor=Sam2Processor.from_pretrained(SEGMENTER, revision='de431c4043854a71d8101e17995dfe596bf101a5')
    model=Sam2Model.from_pretrained(SEGMENTER, revision='de431c4043854a71d8101e17995dfe596bf101a5').to(device).eval()
    inputs=processor(images=image,input_boxes=[[box]],return_tensors='pt').to(device)
    with torch.inference_mode(): outputs=model(**inputs,multimask_output=False)
    masks=processor.post_process_masks(outputs.pred_masks.cpu(),inputs['original_sizes'].cpu())[0]
    mask=masks[0,0].numpy()>0
    mask=largest_component(mask)
    area=float(mask.mean())
    if area<.001 or area>.8: raise ValueError('Segmentation area implausible; inspect scene and detection prompt')
    quality=float(outputs.iou_scores.detach().cpu().reshape(-1)[0])
    return mask,{'detector':DETECTOR,'segmenter':SEGMENTER,'text':text,'label':label,
      'detector_score':confidence,'sam_predicted_iou':quality,'bbox_xyxy':box,'device':device}

def save_json(p,value): p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--image',type=Path,help='RGB photo: segmentation only, no metric XYZ')
    src.add_argument('--frame',type=Path,help='03_capture_rgbd saved pair folder')
    p.add_argument('--output',type=Path)
    p.add_argument('--prompt',default='a stuffed unicorn toy. a plush toy.')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--threshold',type=float,default=.3)
    p.add_argument('--depth-scale-m',type=float,help='Verified meters per stored depth unit, not assumed from SDK field')
    p.add_argument('--confirm-depth-geometry',action='store_true',help='Confirm optical-Z depth, matching texture pixel calibration and depth invalid codes')
    p.add_argument('--max-opening-m',type=float,help='Optional measured maximum gripper opening')
    a=p.parse_args()
    if not 0<a.threshold<1: p.error('threshold must be between 0 and 1')
    if a.max_opening_m is not None and a.max_opening_m<=0: p.error('max-opening-m must be positive')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out=a.output or Path(__file__).resolve().parent.parent/'Results'/('plush_'+stamp)
    if out.exists() and any(out.iterdir()): p.error('Use a new empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    report={'valid':False,'executable':False,'created_utc':datetime.now(timezone.utc).isoformat(),
      'status':'initializing','note':'Offline grasp candidate only. No robot commands. No full rigid-object 6D pose.'}
    try:
        image=a.image if a.image else a.frame/'color.png'
        bgr=cv2.imdecode(np.fromfile(image,np.uint8),cv2.IMREAD_COLOR)
        if bgr is None: raise ValueError('Cannot read RGB image')
        report['source_image']=str(image.resolve())
        mask,model_info=neural_segment(bgr,a.prompt,a.device,a.threshold)
        report['model']=model_info; report['status']='segmented'
        ok,buf=cv2.imencode('.png',mask.astype(np.uint8)*255)
        if not ok: raise RuntimeError('Mask PNG encoding failed')
        buf.tofile(out/'mask.png')
        overlay=bgr.copy(); overlay[mask]=(overlay[mask]*.6+np.array([0,180,0])*.4).astype(np.uint8)
        x1,y1,x2,y2=map(int,model_info['bbox_xyxy']); cv2.rectangle(overlay,(x1,y1),(x2,y2),(255,100,0),2)
        if a.frame and a.depth_scale_m is not None and a.confirm_depth_geometry:
            meta=json.loads((a.frame/'metadata.json').read_text(encoding='utf-8-sig'))
            if meta.get('alignment')!='depth-to-color': raise ValueError('Need depth-to-color aligned capture; equal image sizes alone are insufficient')
            d=np.load(a.frame/'depth_raw.npy',allow_pickle=False)
            cal=meta['color']['calibration']
            if (int(cal['width']),int(cal['height']))!=(bgr.shape[1],bgr.shape[0]): raise ValueError('Current color intrinsic resolution mismatch; no automatic rescaling')
            candidate=surface_candidate(mask,d,cal['K'],cal['dist'],a.depth_scale_m)
            report['candidate']=candidate; report['frame_metadata']=str((a.frame/'metadata.json').resolve())
            report['depth_scale_m']=a.depth_scale_m
            report['valid']=True; report['status']='camera_surface_candidate'
            width=candidate['interior_projected_width_estimate_m']
            report['opening_check']='not_checked' if a.max_opening_m is None else ('candidate_width_exceeds_opening' if width>a.max_opening_m else 'width_estimate_below_opening_no_collision_guarantee')
            if a.max_opening_m is not None and width>a.max_opening_m:
                report['valid']=False; report['status']='rejected_width'
            u,v=candidate['pixel_uv']; cv2.drawMarker(overlay,(u,v),(0,0,255),cv2.MARKER_CROSS,30,3)
        else:
            report['status']='segmentation_only'
            report['reason']='Metric XYZ requires aligned RGB-D, verified depth-scale-m and --confirm-depth-geometry'
        ok,buf=cv2.imencode('.png',overlay)
        if not ok: raise RuntimeError('Overlay PNG encoding failed')
        buf.tofile(out/'overlay.png')
        save_json(out/'team_candidate.json',team_candidate(report))
        report['team_candidate_file']=str((out/'team_candidate.json').resolve())
        save_json(out/'grasp.json',report)
        print('Saved:',out); print('Status:',report['status'],'valid:',report['valid'],'executable: false')
    except Exception as exc:
        report.update(valid=False,status='error',error=str(exc))
        save_json(out/'team_candidate.json',team_candidate(report))
        save_json(out/'grasp.json',report)
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('Failed:',exc,'Details:',out/'error.txt'); return 1
    return 0

if __name__=='__main__': raise SystemExit(main())
