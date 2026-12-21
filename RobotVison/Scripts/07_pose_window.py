"""Minimal local camera + Generate Pose UI. Never sends robot commands."""
import argparse,json,queue,threading,time,subprocess,sys,math
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import numpy as np
import cv2
from vision_common import ROOT,connect,check,calibration,device_info,new_run,write_json
from model_runtime import model_python
from grasp_preview import GraspPreview
from graspnet_runtime import command as graspnet_command, describe as describe_graspnet
from depth_scale import meters_per_unit,load_scale,save_scale

def get_snapshot(img):
    return {'array':img.to_numpy().copy(),'timestamp_sdk':int(img.time_stamp()),
      'frame_index':int(img.frame_index()),'pixel_format':str(img.pixel_format()),
      'width':int(img.width()),'height':int(img.height()),'scale_unit_sdk':float(img.scale_unit()),
      'calibration':calibration(img.calib_info())}

def save_pair(pair):
    depth,color,host,received=pair
    folder=new_run('ui_rgbd')/'000000'; folder.mkdir()
    np.save(folder/'depth_raw.npy',depth['array'],allow_pickle=False)
    np.save(folder/'color_bgr.npy',color['array'],allow_pickle=False)
    ok,buf=cv2.imencode('.png',color['array'])
    if not ok: raise RuntimeError('Cannot encode color frame')
    buf.tofile(folder/'color.png')
    write_json(folder/'metadata.json',{'host_received_unix_ns':host,'alignment':'depth-to-color',
      'depth':{k:v for k,v in depth.items() if k!='array'},
      'color':{k:v for k,v in color.items() if k!='array'},
      'timestamp_unit':'SDK unit unverified; host timestamp is Unix ns',
      'depth_scale_note':'SDK scale recorded verbatim; meters per unit require verification'})
    return folder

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

def tk_image(bgr,w,h,rotate=True):
    ratio=min(w/bgr.shape[1],h/bgr.shape[0]); size=(max(1,int(bgr.shape[1]*ratio)),max(1,int(bgr.shape[0]*ratio)))
    # Upside-down mounting: rotate presentation only; geometry stays in SDK pixels.
    if rotate: bgr=cv2.rotate(bgr,cv2.ROTATE_180)
    rgb=cv2.cvtColor(cv2.resize(bgr,size),cv2.COLOR_BGR2RGB)
    data=f'P6\n{size[0]} {size[1]}\n255\n'.encode()+rgb.tobytes()
    return tk.PhotoImage(data=data,format='PPM')

class PoseWindow:
    def __init__(self,root):
        self.root=root; root.title('Robot Vision | 生成位姿 V0.4 | GraspNet'); root.geometry('1260x850'); root.minsize(1000,720)
        self.events=queue.Queue(); self.feed=None; self.offline=None; self.busy=False; self.closing=False; self.proc=None; self.last_frame=None
        self.status=tk.StringVar(value='未连接相机'); self.sn=tk.StringVar(value='207000120550')
        self.preview=None; self.preview_job=None; self.preview_out=None
        self.selected_candidate=tk.StringVar(); self.view_yaw=tk.DoubleVar(value=0); self.view_elevation=tk.DoubleVar(value=15)
        self.backend=tk.StringVar(value='GraspNet (3D)')
        self.prompt=tk.StringVar(value='a stuffed unicorn toy. a plush toy.')
        initial_scale=load_scale(ROOT,self.sn.get())
        self.scale=tk.StringVar(value=format(initial_scale,'.12g') if initial_scale is not None else '')
        self.geometry_ok=tk.BooleanVar(value=initial_scale is not None); self.depth_signature=None
        style=ttk.Style(); style.theme_use('clam'); style.configure('Action.TButton',font=('Microsoft YaHei UI',13,'bold'),padding=10)
        top=ttk.Frame(root,padding=10); top.pack(fill='x')
        ttk.Label(top,text='相机 SN').pack(side='left')
        self.sn_entry=ttk.Entry(top,textvariable=self.sn,width=19); self.sn_entry.pack(side='left',padx=6)
        self.connect_btn=ttk.Button(top,text='连接相机',command=self.toggle_camera); self.connect_btn.pack(side='left',padx=5)
        self.load_btn=ttk.Button(top,text='载入已保存帧',command=self.load_frame); self.load_btn.pack(side='left',padx=5)
        ttk.Button(top,text='打开已有结果',command=self.load_result).pack(side='left',padx=5)
        ttk.Label(top,textvariable=self.status).pack(side='right')
        panels=ttk.Frame(root,padding=(10,0)); panels.pack(fill='both',expand=True)
        left=ttk.Frame(panels); left.pack(side='left',fill='both',expand=True)
        self.color_view=self.panel(left,'实时彩色图',540,300)
        self.depth_view=self.panel(left,'实时深度预览（伪彩色）',540,230)
        right=ttk.Frame(panels,width=520); right.pack(side='left',fill='both',expand=True,padx=(10,0))
        self.result_tabs=ttk.Notebook(right); self.result_tabs.pack(fill='both',expand=True)
        self.result_views={}
        for key,title in [('segmentation','分割图'),('grasp','抓取点'),('cloud','点云与三维抓取')]:
            page=ttk.Frame(self.result_tabs); self.result_tabs.add(page,text=title)
            self.result_views[key]=self.panel(page,title,500,300)
        self.result_view=self.result_views['segmentation']
        controls=ttk.Frame(right); controls.pack(fill='x',pady=3)
        ttk.Label(controls,text='候选').pack(side='left')
        self.candidate_box=ttk.Combobox(controls,textvariable=self.selected_candidate,state='disabled',width=18)
        self.candidate_box.pack(side='left',padx=4); self.candidate_box.bind('<<ComboboxSelected>>',self.schedule_preview)
        ttk.Label(controls,text='转向').pack(side='left')
        ttk.Scale(controls,from_=-180,to=180,variable=self.view_yaw,command=self.schedule_preview,length=85).pack(side='left')
        ttk.Label(controls,text='俯仰').pack(side='left')
        ttk.Scale(controls,from_=-80,to=80,variable=self.view_elevation,command=self.schedule_preview,length=85).pack(side='left')
        ttk.Button(controls,text='保存视图',command=self.save_preview).pack(side='left',padx=4)
        self.result= tk.Text(right,height=13,wrap='word',font=('Consolas',10)); self.result.pack(fill='both',expand=True,pady=5)
        self.set_result('尚未生成。\n选择GraspNet可输出网络抓取位置与旋转矩阵，规则方法输出表面点与平面方向。\n模型未安装时会报告缺少依赖。')
        options=ttk.Frame(root,padding=10); options.pack(fill='x')
        ttk.Label(options,text='检测文字').grid(row=0,column=0,sticky='w')
        ttk.Entry(options,textvariable=self.prompt,width=55).grid(row=0,column=1,sticky='ew',padx=5)
        ttk.Label(options,text='米/深度单位').grid(row=0,column=2)
        ttk.Entry(options,textvariable=self.scale,width=12).grid(row=0,column=3,padx=5)
        ttk.Checkbutton(options,text='启用深度坐标计算',variable=self.geometry_ok).grid(row=1,column=0,columnspan=4,sticky='w',pady=5)
        self.generate_btn=ttk.Button(options,text='生成位姿',style='Action.TButton',command=self.generate); self.generate_btn.grid(row=0,column=4,rowspan=2,padx=12)
        ttk.Label(options,text='估计方法').grid(row=2,column=0,sticky='w')
        self.backend_box=ttk.Combobox(options,textvariable=self.backend,values=['GraspNet (3D)','Geometry (rule)'],state='readonly',width=22)
        self.backend_box.grid(row=2,column=1,sticky='w',padx=5)
        options.columnconfigure(1,weight=1)
        ttk.Label(root,text='仅生成视觉候选，不连接机械臂。未确认深度尺度时只进行分割，不输出猜测XYZ。',padding=(10,0)).pack(anchor='w')
        self.logs=tk.Text(root,height=5,wrap='word',font=('Consolas',9),state='disabled'); self.logs.pack(fill='x',padx=10,pady=8)
        if initial_scale is not None: self.log('已从本相机SDK记录填写深度比例：'+self.scale.get()+' 米/单位，并默认启用候选坐标计算。')
        self.sn.trace_add('write',self.serial_changed)
        root.protocol('WM_DELETE_WINDOW',self.close); root.after(100,self.tick)
    def load_result(self):
        if self.busy: return
        selected=filedialog.askdirectory(title='选择含grasp.json和graspnet子目录的结果文件夹',initialdir=str(ROOT/'Results'))
        if not selected: return
        try:
            out=Path(selected)
            report=json.loads((out/'graspnet/graspnet_report.json').read_text(encoding='utf-8-sig'))
            self.events.put(('graspnet_result',(out,report)))
        except Exception as exc: messagebox.showerror('载入结果失败',str(exc))
    def prepare_preview(self,out,report):
        self.preview=None; self.preview_out=out; self.candidate_box.configure(state='disabled',values=[])
        if not report.get('candidates'): return
        try:
            self.preview=GraspPreview(out)
            self.candidate_box.configure(state='readonly',values=['#%d  score %.3f'%(i+1,c['score']) for i,c in enumerate(report['candidates'])])
            self.candidate_box.current(0); self.view_yaw.set(0); self.view_elevation.set(15)
            self.render_preview(); self.save_preview()
        except Exception as exc: self.log('目标预览不可用，保留原始结果：'+str(exc)); self.preview=None
    def schedule_preview(self,*args):
        if self.preview_job is not None: self.root.after_cancel(self.preview_job)
        self.preview_job=self.root.after(120,self.render_preview)
    def render_preview(self):
        self.preview_job=None
        if self.preview is None: return
        try:
            index=max(0,self.candidate_box.current())
            self.preview_images=self.preview.render(index,self.view_yaw.get(),self.view_elevation.get())
            self.show_image(self.result_views['grasp'],self.preview_images[0],rotate=False)
            self.show_image(self.result_views['cloud'],self.preview_images[1],rotate=False)
            self.set_result(describe_graspnet(self.preview.report,self.preview_out/'graspnet',index))
        except Exception as exc: self.log('预览失败：'+str(exc))
    def save_preview(self):
        if self.preview is None: return
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job); self.render_preview()
        for name,image in zip(['preview_selected_grasp.png','preview_target_3d.png'],self.preview_images):
            ok,buf=cv2.imencode('.png',image)
            if ok: buf.tofile(self.preview_out/'graspnet'/name)
        write_json(self.preview_out/'graspnet/preview_selection.json',{'candidate_index_zero_based':max(0,self.candidate_box.current()),'yaw_deg':self.view_yaw.get(),'elevation_deg':self.view_elevation.get(),'display_only':True,'executable':False})
        self.log('视图已保存：'+str(self.preview_out/'graspnet'))
    def serial_changed(self,*args):
        value=load_scale(ROOT,self.sn.get().strip())
        self.scale.set(format(value,'.12g') if value is not None else '')
        self.geometry_ok.set(value is not None); self.depth_signature=None
    def apply_depth_scale(self,depth,persist=False):
        value=meters_per_unit(depth)
        signature=(self.sn.get().strip(),depth.get('pixel_format'),depth.get('scale_unit_sdk'))
        if signature==self.depth_signature: return
        self.depth_signature=signature
        previous_scale=self.scale.get()
        try: same_scale=value is not None and math.isclose(float(previous_scale),value,rel_tol=1e-9)
        except ValueError: same_scale=False
        if not same_scale: self.geometry_ok.set(False)
        self.scale.set(format(value,'.12g') if value is not None else '')
        if value is None:
            self.log('当前深度格式或比例无法自动换算，已清空比例，等待核对。')
        else:
            self.log('从深度帧读取比例：'+self.scale.get()+' 米/单位')
            if persist:
                try: save_scale(ROOT,self.sn.get().strip(),depth,'live SDK image.scale_unit()')
                except OSError as exc: self.log('比例已填写，但无法保存配置：'+str(exc))
    def panel(self,parent,title,w,h):
        box=ttk.LabelFrame(parent,text=title,padding=3); box.pack(fill='both',expand=True,pady=3)
        label=tk.Label(box,text='等待图像',bg='#171d26',fg='#b8c6d6'); label.pack(fill='both',expand=True)
        label.preview_size=(w,h); return label
    def show_image(self,label,bgr,rotate=None):
        w,h=label.preview_size; label.photo=tk_image(bgr,w,h,rotate=(label is not self.result_views.get('cloud')) if rotate is None else rotate); label.configure(image=label.photo,text='')
    def log(self,text):
        self.logs.configure(state='normal'); self.logs.insert('end',text+'\n'); self.logs.see('end'); self.logs.configure(state='disabled')
    def set_result(self,text):
        self.result.delete('1.0','end'); self.result.insert('1.0',text)
    def toggle_camera(self):
        if self.feed:
            self.feed.stop.set(); self.connect_btn.configure(state='disabled'); self.status.set('正在断开…'); return
        self.offline=None; self.feed=CameraFeed(self.events,self.sn.get().strip()); self.feed.start()
        self.sn_entry.configure(state='disabled')
        self.status.set('正在连接…'); self.connect_btn.configure(state='disabled')
    def load_frame(self):
        if self.feed or self.busy: messagebox.showinfo('提示','请先断开相机，并等待当前任务完成'); return
        selected=filedialog.askdirectory(title='选择含color.png、depth_raw.npy和metadata.json的帧文件夹',initialdir=str(ROOT/'Data'))
        if not selected: return
        try:
            folder=Path(selected); d=np.load(folder/'depth_raw.npy',allow_pickle=False); meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8-sig'))
            c=cv2.imdecode(np.fromfile(folder/'color.png',np.uint8),cv2.IMREAD_COLOR)
            if c is None: raise ValueError('无法读取彩色图')
            if d.ndim!=2: raise ValueError('深度不是二维数组')
            self.offline=folder; self.depth_signature=None; self.apply_depth_scale(meta['depth'])
            self.display_pair(d,c); self.status.set('离线帧：'+folder.name); self.log('已载入 '+str(folder))
        except Exception as exc: messagebox.showerror('载入失败',str(exc))
    def display_pair(self,d,c):
        self.show_image(self.color_view,c)
        valid=np.isfinite(d)&(d>0); vis=np.zeros(d.shape,np.uint8)
        if valid.any():
            lo,hi=np.percentile(d[valid],[2,98]); vis[valid]=np.clip((d[valid].astype(float)-lo)/max(float(hi-lo),1)*255,0,255).astype(np.uint8)
        vis=cv2.applyColorMap(vis,cv2.COLORMAP_TURBO); vis[~valid]=0; self.show_image(self.depth_view,vis)
    def generate(self):
        if self.busy: return
        pair=None
        if self.feed:
            pair=self.feed.current()
            if pair is None or time.monotonic()-pair[3]>3: messagebox.showinfo('等待图像','尚无新鲜完整RGB-D帧'); return
        elif self.offline is None: messagebox.showinfo('提示','请先连接相机，或载入已保存帧'); return
        scale=None
        if self.geometry_ok.get():
            try:
                scale=float(self.scale.get())
                if not math.isfinite(scale) or scale<=0: raise ValueError()
            except ValueError: messagebox.showerror('深度尺度','请输入已核实的正数：米/原始深度单位'); return
        prompt=self.prompt.get().strip()
        if not prompt: messagebox.showerror('提示','请填写检测目标文字'); return
        self.busy=True; self.generate_btn.configure(state='disabled'); self.load_btn.configure(state='disabled')
        self.status.set('正在生成，实时预览继续…'); self.set_result('正在处理本次快照…\n首次运行可能需要下载神经网络权重。')
        self.preview=None; self.candidate_box.configure(state='disabled')
        for view in self.result_views.values(): view.configure(image='',text='本次正在处理，尚无结果')
        self.backend_box.configure(state='disabled')
        offline=self.offline
        threading.Thread(target=self.infer,args=(pair,offline,scale,prompt,self.backend.get()),daemon=True).start()
    def infer(self,pair,offline,scale,prompt,backend):
        try:
            python=model_python()
            if not python.exists(): raise RuntimeError('模型环境不存在，请先运行 Scripts/INSTALL_MODEL.cmd')
            preflight=subprocess.run([str(python),'-c','import torch,cv2; from transformers import Sam2Model, Sam2Processor, AutoModelForZeroShotObjectDetection'],capture_output=True,text=True,encoding='utf-8',errors='replace',creationflags=subprocess.CREATE_NO_WINDOW)
            if preflight.returncode: raise RuntimeError('模型依赖未就绪，请运行 Scripts/INSTALL_MODEL.cmd\n'+preflight.stderr[-1200:])
            if self.closing: return
            folder=save_pair(pair) if pair is not None else offline
            from datetime import datetime
            out=ROOT/'Results'/('ui_pose_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            cmd=[str(python),str(ROOT/'Scripts/06_plush_grasp.py'),'--frame',str(folder),'--output',str(out),'--prompt',prompt]
            if scale is not None and backend != 'GraspNet (3D)': cmd+=['--depth-scale-m',str(scale),'--confirm-depth-geometry']
            self.events.put(('log','本次输入：'+str(folder)))
            if self.closing: return
            self.proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=subprocess.CREATE_NO_WINDOW,env={**__import__('os').environ,'PYTHONIOENCODING':'utf-8','PYTHONUNBUFFERED':'1'})
            for line in self.proc.stdout:
                self.events.put(('log',line.strip()))
            code=self.proc.wait(); self.proc=None
            result_file=out/'grasp.json'
            if not result_file.exists(): raise RuntimeError('模型进程未生成结果，退出码 '+str(code)+'；见窗口日志')
            report=json.loads(result_file.read_text(encoding='utf-8'))
            if code or report.get('status')=='error':
                raise RuntimeError(report.get('error','分割失败；见窗口日志'))
            if backend == 'GraspNet (3D)' and scale is not None:
                net_out=out/'graspnet'
                self.events.put(('log','目标分割完成，正在用GraspNet生成点云和抓取候选…'))
                if self.closing: return
                cmd=graspnet_command(net_out,folder,out/'mask.png',scale)
                self.proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=subprocess.CREATE_NO_WINDOW)
                for line in self.proc.stdout: self.events.put(('log',line.strip()))
                code=self.proc.wait(); self.proc=None
                path=net_out/'graspnet_report.json'
                if not path.exists(): raise RuntimeError('GraspNet未生成报告，退出码 '+str(code)+'；见窗口日志')
                network=json.loads(path.read_text(encoding='utf-8'))
                if code and network.get('status')=='offline_network_candidates':
                    raise RuntimeError('GraspNet退出异常；本次结果不采用')
                self.events.put(('graspnet_result',(out,network)))
            else:
                self.events.put(('result',(out,report)))
        except Exception as exc: self.events.put(('inference_error',str(exc)))
        finally: self.events.put(('inference_done',None))
    def tick(self):
        if self.closing: return
        while True:
            try: kind,data=self.events.get_nowait()
            except queue.Empty: break
            if kind=='connected': self.connect_btn.configure(text='断开相机',state='normal'); self.status.set('已连接 '+data['model']); self.log(str(data))
            elif kind=='disconnected':
                self.feed=None; self.connect_btn.configure(text='连接相机',state='normal'); self.status.set('相机未连接')
                self.sn_entry.configure(state='normal')
            elif kind=='camera_error': self.log('相机错误：'+data); self.status.set('相机错误')
            elif kind=='log': self.log(data)
            elif kind=='inference_error':
                self.set_result('生成失败：\n'+data); self.log(data); self.status.set('生成失败')
                self.result_view.configure(image='',text='本次生成失败，详情见下方')
            elif kind=='inference_done':
                self.busy=False; self.generate_btn.configure(state='normal'); self.load_btn.configure(state='normal'); self.backend_box.configure(state='readonly')
            elif kind=='graspnet_result':
                out,report=data
                self.set_result(describe_graspnet(report,out/'graspnet'))
                self.status.set('GraspNet：'+report.get('status','unknown'))
                for key,path in [('segmentation',out/'overlay.png'),('grasp',out/'graspnet/overlay.png'),('cloud',out/'graspnet/candidates_3d.png')]:
                    if path.exists():
                        image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
                        if image is not None: self.show_image(self.result_views[key],image)
                    else: self.result_views[key].configure(image='',text='本次无此预览：'+report.get('reason','无有效抓取候选'))
                self.result_tabs.select(2 if (out/'graspnet/candidates_3d.png').exists() else 0)
                self.prepare_preview(out,report)
            elif kind=='result':
                self.result_tabs.select(0)
                out,report=data; text='状态：'+report['status']+'\n坐标系：相机光学坐标系\n'
                if report.get('candidate'):
                    c=report['candidate']; xyz=c['position_m']; text+='XYZ（米）：'+str(xyz)+'\n闭合方向角（弧度）：'+str(c['closing_axis_yaw_camera_xy_rad'])+'\n方向可靠：'+str(c['orientation_reliable'])+'\n'
                    text+='相机XYZ（毫米）：'+str([round(float(xyz[k])*1000,2) for k in ['x','y','z']])+'\n'
                if report.get('team_candidate_file'):
                    text+='小组候选接口：'+report['team_candidate_file']+'\n手眼/TCP尚未接入，未生成机器人目标\n'
                text+='视觉候选有效：'+str(report['valid'])+'\n'+report.get('reason',report.get('error',''))+'\n完整6D姿态：未提供\n未发送机械臂\n结果：'+str(out/'grasp.json')
                self.set_result(text); self.status.set('完成：'+report['status'])
                if (out/'overlay.png').exists():
                    image=cv2.imdecode(np.fromfile(out/'overlay.png',np.uint8),cv2.IMREAD_COLOR)
                    if image is not None: self.show_image(self.result_view,image)
        if self.feed:
            pair=self.feed.current()
            if pair is not None and pair[3]!=self.last_frame:
                self.last_frame=pair[3]; self.apply_depth_scale(pair[0],persist=True)
                self.display_pair(pair[0]['array'],pair[1]['array'])
            elif pair is not None and time.monotonic()-pair[3]>3: self.status.set('图像已过期，等待新帧…')
        self.root.after(100,self.tick)
    def close(self):
        if self.closing: return
        self.closing=True
        if self.feed: self.feed.stop.set()
        if self.proc and self.proc.poll() is None: self.proc.terminate()
        self.status.set('正在停止采集并关闭…')
        self.generate_btn.configure(state='disabled'); self.connect_btn.configure(state='disabled')
        self.root.after(100,self.finish_close)
    def finish_close(self):
        if self.feed and self.feed.worker and self.feed.worker.is_alive():
            self.root.after(100,self.finish_close); return
        self.root.destroy()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    root=tk.Tk(); app=PoseWindow(root)
    if a.self_test:
        d=np.full((240,320),1000,np.uint16); c=np.zeros((240,320,3),np.uint8); c[:,:,1]=100
        app.display_pair(d,c); root.after(700,app.close)
    root.mainloop()

if __name__=='__main__': main()
