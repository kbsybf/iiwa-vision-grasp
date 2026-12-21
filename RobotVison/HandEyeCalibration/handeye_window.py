"""Fixed external camera hand-eye calibration GUI. Never connects to a robot."""
import argparse,json,queue,threading,time
from datetime import datetime,timezone
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
import cv2
import numpy as np
from camera_feed import CameraFeed
from calibration_core import detect,robot_matrix,write_json,solve_session

ROOT=Path(__file__).resolve().parent

def stamp(): return datetime.now().strftime('%Y%m%d_%H%M%S_%f')

def photo(image):
    image=cv2.rotate(image,cv2.ROTATE_180)
    ratio=min(900/image.shape[1],500/image.shape[0])
    image=cv2.cvtColor(cv2.resize(image,None,fx=ratio,fy=ratio),cv2.COLOR_BGR2RGB)
    h,w=image.shape[:2]
    return tk.PhotoImage(data=f'P6\n{w} {h}\n255\n'.encode()+image.tobytes(),format='PPM')

class App:
    def __init__(self,root):
        self.root=root; root.title('Eye-to-Hand Calibration | 手眼标定'); root.geometry('1250x900')
        self.events=queue.Queue(); self.feed=None; self.session=None; self.settings=None; self.frozen=None; self.busy=False; self.closing=False
        self.sn=tk.StringVar(value='207000120550'); self.status=tk.StringVar(value='可先连接相机预览。填写棋盘格参数并创建会话后，即可采样。')
        self.fields={k:tk.StringVar() for k in ('cols','rows','square_mm','end_frame','world_reference','length_unit','angle_unit')}
        self.fields['world_reference'].set('World')
        bar=ttk.Frame(root,padding=8); bar.pack(fill='x')
        ttk.Label(bar,text='Camera SN').pack(side='left')
        self.sn_entry=ttk.Entry(bar,textvariable=self.sn,width=18)
        self.sn_entry.pack(side='left',padx=5)
        self.connect_button=ttk.Button(bar,text='连接相机',command=self.connect); self.connect_button.pack(side='left')
        ttk.Button(bar,text='新建会话',command=self.new_session).pack(side='left',padx=6)
        ttk.Button(bar,text='打开已有会话',command=self.open_session).pack(side='left')
        self.freeze_button=ttk.Button(bar,text='1. 冻结画面 / 检测棋盘',command=self.freeze); self.freeze_button.pack(side='left',padx=6)
        ttk.Button(bar,text='恢复实时预览',command=self.resume).pack(side='left')
        settings=ttk.LabelFrame(root,text='棋盘格与机器人输入约定（新建会话时保存，此后不可修改）',padding=8); settings.pack(fill='x',padx=8)
        labels=[('cols','横向内角点'),('rows','纵向内角点'),('square_mm','方格边长 mm'),('end_frame','末端定义'),('world_reference','参考系名称'),('length_unit','XYZ单位'),('angle_unit','ABC单位')]
        self.setting_widgets=[]
        for i,(key,label) in enumerate(labels):
            ttk.Label(settings,text=label).grid(row=0,column=i,padx=4,sticky='w')
            if key in ('end_frame','length_unit','angle_unit'):
                choices={'end_frame':['flange','TCP'],'length_unit':['mm','m'],'angle_unit':['deg','rad']}[key]
                w=ttk.Combobox(settings,textvariable=self.fields[key],values=choices,width=12,state='readonly')
            else: w=ttk.Entry(settings,textvariable=self.fields[key],width=15)
            w.grid(row=1,column=i,padx=4); self.setting_widgets.append(w)
        ttk.Label(settings,text='ABC = Rz(A) × Ry(B) × Rx(C)。输入“末端在 World 中的位姿”；整个会话使用同一末端和参考系。').grid(row=2,column=0,columnspan=7,sticky='w',pady=5)
        center=ttk.Frame(root,padding=8); center.pack(fill='both',expand=True)
        self.preview=tk.Label(center,text='等待相机图像（仅显示旋转180°，采集与计算保留SDK原始像素）',bg='#18202b',fg='white'); self.preview.pack(side='left',fill='both',expand=True)
        side=ttk.Frame(center); side.pack(side='left',fill='y',padx=8)
        ttk.Label(side,text='已保存样本').pack()
        self.samples=tk.Listbox(side,width=30,height=16); self.samples.pack(fill='both',expand=True)
        ttk.Label(side,text='建议20–30组 train\n另采至少3组 validation\n每组改变位置和倾斜方向').pack(pady=8)
        self.solve_button=ttk.Button(side,text='3. 计算手眼标定',command=self.solve); self.solve_button.pack(fill='x')
        pose=ttk.LabelFrame(root,text='2. 冻结后输入同一停稳状态的机器人 XYZABC，再保存',padding=8); pose.pack(fill='x',padx=8)
        self.xyz=[tk.StringVar() for _ in range(6)]
        for i,(name,v) in enumerate(zip('XYZABC',self.xyz)):
            ttk.Label(pose,text=name).grid(row=0,column=i*2); ttk.Entry(pose,textvariable=v,width=12).grid(row=0,column=i*2+1,padx=3)
        self.split=tk.StringVar(value='train'); ttk.Combobox(pose,textvariable=self.split,values=['train','validation'],state='readonly',width=12).grid(row=0,column=12,padx=8)
        self.still=tk.BooleanVar(value=False)
        ttk.Checkbutton(pose,text='已确认：机器人从冻结到记录位姿期间保持静止，标定板未松动',variable=self.still).grid(row=1,column=0,columnspan=12,sticky='w',pady=6)
        self.save_button=ttk.Button(pose,text='保存图片 + XYZABC',command=self.save); self.save_button.grid(row=1,column=12)
        ttk.Label(root,textvariable=self.status,padding=8,wraplength=1200).pack(fill='x')
        self.logbox=tk.Text(root,height=9,wrap='word'); self.logbox.pack(fill='x',padx=8,pady=(0,8))
        self.log('本工具仅支持普通棋盘格；圆形编码板不适用。棋盘格可能存在180°编号歧义：采集中避免大幅翻转，检查标记的原点始终对应板上同一个物理角。')
        root.protocol('WM_DELETE_WINDOW',self.close); root.after(100,self.tick)
    def log(self,text):
        self.logbox.insert('end',str(text)+'\n'); self.logbox.see('end')
    def show(self,image):
        self.preview.photo=photo(image); self.preview.configure(image=self.preview.photo,text='')
    def read_settings(self):
        s={k:v.get().strip() for k,v in self.fields.items()}
        s['cols']=int(s['cols']); s['rows']=int(s['rows']); s['square_mm']=float(s['square_mm'])
        from calibration_core import board_points
        board_points(s); robot_matrix([0]*6,s['length_unit'],s['angle_unit'])
        if not s['world_reference'] or s['end_frame'] not in ('flange','TCP'): raise ValueError('请填写参考系，并选择 flange 或 TCP')
        if not self.sn.get().strip():
            raise ValueError('请填写相机 SN')
        s.update({'schema_version':1,'camera_sn':self.sn.get().strip(),'setup':'eye-to-hand','euler_definition':'Rz(A) @ Ry(B) @ Rx(C)','stored_translation_unit':'mm','preview_rotation_deg':180,'saved_image_orientation':'original SDK','created_utc':datetime.now(timezone.utc).isoformat()})
        return s
    def activate(self,path,settings):
        if self.feed and self.feed.sn != settings['camera_sn']:
            raise ValueError('会话的相机 SN 与当前连接不同，请先断开相机。')
        self.session=path; self.settings=settings; self.frozen=None
        self.still.set(False)
        for k,v in self.fields.items(): v.set(str(settings[k]))
        self.sn.set(settings['camera_sn'])
        for w in self.setting_widgets: w.configure(state='disabled')
        self.refresh(); self.status.set('会话：'+str(path)); self.log('当前会话：'+str(path))
    def new_session(self):
        if self.busy:
            messagebox.showinfo('提示','请等待当前任务完成')
            return
        if self.session:
            self.session=None; self.settings=None; self.frozen=None
            self.still.set(False)
            self.samples.delete(0,'end')
            for i,w in enumerate(self.setting_widgets): w.configure(state='readonly' if i in (3,5,6) else 'normal')
            self.status.set('可修改参数，修改后再次点“新建会话”。'); return
        try:
            s=self.read_settings(); path=ROOT/'Sessions'/stamp(); (path/'samples').mkdir(parents=True)
            write_json(path/'session.json',s); self.activate(path,s)
        except Exception as e: messagebox.showerror('创建失败',str(e))
    def open_session(self):
        if self.busy:
            messagebox.showinfo('提示','请等待当前任务完成')
            return
        path=filedialog.askdirectory(initialdir=str(ROOT/'Sessions'),title='选择含session.json的会话文件夹')
        if not path: return
        try:
            p=Path(path); s=json.loads((p/'session.json').read_text(encoding='utf-8-sig'))
            if s['setup']!='eye-to-hand': raise ValueError('Not eye-to-hand session')
            self.activate(p,s)
        except Exception as e: messagebox.showerror('打开失败',str(e))
    def connect(self):
        if self.feed:
            self.feed.stop.set()
            self.connect_button.configure(state='disabled')
            self.status.set('正在断开相机…')
            return
        serial=self.sn.get().strip()
        if not serial:
            messagebox.showinfo('提示','请填写相机 SN')
            return
        if self.settings and serial != self.settings['camera_sn']:
            messagebox.showerror('SN不一致','请使用会话中的相机SN')
            return
        self.feed=CameraFeed(self.events,serial)
        self.sn_entry.configure(state='disabled')
        self.connect_button.configure(state='disabled')
        self.status.set('正在连接…')
        self.feed.start()
    def resume(self):
        if self.busy: return
        self.frozen=None; self.still.set(False); self.status.set('实时预览，停稳后冻结。')
    def freeze(self):
        if self.busy: return
        if not self.session:
            messagebox.showinfo('提示','请先填写上方参数并新建会话，或打开已有会话。')
            return
        if not self.feed:
            messagebox.showinfo('提示','请先连接相机。')
            return
        pair=self.feed.current()
        if pair is None or time.monotonic()-pair[3]>3: messagebox.showerror('等待相机','没有新鲜完整RGB-D帧'); return
        self.busy=True; self.frozen=None; self.still.set(False)
        for v in self.xyz: v.set('')
        self.show(pair[1]['array']); self.status.set('正在检测冻结画面的棋盘格…')
        settings=dict(self.settings)
        def job():
            try:
                result,overlay=detect(pair[1]['array'],pair[1]['calibration'],settings)
                self.events.put(('detected',(pair,result,overlay)))
            except Exception as e: self.events.put(('operation_error',str(e)))
            finally: self.events.put(('operation_done',None))
        threading.Thread(target=job,daemon=True).start()
    def save(self):
        if self.busy or not self.frozen: messagebox.showinfo('提示','请先冻结并成功检测棋盘格'); return
        if not self.still.get(): messagebox.showinfo('提示','请确认机器人在冻结和记录位姿期间保持静止'); return
        try:
            values=[float(v.get()) for v in self.xyz]
            T=robot_matrix(values,self.settings['length_unit'],self.settings['angle_unit'])
            pair,result,overlay=self.frozen
            previous=list((self.session/'samples').glob('*/sample.json'))
            if previous:
                for previous_file in previous:
                    previous_sample=json.loads(previous_file.read_text(encoding='utf-8'))
                    old_T=np.asarray(previous_sample['T_world_end'])
                    distance=np.linalg.norm(old_T[:3,3]-T[:3,3])
                    angle=np.linalg.norm(cv2.Rodrigues(old_T[:3,:3].T@T[:3,:3])[0])
                    if distance<1 and angle<np.deg2rad(.5):
                        raise ValueError('此位姿与已有样本几乎相同（<1mm、<0.5度），请改变机器人位姿后重新冻结。')
                first=json.loads(previous[0].read_text(encoding='utf-8'))['calibration']; cal=result['calibration']
                if (first['width'],first['height'])!=(cal['width'],cal['height']) or not np.allclose(first['K'],cal['K']) or not np.allclose(first['dist'],cal['dist']): raise ValueError('相机内参或分辨率已改变，请新建会话')
            ident=stamp(); folder=self.session/'samples'/ident
            folder.mkdir(exist_ok=False)
            # Sample JSON is written last: partially saved folders are ignored by solver.
            for name,image in [('color.png',pair[1]['array']),('corners.png',overlay)]:
                ok,data=cv2.imencode('.png',image)
                if not ok: raise ValueError('PNG encoding failed')
                data.tofile(folder/name)
            np.save(folder/'depth_raw.npy',pair[0]['array'],allow_pickle=False)
            meta={'alignment':'depth-to-color','host_received_unix_ns':pair[2],
                'depth':{k:v for k,v in pair[0].items() if k!='array'},'color':{k:v for k,v in pair[1].items() if k!='array'}}
            write_json(folder/'metadata.json',meta)
            record={**result,'sample_id':ident,'split':self.split.get(),'camera_sn':self.settings['camera_sn'],
                'input_xyzabc':values,'input_length_unit':self.settings['length_unit'],'input_angle_unit':self.settings['angle_unit'],
                'T_world_end':T.tolist(),'image_host_unix_ns':pair[2],'pose_recorded_utc':datetime.now(timezone.utc).isoformat(),
                'pairing':'manual stationary confirmation; not hardware-synchronized','robot_stationary_confirmed':True}
            write_json(folder/'sample.json',record); self.log('已保存 '+str(folder)); self.refresh(); self.resume()
        except Exception as e: messagebox.showerror('保存失败',str(e))
    def refresh(self):
        self.samples.delete(0,'end')
        for p in sorted((self.session/'samples').glob('*/sample.json')):
            s=json.loads(p.read_text(encoding='utf-8')); self.samples.insert('end',f"{s['split']} | {s['sample_id']} | {s['reprojection_rmse_px']:.2f}px")
    def solve(self):
        if self.busy or not self.session: return
        self.busy=True; session=self.session; self.status.set('正在计算手眼标定…')
        def job():
            try:
                result=solve_session(session); out=session/'Results'/stamp(); out.mkdir(parents=True)
                write_json(out/'handeye_result.json',result)
                write_json(out/'T_world_camera_mm.json',{'T_world_camera':result['T_world_camera'],'translation_unit':'mm','status':result['status'],'robot_executable':False})
                self.events.put(('solved',(out,result)))
            except Exception as e: self.events.put(('operation_error',str(e)))
            finally: self.events.put(('operation_done',None))
        threading.Thread(target=job,daemon=True).start()
    def tick(self):
        if self.closing: return
        while True:
            try: kind,data=self.events.get_nowait()
            except queue.Empty: break
            if kind=='connected':
                self.connect_button.configure(text='断开相机',state='normal')
                self.log(data)
                self.status.set('已连接：停稳后冻结画面。' if self.session else '已连接，可实时预览。新建或打开会话后可以采样。')
            elif kind=='disconnected':
                self.feed=None
                self.connect_button.configure(text='连接相机',state='normal')
                self.sn_entry.configure(state='normal')
                if self.status.get()=='正在断开相机…':
                    self.status.set('相机已断开。')
            elif kind=='camera_error': self.status.set('相机错误：'+data); self.log(data)
            elif kind=='log': self.log(data)
            elif kind=='detected':
                self.frozen=data; self.show(data[2]); self.status.set(f"冻结检测成功，重投影RMSE {data[1]['reprojection_rmse_px']:.3f}px。现在输入同一静止位姿。")
            elif kind=='operation_done': self.busy=False
            elif kind=='operation_error': self.status.set('操作失败：'+data); self.log(data); messagebox.showerror('操作失败',data)
            elif kind=='solved':
                out,r=data; self.status.set('计算完成：'+r['status'])
                self.log('结果路径：'+str(out)); self.log('相机 → World，平移单位mm：\n'+np.array2string(np.asarray(r['T_world_camera']),precision=6))
                self.log('训练一致性：'+str(r['train'])+'\n独立留出样本一致性：'+str(r['validation']))
                self.log('此结果未写入抓取配置。仍需真实点位验证，未向机器人发送命令。')
        if self.feed and not self.frozen and not self.busy:
            pair=self.feed.current()
            if pair and time.monotonic()-pair[3]<3: self.show(pair[1]['array'])
        self.root.after(150,self.tick)
    def close(self):
        self.closing=True
        if self.feed: self.feed.stop.set()
        self.finish_close()
    def finish_close(self):
        if self.feed and self.feed.worker and self.feed.worker.is_alive(): self.root.after(100,self.finish_close)
        else: self.root.destroy()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--self-test',action='store_true'); args=parser.parse_args()
    root=tk.Tk(); app=App(root)
    if args.self_test:
        app.show(np.zeros((480,640,3),np.uint8)); root.after(700,app.close)
    root.mainloop()

if __name__=='__main__': main()
