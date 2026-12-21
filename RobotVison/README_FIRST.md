# RobotVison 小组交接包

将整个 RobotVison 文件夹解压到本地磁盘，建议选全英文短路径。保留内部目录结构。

| 双击入口 | 用途 |
|---|---|
| OPEN_HAND_EYE.cmd | 实时相机、录入法兰 XYZABC、保存图像和计算手眼标定 |
| OPEN_POSE_WINDOW.cmd | 实时相机、目标分割、生成抓取候选 |
| SETUP_WINDOWS.cmd | 首次联网安装相机及分割依赖 |

预览和手眼标定使用 Windows x64 Python 3.13。检测与分割另需 Windows x64 Python 3.10，可再运行 SETUP_WINDOWS.cmd。启动器可从 py、常见安装位置、当前 Conda 环境或 PATH 查找对应版本。自定义安装位置可将 python.exe 绝对路径写入 Setup/python313.local.txt 或 Setup/python310.local.txt，每个文件一行。相机 SDK wheel 已随包提供。使用相机时关闭正在占用相机的 Viewer 或其他采集窗口。不同相机按现场填写 SN。原始数据与各人的新采样保存在解压项目里。

## 复现原电脑的 GraspNet (3D) 模式

位姿窗口保留原默认选项、界面和计算逻辑。包内附同一份 GraspNet 权重、两套源码快照和官方示例。首次运行从 Hugging Face 下载锁定版本的 Grounding DINO 和 SAM 2.1 权重，约 0.85 GB，此后复用缓存。

在有 NVIDIA GPU 的 WSL2 Ubuntu 内准备 Python 3.9 环境和 CUDA 11.8 工具链。激活该 Python 环境后执行
~~~bash
python -m pip install 'torch==1.12.1+cu116' --extra-index-url https://download.pytorch.org/whl/cu116
export CUDA_HOME=/usr/local/cuda-11.8
bash /mnt/d/RobotVison/Setup/SETUP_GRASPNET_WSL.sh
~~~
最后一行按解压路径修改。脚本会安装运行依赖、编译 PointNet2 和 KNN，并生成 Windows 窗口调用所需的配置。然后从 Windows 双击 Scripts/RUN_GRASPNET_DEMO.cmd，用官方示例验证，结果在 Results 目录。若 Windows 电脑暂时没有 WSL，可在前端选 Geometry (rule)，它输出表面候选点与平面方向。GraspNet 输出三维姿态。

手眼采集步骤见 HandEyeCalibration/README.md。按现场标定相机到基座矩阵及夹爪 TCP。可在 Scripts/readme 查看小组接口说明和原工作站的 GraspNet 验证记录，其中的旧路径仅用于追溯。不同显卡和相机环境可能影响速度、个别数值与实际抓取表现。
