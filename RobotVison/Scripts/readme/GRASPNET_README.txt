GraspNet 三维离线验证（2026-12-04）

范围
2026-12-09：已接入07_pose_window.py。窗口将当前RGB-D快照保存，再完成文字检测、SAM分割和WSL GraspNet推理。保留Geometry (rule)方法。
GraspNet子进程仅处理保存帧；窗口仍负责相机实时预览。不导入机器人控制包，不生成 plan.steps，不输出执行用 team_candidate.json。
所有报告 executable=false；valid=false 表示尚未满足实测夹爪、桌面顶抓、手眼和 TCP 等执行条件。

入口
双击 D:\RobotVison\Scripts\RUN_GRASPNET_DEMO.cmd 运行官方样例。
每次结果写入独立的 Results\graspnet_demo_* 目录。
graspnet_report.json 包含评分、相机毫米坐标、旋转、宽度、插入深度和拒绝原因。
raw_grasps.npy 和 filtered_grasps.npy 为米制 GraspNet 原生数组。
scene.ply 与 grippers.ply 可同时载入点云查看器，坐标单位为米。
candidates_3d.png 为离线三维预览；overlay.png 为二维候选中心叠加。

环境
WSL2 Ubuntu。
运行环境：/home/cheng/miniforge3/envs/robotvision-graspnet-runtime
该环境由既有 robodiff 完整复制（--copy），在副本中独立安装缺失依赖；源环境未修改。
Python 3.9、PyTorch 1.12.1/CUDA 11.6、NumPy 1.23.3、Open3D 0.18.0。
编译器环境：/home/cheng/miniforge3/envs/robotvision-graspnet，nvcc 11.8。
编译器与 PyTorch CUDA 小版本不同，编译时会警告；算子需以实际数值检查和完整前向结果为准。
构建命令：wsl -d Ubuntu -- bash /mnt/d/RobotVison/Software/GraspNet/build_operators.sh
运行必须提供 LD_LIBRARY_PATH=/usr/lib/wsl/lib:/home/cheng/miniforge3/envs/robotvision-graspnet-runtime/lib，CMD 已设置。
环境配置另存 Config\graspnet_runtime.json，不改变现有分割环境。

源码与权重
官方源码位于 Software\GraspNet\graspnet-baseline，提交 280c215129f759ed8649cb4e89fc5dfee55f4f80。
graspnetAPI 官方源码位于同级 graspnetAPI。离线入口仅加载抓取数据结构，不安装和加载完整数据集评估依赖。
PointNet2、KNN 在源码目录内构建；另安装 grasp-nms。
官方两个 Google Drive 权重链接均返回配额超限网页，已保留到 Results\graspnet_setup\official_*_quota.html。
替代权重来源：https://huggingface.co/dgrachev/a2_pretrained/resolve/main/checkpoint-rs.tar
这是第三方公开镜像，不宣称与官方文件完全相同。
原文件 SHA256：60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868。
该哈希与托管记录一致；用现有 PyTorch 2.6 weights_only=True、CPU 映射读取，然后转换成 safetensors。
运行环境仅加载转换后的纯张量文件，并严格匹配网络参数。
转换文件 SHA256：8bc8c09e8ebe127e7309e1f0863fb8cb2a33ff4d015d7174ddb54359a1e55ed6。
取得官方文件后应另行核对；镜像来源限制应保留在实验记录中。

真实 RGB-D 输入
需要 --frame、SAM 的 --mask、明确的 --confirm-depth-geometry，以及正确的 --depth-scale-m。
传入 WSL 路径，例如 D:\RobotVison 映射为 /mnt/d/RobotVison。
默认目标区域有效深度比例至少 0.35，深度范围 0.15 到 4 米。
无几何确认时直接拒绝；深度不足时拒绝，不补出猜测抓取点。
当前 20261202_190135_491806 样本掩膜内有效深度约 2.49%，拒绝符合预期。

筛选和局限
已支持 SAM 目标中心归属、可选最大开口、全可见场景的官方通用夹爪碰撞筛选、去重排序。
碰撞检查分批进行以限制内存；网络输入使用目标邻域，碰撞保留完整有效场景点云。
官方碰撞器固定手指模型，不等于真实夹爪尺寸或完整路径安全验证。
尚未实施实测夹爪几何、桌面平面与顶抓角筛选、机器人可达性和手眼/TCP 坐标链。
GraspNet 原点不直接等于规则方法的表面点；旋转定义也不直接等于小组 World yaw。
不会将本离线报告传给机器人执行端。
未接入现有窗口；须在真实数据链路验证成功后再集成。

窗口用法（2026-12-09）
1. 关闭旧窗口，运行 Scripts/START_POSE_WINDOW.cmd。
2. 连接相机或载入已保存帧，选择 GraspNet (3D)。
3. 确认目标文字、实际分割目标、深度尺度与配准，然后点击生成位姿。
4. 三个结果页：分割图、抓取点、点云与三维抓取。三维页为静态预览。
5. 每次输出 Results/ui_pose_*/graspnet/，包含 scene.ply、grippers.ply（有候选时）、candidates_3d.png、graspnet_report.json。
6. 报告camera_mm为相机毫米坐标；rotation_camera_grasp将网络抓取坐标旋转到相机坐标。它不是物体刚体位姿，也不是已标定TCP目标。
7. 未启用深度坐标时只分割；有效目标深度比例不足35%时拒绝网络推理。
8. 已测试：Windows/WSL命令、GUI启动、两阶段工作线程、候选与拒绝显示；官方样例实际CUDA运行产生147个筛选候选。未验证本次实际玩偶抓取。

V0.3 target preview (2026-12-09)
Open existing result: choose a Results/ui_pose_* folder. The preview reconstructs the target membership from the saved mask and camera calibration; no network rerun is needed.
The default view shows one highest-score generic gripper, dense target cloud, faint nearby context. Candidate selection covers the candidates exported in the report (currently top 20), not every filtered candidate. Yaw/elevation controls affect presentation only.
Save View exports graspnet/preview_selected_grasp.png, preview_target_3d.png and preview_selection.json. The original report, arrays and scene remain unchanged.
Validated on the saved fish RGB-D run: target rendering, candidate switching and matching coordinates, camera-view projection, view rotation, export and unchanged source report.
