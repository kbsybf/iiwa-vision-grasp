# Eye-to-Hand Calibration

独立手眼标定窗口。适用：相机固定在机械臂外部，普通棋盘格刚性固定在机器人末端。
不连接机械臂，不发运动指令，不自动改写原实验的 Config。
所有本工具产生的图片、位姿和结果均存于本文件夹的 Sessions 内。
运行时复用上级目录 .venv；复制本文件夹给组员时，组员仍需安装 Python、NumPy、OpenCV 和相机 SDK，不能直接假定其电脑有同一环境。

## 启动

1. 关闭 PercipioViewer、旧采集脚本和位姿窗口，避免争用相机。
2. 双击 START_HAND_EYE.cmd。可直接点击“连接相机”预览。
3. 填写横向、纵向“内角点”数与真实方格边长 mm。例如 12×9 个方格通常对应 11×8 内角点；必须核实实物，不要直接照商品阵列填写。
   本工具不支持之前照片中的圆形编码标定板。
4. 末端定义选 flange 或 TCP，必须和机器人读数实际对应。参考系名称填写实际读数使用的 World 或 base。
5. XYZ 单位选择 mm 或 m；ABC 选择 deg 或 rad。
   ABC 定义 Rz(A) @ Ry(B) @ Rx(C)，和小组 pose.py 一致。
   输入末端在 World 中的位姿，即 T_world_end；不是 World 在末端中的位姿。
   请让机械臂同学核对输出接口的参考系、工具定义和欧拉角约定。
6. 点击“新建会话”后即可使用已连接的相机采样。打开已有会话时，其相机 SN 需与当前连接一致。创建会话后参数锁定。
   如需更改参数，点击“新建会话”解除锁定，修改后再次点击创建。切换相机时先断开连接。

## 每组采集

1. 机械臂同学移动机器人，改变位置与倾斜方向，保持棋盘格完整可见，然后停稳。
2. 点击“冻结画面 / 检测棋盘”。软件检测角点、求板在相机中的位姿，并显示角点与原点坐标轴。
3. 检测成功后，从机器人读取并填写该静止状态的 XYZABC。字段每次冻结会清空，避免误用上组数据。
4. 核对坐标轴原点对应板上同一物理角，机器人仍静止，勾选确认。
5. 选择 train 或 validation，点击“保存图片 + XYZABC”。自动恢复实时预览。
6. 移动到下一个位姿重复。建议20–30组 train，另采至少3–5组 validation。

重要：普通对称棋盘格可能发生180度角点编号歧义。采集期间避免把板在画面中翻转180度、绕过检测排序临界方向，保证叠加的原点始终在同一个物理角。
如果原点跳到对角，不保存该帧，调整板朝向后重新采集。
相机不得移动，棋盘格相对末端不得滑动。必须有绕至少两个不同方向的明显旋转，不能只平移。
手动记录不是硬件同步。机器人必须从冻结到读取位姿期间保持静止；输入后若已经移动，不要保存旧冻结图。

## 计算与验证

点击“计算手眼标定”。至少10组 train 才求解，建议20–30组。
采用 OpenCV PARK。固定外部相机时，将 inverse(T_world_end) 作为 OpenCV 手眼接口的机器人输入。
方程：T_world_end[i] @ T_end_board = T_world_camera @ T_camera_board[i]。
结果 T_world_camera 将相机光学坐标转换到所选机器人 World，矩阵平移单位为 mm。
示例：[x_world,y_world,z_world,1] = T_world_camera @ [x_camera_mm,y_camera_mm,z_camera_mm,1]。
没有转换机器人 TCP，也没有生成抓取姿态或机器人运动计划。

同一次会话要求相机SN、内参、分辨率、末端与World定义一致。
内参直接采用当前 SDK 图像携带的出厂参数，不重新进行内参标定；与该帧的原始像素配套。
显示统一旋转180度以适应反装，保存和计算始终保留SDK原始方向，不需要手工调整内参。
本工具的Camera光学坐标系必须和后续抓取模块使用的相机坐标系一致；更换通道/对齐方式前需核对。

训练一致性：固定的 T_end_board 与每组观测的差异。
留出验证：validation 不参与矩阵求解，也不参与 T_end_board 的均值估计。
报告每组棋盘角点的空间RMSE与最大误差（mm），以及旋转误差（度）。
至少3组留出验证且最大角点一致性误差<20mm时标记 validation_consistent，否则 provisional_needs_validation。
20mm只是暂定筛选阈值，不是实际机器人点位精度的证明；仍要做独立真实点位验证。
若验证误差大，先查图片/位姿是否配对、单位、ABC定义、板尺寸、编号翻转、末端/World定义和安装是否移动。
不要仅为了降低误差而删除失败的验证样本。

## 文件

Sessions/<session_id>/session.json: 棋盘格、输入单位、参考系和相机SN。
Sessions/<session_id>/samples/<sample_id>/:
  color.png: SDK原始方向彩色图。
  corners.png: SDK原始方向角点及坐标轴叠加图。
  depth_raw.npy, metadata.json: 对应RGB-D深度及帧元数据（手眼PnP本身不使用深度）。
  sample.json: XYZABC原输入、T_world_end、T_camera_board、内参、误差和样本分组。
Sessions/<session_id>/Results/<run_id>/:
  handeye_result.json: 完整标定结果、单位、训练与验证残差。
  T_world_camera_mm.json: 简洁矩阵导出；结果不会自动覆盖项目Config。

要排除误采样本，可在软件关闭时将该样本子文件夹移动到本会话 samples 以外的 Archive 文件夹；不要混入其它会话。

## Offline checks

..\.venv\Scripts\python.exe test_calibration.py
..\.venv\Scripts\python.exe handeye_window.py --self-test

已验证：合成外部相机矩阵恢复、mm/m和deg/rad转换、错误留出配对检测、单纯平移退化拒绝、棋盘PnP与会话文件求解。
离线测试不能替代现场采集与实际精度验证。

参考：
https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
https://forum.opencv.org/t/eye-to-hand-calibration/5690
