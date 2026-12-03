# 玩偶回放与实机接口

## 记录格式

将对齐的空桌背景与当前深度保存为同一个 NPZ 的两个数值数组 `background_mm`、`current_mm`，二维形状相同，0 或非有限值为无效。使用同一固定相机，输入为去畸变的光轴深度 Z（毫米）。若 SDK 提供沿射线的距离，需先转换。彩色图可用于人工复核；用彩色掩膜前先注册到深度系。相机移动须重新采空桌并验证外参。

记录 JSON 示例（阈值仅作格式示例）：

```json
{
  "source": "recorded",
  "frame_id": "sitting-001",
  "frames_npz": "sitting-001.npz",
  "intrinsics": [600, 600, 320, 240],
  "thresholds": {
    "plane_tol_mm": 3, "min_height_mm": 12, "min_delta_mm": 10,
    "max_std_mm": 5, "min_clearance_px": 4, "min_area_px": 80
  }
}
```

内参顺序为 fx、fy、cx、cy。输入图像应裁定到仅含工作台的区域；若先裁图，主点要减去裁剪偏移。标定板数据另存原图、位姿各自时间、工具定义、单位与旋转约定。

## 感知决策

1. RANSAC 在空桌有效三维点上拟合支撑平面，以朝向相机为正法向，同时筛选高于桌面、相对背景变近的有效像素。重要假设是桌面占背景有效点多数。阈值应通过空桌波动、玩偶最低躯干高度和工作距离选择。
2. 用形态学开运算清理细碎区域。连通区域给出动态 ROI（图像包围框）。多个大区域或边缘截断时拒抓。严重深度空洞可以把同一个玩偶分裂成多个区域，需保存失败帧。
3. 距离变换量每个像素离边界多远，优先选宽实区域。要求 5×5 邻域有效，对深度标准差过大的点拒抓，其余按距边界距离与深度稳定度评分。中心深度取局部中位数，再用内参反投影。得分代表几何支撑，抓持力与玩偶躯干语义仍需现场验证。
4. 记录返回的像素、相机点、ROI 和局部深度标准差或拒抓原因。通过人工标注的玩偶掩膜测无效深度率（仅用有效深度生成的掩膜会低估空洞）。若坐、躺、侧翻任一组常漏检，再评估 RGB 掩膜补充；可靠 Z 缺失时拒绝该候选。

## 坐标与执行分界

使用列向量，T_world_camera 左乘相机点得到 KUKA World 坐标，平移单位 mm。可将实测 4×4 矩阵作为 JSON 的可选字段 `T_world_camera`。缺失时只输出相机点。旧误差脚本 `grasp.calibration` 接受 `T_base_camera_mm` 和 `reference_base_mm`；使用时将预测和参考统一到同一实测系，切勿默认 World 与 Base 重合。

表面点不同于 TCP 目标。规划层还要确定夹持深度、固定向下的工具轴与绕该轴的夹爪角度，结合实测 TCP 偏置构造 T_world_tcp。若使用局部抓取坐标架，可写为 T_world_camera × T_camera_grasp × T_grasp_tcp。进入 libiiwa 边界时把 XYZ 从 mm 转为 m，并按内禀 ZYX 提取 A/B/C 弧度。夹爪开度回读不能单独证明夹住了玩偶，需复核抬升后保持及最终放置。

## 已提供的控制底座

压缩包标识 7b1efaf。三个脚本位于 `Code/robot/libiiwa/`。PC 端监听，smartPAD 的 LibIiwa 应用回连；夹爪使用独立的 14 字节以太网协议。脚本现场配置见源码。附件配套环境为 iiwa 14 R820、Sunrise.OS 1.16.1.9、Windows Python 3.12。库文件 libiiwa.py 和控制器 Java 工程不在包内；附件指定上游 [固定提交](https://github.com/Toni-SM/libiiwa/tree/a17a49114cbbbc1a794d66eaccd6e41586c75441)。控制依赖见同目录 requirements.txt。Java 6 转型、ProcessData 和 tool 选择须与已有 Sunrise 工程一致。

状态读取、全局 Z ±50 mm（5 mm/s）、端点开合属于附件的现场记录。运动示例实际选择 STANDARD、POSITION、LIN、异步执行，带 RUN 确认、起点校验、45 s 到位等待及特定异常停止分支。即使预览，该脚本也连接控制器。SmartServo 许可、当前 TCP、中间夹持开度、PTP 路径与多段节拍均需现场核验。本仓库的离线入口没有向这些脚本传送候选，也不把示例速度或 TCP 偏置当作实测抓取参数。
