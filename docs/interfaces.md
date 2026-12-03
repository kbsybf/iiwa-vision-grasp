# 接口、坐标与记录格式

所有平移单位是毫米，除非写明 `_m`。坐标系统一用 KUKA `World`，列向量约定。

## 一、深度帧记录

空桌背景与当前帧存进同一个 NPZ 的两个数值数组 `background_mm`、`current_mm`，形状相同、对齐，0 或非有限值为无效。输入是去畸变的光轴深度 Z；SDK 若给的是沿射线距离需先换算。彩色图只用于人工复核，用彩色掩膜前要先注册到深度系。相机或工作台动过就必须重采空桌并复验外参。

配套 JSON（阈值仅作格式示例）：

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

`intrinsics` 顺序 fx、fy、cx、cy。图像应裁到只含工作台的区域；裁过图就要把主点减去裁剪偏移。判定阈值按空桌波动、玩偶最低躯干高度和工作距离三者定，不要照抄示例。

## 二、感知输出

`perception.plush.candidate()` 返回两类结果。

命中候选：

| 字段 | 含义 |
| --- | --- |
| `uv_px` | 抓取点像素 |
| `camera_mm` | 相机系表面点，局部中值深度反投影 |
| `clearance_px` | 该点到区域边界的距离变换值 |
| `depth_std_mm` | 5×5 邻域深度标准差 |
| `surface_height_mm` | 区域内高于拟合桌面的中值高度 |
| `mask_px` | 区域像素数 |
| `roi_invalid_depth_ratio` | ROI 矩形内无效深度占比 |

`roi_invalid_depth_ratio` 是 ROI 框内的上界估计，不是人工标注掩膜的结果。真实空洞率要用标注掩膜单独测，因为空洞本身不会进入由有效深度生成的掩膜。

拒抓返回 `{"status": "reject", "reason": ...}`，`reason` 取值：`table_fit`（空桌点不足以拟合平面）、`empty`、`multiple_targets`、`clipped_target`（区域触边）、`no_supported_patch`（无 5×5 有效且平稳的patch）。每个拒抓都对应一个可定位的约束，不允许静默丢弃。

判据顺序：RANSAC 在空桌点上拟合支撑平面（法向朝相机）→ 同时筛「比背景近」且「高于桌面」的像素 → 开运算 → 按面积筛连通域 → 只允许 1 个 → 距离变换与局部方差评分 → 取最高分点。

## 三、位姿链与单位

```
T_world_tcp = T_world_camera @ T_camera_object @ T_object_tcp
            = T_world_grasp  @ translate(0, 0, grasp_depth_mm) @ T_grasp_tcp
```

- `T_world_camera`（mm）：D3–D5 手眼标定结果，相机系 → World。
- `T_world_grasp`：原点放在视觉表面点，Z 轴沿接近方向（从上往下抓时 Z 指向 World 的 −Z），Y 轴是两指连线方向；`yaw_deg` 绕 World Z 旋转这个抓取系。
- `T_grasp_tcp`：抓取系 → 控制柜 TCP 的 4×4。**必须来自实测工具 TCP**。工具数据还停在法兰（`/Tcp1` 与 `Gripper (Root)` 重合）时，这一项等于 `translate(0,0,-L)`，L 是法兰到指尖的距离（约 50–100 mm），漏掉就是同量级的系统偏差。
- `grasp_depth_mm`：TCP 越过表面点的深度，正值表示继续往下压。

输出给 libiiwa 的两个字段：

```
xyz_m   = T_world_tcp[:3, 3] / 1000
abc_rad = euler_zyx(T_world_tcp[:3, :3])
```

`abc_rad` 是内禀 ZYX，等价于 `Rotation.from_euler("ZYX", abc)`，也是 KUKA 的 A/B/C（A 绕 Z、B 绕 Y、C 绕 X）。从上往下抓、`yaw_deg=0` 时解为 `A=0, B=0, C=π`。

`grasp.status` 只有两种：`ok` 或 `blocked`，`blocked.reason` 为 `no_extrinsics`（缺外参）或 `tcp_uncalibrated`（缺 `T_grasp_tcp`）。缺任一输入就不出机器人目标，避免用未标定的数字跑实机。

表面点不等于 TCP 目标。夹持深度、固定向下的工具轴、绕轴的夹爪角度、TCP 偏置缺一不可。夹爪开度回读也不能单独证明夹住了玩偶，要再看抬升后保持与最终放置。

## 四、动作序列

`grasp.sequence.plan()` 只产出数据，不连机器人。步骤字段：

| 字段 | 含义 |
| --- | --- |
| `name` | `pre_grasp` / `descend` / `close` / `lift` / `transfer` / `open` |
| `motion` | `lin`、`ptp` 或 `gripper` |
| `target_mm` | World 坐标目标（`gripper` 步骤没有此字段） |
| `abc_rad` | 该步姿态，保持抓取姿态 |
| `speed_mm_s` | 该步速度 |
| `gripper_percent` | 仅 `gripper` 步骤 |

参数默认值：预抓 100 mm（方案区间 80–150）、抬升 60 mm、下降 5 mm/s、转移 50 mm/s、合爪 0%、开爪 100%、转移用 LIN。预抓高度超出 80–150 mm 或选 PTP 时只在 `warnings` 里提示，不阻断。给 `place_mm` 才生成 `transfer` + `open`，否则序列止于 `lift`。

`estimated_s` 是该序列内各段的距离/速度加上夹爪稳定时间，**不含**从当前位姿到预抓点的空行程。用它对照 30 s 节拍目标：100 mm 预抓高度按 5 mm/s 下降单段就占 20 s，节拍必须先实测下降速度再定。

## 五、试次日志与验收

`app.attempts.append_attempt()` 追加一行，字段固定：

```
trial, time, group, pose, target_x_mm, target_y_mm, target_z_mm,
actual_x_mm, actual_y_mm, actual_z_mm, error_mm, opening_percent,
duration_s, result, failure, note
```

`group` 只能是 `固定` / `随机`，`result` 只能是 `成功` / `失败`，`failure` 只能取 `无`、`感知`、`标定定位`、`运动`、`夹持`、`掉落放置`、`通信`。失败必须带类别，成功必须是 `无`；矛盾行直接报错。

`app.attempts.summarize()` 按组分别统计，不合并：次数、成功数、成功率、误差均值与最大值、耗时均值、失败类别分布，并按方案口径给 `pass`：

| 组 | 要求 |
| --- | --- |
| 固定 | ≥10 次，成功率 100% |
| 随机 | ≥30 次，成功率 ≥90% |

样本数不足时 `pass` 为 `false`，`enough_trials` 单独给出。

标定误差用 `grasp.calibration.evaluate()`：独立物理点三维误差均值 <20 mm、最大值 <25 mm 才 `verdict.pass`。重投影残差作为 `reprojection_residual_px` 传入时一并报告，不作为验收依据。

## 六、控制底座

压缩包标识 `7b1efaf`，三个脚本在 `Code/robot/libiiwa/`，本次未改动：`read_iiwa.py`（状态读取）、`gripper.py`（以太网夹爪，14 字节协议，`192.168.1.29:8888`）、`move_z_close_libiiwa.py`（World Z ±50 mm、5 mm/s、到位后开合）。PC 监听 `192.168.1.182:12225`，smartPAD 侧 `LibIiwa` 应用回连。

现场已跑通：状态读取、单段 Z 直线、端点开合、RUN 二次确认、起点校验、45 s 到位等待、异常 `command_stop()`。脚本实现为 STANDARD 接口 + POSITION 模式 + LIN + 异步执行。

`grasp_run.py` 是本仓库新增的唯一执行入口，消费 `app.pipeline` 的 JSON，逐段复用上面同一套检查；夹爪中间开度用同一帧格式只改第 9 字节。`libiiwa.py` 与控制器 Java 工程不在包内，按上游 commit `a17a49114cbbbc1a794d66eaccd6e41586c75441` 取用；Java 6 构建需 4 处显式类型转换，`processDataContainer` 要合入 `RoboticsAPI.data.xml`，Java 侧 `controller_ip` 填上位机 IP。

未实测、需现场确认：SmartServo 授权与 `LibIiwa`（12225，不是 `PcControl` 的 30006）、当前工具 TCP、中间夹持开度、PTP 路径、多段节拍。
