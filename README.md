# KUKA iiwa 单玩偶视觉抓取

固定在图漾 FM811-E2 手外相机下，让 LBR iiwa 14 R820 自主抓起桌面上单个随机姿态的毛绒玩偶，放到指定位置，全程无人干预，失败可诊断。

**当前定位**：执行层已在实机跑通，视觉与位姿层离线可跑且接口已接上，两者之间只差两个实测值——手眼外参与工具 TCP。这两个值补上之前，流水线不会输出机器人目标。

- 机器人：KUKA LBR iiwa 14 R820，Sunrise.OS 1.16.1.9
- 上位机：Windows + Python 3.12，libiiwa + SmartServo（PC 监听 `192.168.1.182:12225`）
- 相机：图漾 FM811-E2，手外固定，彩色 + 深度
- 夹爪：以太网夹爪，14 字节协议，`192.168.1.29:8888`

---

## 一、项目目标与边界

**做**：单目标、桌面平面内任意位置、姿态随机（坐/躺/侧翻）、从上往下抓、固定放置位。

**不做**：多目标分拣、堆叠遮挡、移动目标跟踪、多相机融合。

**视觉任务的定位**：输出一个可抓的 3D 点加固定接近方向（5DoF），不求完整 6D 位姿。毛绒玩偶柔软易变形，没有稳定的 6D 真值可用来验证，硬做 6D 只是自欺。

---

## 二、当前进度

### 已实机跑通

| 项 | 现状 |
| --- | --- |
| 机器人通信 | libiiwa + SmartServo，smartPAD 侧 `LibIiwa` 应用主动回连；已读到七轴角与法兰位姿 |
| 状态读取 | `get_state(refresh=True)` 可读关节角、笛卡尔位姿、外部力矩、错误码、运动状态、就绪状态 |
| 夹爪控制 | 开度 0–100% 可回读，动作后校验到位 |
| 直线运动 | World Z ±50 mm，保持姿态，5 mm/s，异步下发 + 轮询到位 |
| 安全机制 | RUN 二次确认、起点校验、错误码检查、45 s 超时、异常 `command_stop()` |
| 运行模式 | T1 与 AUT 均已在现场启动验证 |

### 离线已完成

感知（平面拟合 + 背景差分 + 候选评分）、位姿链合成、六步动作序列、六分类试次日志与统计、独立点误差评估。33 个测试全部离线，不连机器人。

### 待建设

相机内参与手眼外参标定、工具 TCP 标定、真实深度帧上的参数整定、上机联调、连续 30 次统计、交付材料。

---

## 三、系统架构

```
图漾 FM811-E2（手外固定）
    │  彩色图 + 深度图
    ▼
感知层  perception/plush.py
    RANSAC 去桌面 + 空桌背景差分 → 抓取点 2D 位置
    Z 取局部中值 → 内参反投影 → 相机系 3D 点
    ▼
位姿层  grasp/pose.py
    T_world_tcp = T_world_camera @ T_camera_object @ T_object_tcp
    ▼
序列层  grasp/sequence.py
    pre_grasp → descend → close → lift → transfer → open
    ▼
执行层  Code/robot/libiiwa/grasp_run.py
    libiiwa → command_cartesian_pose / 夹爪 14 字节协议
    ▼
Sunrise LibIiwa 应用 → iiwa 14 R820 + 以太网夹爪
```

**关键约定**：坐标系统一用 KUKA `World`；平移内部统一 mm，下发 libiiwa 时换算成 m；姿态 A/B/C 按内禀 ZYX、单位弧度；`T_world_camera` 是相机系 → 基座系。

---

## 四、代码目录

```
kuka-iiwa-grasp/
├── app/                     离线入口
│   ├── pipeline.py          总入口：一帧深度 → 候选点 → 位姿 → 序列，输出 JSON
│   ├── attempts.py          试次日志 CSV 与成功率统计
│   └── __init__.py
├── perception/
│   └── plush.py             单目标深度感知，全部候选逻辑都在这里
├── grasp/
│   ├── pose.py              位姿合成、欧拉角、矩阵校验
│   ├── sequence.py          六步抓取序列与节拍估算
│   ├── calibration.py       独立点毫米误差与验收判定
│   └── __init__.py
├── Code/robot/libiiwa/      联调包（三个原脚本 + 一个新执行入口）
│   ├── read_iiwa.py         读关节角与法兰位姿
│   ├── gripper.py           以太网夹爪协议
│   ├── move_z_close_libiiwa.py   World Z ±50 mm 自检脚本
│   ├── grasp_run.py         按流水线 JSON 执行完整抓取
│   └── requirements.txt     numpy 1.26.4 + scipy 1.13.1
├── tests/                   5 个文件 33 个用例，全部离线
├── examples/
│   └── demo_config.json     配置骨架，三处 null 必须换实测值
├── requirements-offline.txt numpy + opencv（离线部分只依赖这两个）
└── README.md
```

### app/pipeline.py — 离线总入口

把一帧深度图跑完整条链，把结果打成 JSON。这是唯一需要手动跑的模块，其他文件都是被它调用。

| 函数 | 作用 |
| --- | --- |
| `replay(bg, current, config)` | 主函数。`config` 里带内参、阈值、外参、TCP、放置位 |
| `_grasp(result, config)` | 加 World 表面点与 `T_world_tcp`；缺外参标 `no_extrinsics`，缺 TCP 标 `tcp_uncalibrated`，都不出目标 |
| `demo()` | 合成 65×81 深度帧：桌面 700 mm + 椭圆玩偶 650 mm + 4 mm 起伏小面 |

能不能出目标由 `grasp.status` 明确表达，只有 `ok` 才带 `plan`。不要在这里加「用默认值兜底」的分支，那会把未标定的数字送进实机。

### app/attempts.py — 试次记录与统计

一次抓取写一行 CSV。行必须自洽：成功则失败类别必须是 `无`，失败则必须填类别，矛盾行直接抛错。

| 函数 | 作用 |
| --- | --- |
| `append_attempt(path, row)` | 校验并追加一行 |
| `read_attempts(path)` | 读回全部行 |
| `summarize(rows)` | 按固定/随机分组统计成功率、误差均值与最大值、耗时、失败类别分布 |

分组口径写死在 `TARGETS`：固定组要 10 次全成，随机组要 ≥30 次且 ≥90%。样本不够时 `pass=false`，`enough_trials` 单独给出。

CSV 列固定为 `trial, time, group, pose, target_x_mm, target_y_mm, target_z_mm, actual_x_mm, actual_y_mm, actual_z_mm, error_mm, opening_percent, duration_s, result, failure, note`。`failure` 只能取 `无`、感知、标定定位、运动、夹持、掉落放置、通信。

### perception/plush.py — 单目标感知

只用深度，不碰 RGB。所有阈值来自配置，不硬编码。

| 函数 | 作用 |
| --- | --- |
| `rays(shape, intrinsics)` | 逐像素视线向量 `(u-cx)/fx, (v-cy)/fy, 1` |
| `table_plane(points, tol)` | RANSAC 抽平面（100 次迭代）+ SVD 精化，法向朝相机 |
| `candidate(bg, current, intrinsics, policy)` | 主流程，见下 |

`candidate` 的顺序：拟合桌面 → 同时筛「比背景近」且「高于桌面」的像素 → 开运算去碎点 → 连通域按面积筛 → 只允许 1 个区域（0 个 = 空桌，多个 = 多目标）→ 触边拒抓 → 距离变换量离边界多远 → 5×5 邻域深度方差过滤 → 按「距边界 / 深度稳定度」评分取最高 → 局部中值深度反投影。

返回值分两类。命中给 `uv_px`、`camera_mm`、`clearance_px`、`depth_std_mm`、`surface_height_mm`、`mask_px`、`roi_invalid_depth_ratio`；拒抓给 `reason`，取值 `table_fit`、`empty`、`multiple_targets`、`clipped_target`、`no_supported_patch`。每个拒抓原因都对应一个能定位的约束，不许静默吞掉。

`roi_invalid_depth_ratio` 是 ROI 框内的空洞率上界。真实数字要用人工标注掩膜测——空洞本身不会进入由有效深度生成的掩膜，直接统计会低估。

### grasp/pose.py — 位姿合成

纯矩阵运算，不连机器人。整条链最容易出错的地方在这里。

| 函数 | 作用 |
| --- | --- |
| `validate_rigid(matrix, name)` | 4×4 合法性：有限、底行 `0 0 0 1`、旋转正交、右手 |
| `tool_rotation(yaw_deg)` | 顶抓姿态：工具 Z 轴朝 World −Z，绕 World Z 转 `yaw_deg` |
| `euler_zyx(rotation)` | 转 KUKA A/B/C。内禀 ZYX，等价 `Rotation.from_euler("ZYX")`；含万向锁分支与重建校验 |
| `tcp_target(surface, yaw, t_grasp_tcp, depth)` | 主函数 |

```
T_world_tcp = T_world_grasp @ translate(0, 0, grasp_depth_mm) @ T_grasp_tcp
xyz_m   = T_world_tcp[:3, 3] / 1000
abc_rad = euler_zyx(T_world_tcp[:3, :3])
```

- `T_grasp_tcp`：抓取系 → 控制柜 TCP。**必须实测**。工具数据还停在法兰（`/Tcp1` 与 `Gripper (Root)` 重合）时它等于 `translate(0,0,-L)`，L 是法兰到指尖距离（约 50–100 mm），漏掉就是同量级系统偏差，直接击穿 20 mm 指标。
- `grasp_depth_mm`：TCP 越过表面点的深度，正值表示继续下压。
- 顶抓且 `yaw_deg=0` 时解为 `A=0, B=0, C=π`；`yaw_deg` 直接进 A。

`T_grasp_tcp` 传 `None` 抛异常；平移接近 0 时在结果里挂 `warning`——那基本意味着没标定，仍是法兰中心。

### grasp/sequence.py — 动作序列

只产出数据，不下发。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `pre_grasp_mm` | 100 | 预抓点高度，方案区间 80–150；越界只 warning 不阻断 |
| `lift_mm` | 60 | 抓后抬升 |
| `descend_mm_s` | 5 | 下降与抬升速度，慢速段 |
| `transfer_mm_s` | 50 | 空行程速度，待实测可提高 |
| `close_percent` / `open_percent` | 0 / 100 | 夹爪开度；玩偶可能要试中间值 |
| `transfer_motion` | `lin` | 改 `ptp` 会挂「PTP 未实机验证」警告 |

步骤字段：`name`、`motion`（`lin`/`ptp`/`gripper`）、`target_mm`、`abc_rad`、`speed_mm_s`；夹爪步骤只有 `gripper_percent`。给 `place_mm` 才生成 `transfer` + `open`，否则序列止于 `lift`。

`estimated_s` 是序列内各段距离/速度加夹爪稳定时间，**不含**从当前位姿到预抓点的空行程。

**节拍是个真问题**：预抓 100 mm 按 5 mm/s 下降，单这一段就 20 s，加抬升 12 s、转移若干秒，30 s 目标结构上就达不到。下降速度必须先实测再定，下降段保持低速、空行程提速是唯一出路。

### grasp/calibration.py — 标定误差评估

拿未参与标定的独立物理点，比「视觉预测的 World 坐标」和「机器人实到坐标」的欧氏距离。`mean < 20 mm` 且 `max < 25 mm` 才给 `verdict.pass`。可选传 `reprojection_residual_px` 一并汇总，但那只作过程指标，不进验收。`--example` 可印出输入 JSON 格式。

### Code/robot/libiiwa/ — 执行层

前三个是联调包原脚本，**一个字节没改**；`grasp_run.py` 是新增的唯一执行入口。

| 文件 | 作用 |
| --- | --- |
| `read_iiwa.py` | 只读。等 smartPAD 回连后打印关节角、法兰 XYZ 与姿态。`--ip` 改监听地址 |
| `gripper.py` | 夹爪 14 字节协议。`opening_percent()` 回读，`set_and_verify_opening()` 下发并等到位。命令行 `python gripper.py status / open / close` |
| `move_z_close_libiiwa.py` | 联调自检：World Z ±50 mm、5 mm/s、到位后开或合。带 RUN 二次确认、起点校验、错误码检查、45 s 到位等待、异常 `command_stop()`。`grasp_run.py` 的安全分支就是从这里抄的 |
| `grasp_run.py` | 按 `app.pipeline` 的 JSON 逐段执行。预检姿态一致性 → 打步骤表 → RUN 确认 → 逐段设 LIN/PTP 与速度、下发、轮询 `near_pose` → 夹爪步骤按百分比下发。只做保持姿态的平移，序列里出现姿态变化会拒绝执行 |

`grasp_run.py` 的夹爪中间开度用同一帧格式只改第 9 字节，所以不需要动 `gripper.py`。

### tests/ — 离线测试

| 文件 | 覆盖 |
| --- | --- |
| `test_plush.py` | 合成帧命中、空桌、多目标、触边、空洞、反射矩阵拒绝、完整链路 |
| `test_pose.py` | 工具轴朝下、TCP 偏置方向、下压深度、yaw 映射、欧拉角往返、非刚体拒绝 |
| `test_sequence.py` | 步骤顺序、预抓高度、姿态保持、节拍估算、参数越界 |
| `test_calibration.py` | 独立点误差、20/25 判定、重投影汇总 |
| `test_attempts.py` | CSV 往返、六分类、分组统计、矛盾行拒绝 |

---

## 五、怎么跑

### 离线

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-offline.txt

.\.venv\Scripts\python -m app.pipeline --demo
.\.venv\Scripts\python -m app.pipeline --demo --config examples\demo_config.json
.\.venv\Scripts\python -m grasp.calibration --demo
.\.venv\Scripts\python -m unittest discover -s tests
```

`--demo` 应得到 `status=candidate`、`source=synthetic`、相机系 Z 650 mm。不带配置时 `grasp.blocked` 为 `no_extrinsics`；把 `examples/demo_config.json` 里外参填上、TCP 留空则变成 `tcp_uncalibrated`。**这两个阻断状态是故意设计的**，说明链路在正确的位置停下了。

真实数据用 `--record 记录.json` 回放。

### 深度帧记录格式

空桌背景与当前帧存进同一个 NPZ 的两个数组 `background_mm`、`current_mm`，形状相同、对齐，0 或非有限值为无效。输入是去畸变的光轴深度 Z；SDK 给的是沿射线距离时需先换算。彩色图仅供人工复核，用于掩膜前要注册到深度系。相机或工作台动过必须重采空桌。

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

`intrinsics` 顺序 fx、fy、cx、cy。裁过图就要把主点减去裁剪偏移。阈值按空桌波动、玩偶最低躯干高度、工作距离三者定，别照抄。

### 实机

```powershell
cd Code\robot\libiiwa
python read_iiwa.py                          # 先确认能读到位姿
python move_z_close_libiiwa.py               # 预览 Z ±50 mm
python move_z_close_libiiwa.py --execute     # 手放急停上，输 RUN
python grasp_run.py --target 结果.json --execute --log ..\..\..\trials.csv
```

`grasp_run.py` 不带 `--execute` 只打印步骤表，不连控制器发指令。

---

## 六、性能指标与验收口径

| 指标 | 目标 | 口径 |
| --- | --- | --- |
| 独立点定位偏差 | 均值 <20 mm、最大 <25 mm | 未参与标定的独立物理点，机器人实到 vs 视觉输出，欧氏距离 |
| 重投影残差 | 记录并报告 | 标定内部指标，不作验收依据 |
| 固定点重复性 | 10 次全部成功 | 同一位置多次抓取，验证序列与夹持稳定 |
| 随机抓取成功率 | ≥90%（30 次中 27 次） | 位置随机不重复，失败按原因分类 |
| 单次循环时间 | ≤30 s | 采图开始到放置完成，待实测 |
| 玩偶损坏 | 0 次 | 目视检查压痕/变形，单独计数不稀释成功率 |
| 通信可靠性 | 100/100 | 连发指令执行次数与回传 ID 的一致率 |

固定点与随机点两组数据分开统计，不合并。每个摆位独立编号，首次与允许重试后的成功率分别记，拒抓也计入总试次。记录摆姿、图像、候选/实际点、开度、耗时、放置与损伤。

失败分六类：**感知、标定定位、运动、夹持、掉落放置、通信**。改算法前先用同一批留出摆位比较，再上机复核。

---

## 七、三阶段实施计划

### 阶段一：链路收尾（D1–D8，里程碑 D8 首通闭环）

- **D1–D2 前置关卡**：确认零点/位置与转矩传感器参照已消除 Safety 报错；确认 SmartServo 授权；确认相机与 `192.168.1.x` 同网段；测量工具 TCP。
- **D3–D5 标定**：相机内参 + Eye-to-Hand，20–30 组多样位姿（至少 3 个不平行旋转轴，单轴转 20–30°），逐组残差分析、粗差剔除后重解，独立点物理验证 <20 mm。
- **D6–D8 首通**：采集空桌基准图，跑 `app.pipeline` 得候选点，填外参与 TCP，生成 `T_world_tcp` 与序列，用 `grasp_run.py` 完成第一次抓放。

**验收**：独立点物理偏差达标 + 单帧首次抓取成功。

### 阶段二：连续稳定（D9–D16，里程碑 D14 达标）

- **D9–D11 动作序列**：调预抓高度、下降速度、夹持开度；PTP 转移段如需引入要重新实机验证路径；空行程速度提到实测安全值。
- **D12–D14 连续测试**：固定点 10 次 + 随机点 ≥30 次，逐次写进 CSV。
- **D15–D16 调参**：按失败占比最高的那一类改，改完再测 30 次对比。

**验收**：固定点重复性达标，随机点 ≥90%，失败原因可分类归因。

### 阶段三：材料与交付（D17–D21）

交付物随阶段产出，D17 起统一归档。

---

## 八、技术选型

| 维度 | 方案 | 理由 |
| --- | --- | --- |
| 通信 | libiiwa + SmartServo，PC 端 12225 | 已实测跑通，状态回传可靠 |
| 运动 | LIN 为主，PTP 转移段按需引入 | 直线轨迹可预测、到位判定可靠；PTP 需重新验证路径 |
| 感知 | RANSAC 去平面 + 空桌背景差分，ROI 动态生成，Z 取局部中值 | 单目标固定相机，几何条件足够；不引入神经网络 |
| 抓取点 | 距离变换 + 形态学 + 局部深度方差评分 | 可解释、可调参，失败时能定位是哪个约束没满足 |
| 夹持 | 以太网夹爪，开度可回读；试验中间开度 | 协议支持任意 0–100，改第 9 字节即可 |
| 标定 | Eye-to-Hand，20–30 组多样位姿，独立点复核；工具 TCP 单独标定 | 手外固定相机外参稳定；TCP 未标定会造成系统性偏差 |
| 架构 | 执行层三个已验证脚本不动 + 感知/位姿/序列/日志四层新增 | 已验证的部分不加复杂度，只补缺口 |
| 鲁棒性 | 复用现有状态机，六分类失败日志自动记录 | 状态码与开度回读可程序化获取 |

---

## 九、风险与应对

1. **工具 TCP 未标定**。`/Tcp1` 与 `Gripper (Root)` 重合时 TCP 在法兰中心，视觉点按指尖算会系统性偏一个夹爪长度（50–100 mm），远超 20 mm 指标。必须先测 TCP 并写入工具数据，代码里已强制阻断。
2. **机器人型号**。实机是 14 kg / 820 mm，工作空间、负载、节拍都按这个算。
3. **SmartServo 授权与端口**。现场跑过的是 `PcControl`（30006），libiiwa 需要 `LibIiwa`（12225），两者不是一回事。日志出现过 `PC request: request_incomplete`，协议健壮性要盯。
4. **部署依赖**。`libiiwa.py` 不在联调包内，需从上游 commit `a17a49114cbbbc1a794d66eaccd6e41586c75441` 取；Java 6 构建需 4 处显式类型转换；`processDataContainer` 合入 `RoboticsAPI.data.xml`；Java 侧 `controller_ip` 填上位机 IP。
5. **节拍**。5 mm/s 下 50 mm 要走 10 秒，30 次连续抓取仅空行程就 10 分钟。空行程速度必须实测后提高，下降段保持低速。
6. **夹持粒度**。示例只有 0%/100% 两档，玩偶可能需要中间开度；协议支持任意值，代码已支持。
7. **毛绒深度缺失**。先看 `roi_invalid_depth_ratio`，再决定是否要中值滤波、空洞填补或 RGB 掩膜兜底。可靠 Z 缺失时应拒抓该候选。
8. **手眼退化**。只平移会让 AX=XB 退化；位姿需覆盖至少 3 个不平行旋转轴，单轴转 20–30°，20–30 组多样位姿优于 30 组近重复姿态。

---

## 十、交付物

| 交付物 | 产出时点 | 归档 |
| --- | --- | --- |
| 工具 TCP 标定记录 | D1–D2 | D17 |
| 相机内参 + 手眼标定报告（残差表、独立点误差） | D3–D5 | D17 |
| 抓取点检测代码 + 参数说明 | D6–D8 | D17 |
| 连续抓取日志 CSV（目标、实到、开度、失败类别） | D12–D16 | D18 |
| 可执行代码仓库（含 README 与运行说明） | 持续 | D19 |
| 实机抓取视频 + PPT 与经验总结 | D18–D20 | D21 |

## 十一、待确认参数

| # | 问题 | 未确认时的默认 |
| --- | --- | --- |
| 1 | 联调包的 iiwa 14 R820 是否就是本项目机器人 | 按是处理，现场核对铭牌 |
| 2 | 工具 TCP 是否已另行标定 | 按未标定处理，D1 先测 |
| 3 | 相机 IP 与 `192.168.1.x` 是否同网段 | 按需要改 PC 第二网卡处理 |
| 4 | 玩偶尺寸、颜色、重量 | 按 200 mm / 300 g、浅色处理 |
| 5 | SmartServo 授权是否到位 | 按已授权处理（联调已跑通） |
| 6 | 评分细则原文 | 按「链路完整 + 误差可归因」优先 |

## 十二、安全边界

全程 T1 / 低倍率验证；PTP 路径首次运行前先空跑预览；所有运动脚本保留 RUN 二次确认与 `command_stop()`；修改 `SafetyConfiguration.sconf` 前先备份；首次抓放手扶保护，夹持力从小往大试。

仓库里没有任何连接过真实机器人的参数。速度、TCP、外参一律现场确认，别把示例数字当实测值用。

---

## 协作

分工按采集/标定、感知、执行、测试记录四项开 Issue。PR 附复现命令，并注明证据是合成、现场回放还是实机。
