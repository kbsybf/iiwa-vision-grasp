# KUKA iiwa 视觉抓取

固定在图漾 FM851-E2 手外相机下，让 LBR iiwa 14 R820 自主定位桌面上的单个目标，抓起来放到指定位置，全程无人干预，失败可诊断。

**渐进路线**：先抓形状规则的小木块，把链路、手眼和 TCP 精度打透；再升级到毛绒玩偶，处理柔性变形与深度缺失。两阶段共用同一套代码，只换阈值和验收重点。

**当前定位**：执行层、视觉、位姿、序列全链路已在实机闭环跑通。12-23 已完成相机抬高拉近至 45°/0.95 m、机械臂高空分步解腕至 0.01° 纯竖直顶抓（夹爪正对摄像头）、新机位手眼标定（15 train 残差 `3.60/8.77 mm`、3 validation `3.94/5.36 mm`），并在提速参数（20/100 mm/s）下完成**木块固定点 10/10 连续验收**（[logs/fixed_10_20261223.csv](file:///D:/iiwa-vision-grasp/logs/fixed_10_20261223.csv)：成功率 10/10、0 滑脱、单次纯执行均值 21.4 s / 最大 22.5 s，达标 ≤30 s 节拍）。阶段 0 剩余验收项：独立物理点定位误差（<20/<25 mm）与随机摆位 ≥27/30 连续统计。

- 机器人：KUKA LBR iiwa 14 R820，Sunrise.OS 1.16.1.9
- 上位机：Windows + Python 3.12，libiiwa + SmartServo，监听端口 12225
- 相机：图漾 FM851-E2，手外固定，彩色 + 深度
- 夹爪：以太网夹爪，14 字节协议，`192.168.1.29:8888`

> 上位机 IP 不进版本库。这台机器的网卡地址会变，代码里用 `--ip` 传，不写死在文件里。

---

## 一、项目目标与边界

**做**：单目标、桌面平面内任意位置、姿态随机、从上往下抓、固定放置位。

**不做**：多目标分拣、堆叠遮挡、移动目标跟踪、多相机融合。

**视觉任务的定位**：输出一个可抓的 3D 点加固定接近方向（5DoF），不求完整 6D 位姿。物体姿态随机但抓取方式固定，多出来的自由度没有可靠的验证手段。

---

## 二、渐进路线：木块 → 玩偶

### 阶段 0：小木块（先做这个）

**为什么先抓木块**：刚性、不变形、深度完整、尺寸可量。这四条让「误差从哪来」变得可判断——抓歪了就是标定或 TCP 的问题，不会和「物体被夹变形」混在一起。木块还是唯一能给出**可信真值**的目标：用卡尺量出顶点位置，就能直接算视觉误差。

木块阶段要拿到的东西：

1. 手眼标定与工具 TCP 的独立点误差 <20 mm（用木块顶点当独立点）
2. 固定位姿连抓 10 次全成
3. 随机摆位 ≥27/30

**参数起点**（按实拍帧整定，不是最终值）：

| 参数 | 倾向 | 原因 |
| --- | --- | --- |
| `max_std_mm` | 调小到 2–3 | 刚性平面深度很稳，放宽只会放进噪声 |
| `min_delta_mm` | 调到块高的一半以上 | 避免桌面纹理被当成目标 |
| `min_area_px` | 按实拍块面积压 | 小块容易被面积门限筛掉 |
| `min_clearance_px` | 可放宽到 2 | 块小，离边界 3px 可能全被判掉 |
| `close_percent` | 0 起步 | 先试全闭合，抓不住再试中间开度 |
| `pre_grasp_mm` | 100 | 块矮也用 100，慢降段短，节拍影响小 |

**两个坑提前说**：

- **斜放要 yaw 对齐**。木块长边斜着放时，夹爪斜夹容易滑。当前 `yaw_deg` 是手填常数（`examples/demo_config.json`），还没有自动估计朝向——这是木块阶段的已知局限，别指望它自己转正。用 `cv2.minAreaRect` 从最小外接矩形取主轴角度是下一步的实现方向。
- **黑色或高反光的块深度会丢**。深黑吸光、镜面反光都会造成大面积无效深度。先用浅色亚光块，跑通了再挑战难材质。看 `roi_invalid_depth_ratio` 判断是不是这个原因。

### 阶段 1：毛绒玩偶（迭代目标）

木块达标后才动这块，新增四个难点：

| 难点 | 表现 | 应对 |
| --- | --- | --- |
| 深度空洞 | 绒毛边缘和深色区域没深度 | 看 `roi_invalid_depth_ratio`；必要时中值滤波、空洞填补，或 RGB 掩膜兜底 |
| 柔性变形 | 夹紧后形状变、抓取点位移 | 试中间开度，减小夹持力；抓取点偏向躯干中心 |
| 姿态多样 | 坐/躺/侧翻的可见表面积差异大 | 三类各采一组帧，分别整定阈值；某类常漏检再上 RGB |
| 无 6D 真值 | 无法验证完整位姿 | 只验 3D 点和成功率，放弃 6D 位姿的精度主张 |

**代码不用改**。感知、位姿、序列三层对两类目标的处理是一样的，差别只在阈值、`close_percent` 和验收口径。

---

## 三、当前进度

### 已实机跑通

| 项 | 现状 |
| --- | --- |
| 机器人通信 | libiiwa + SmartServo，smartPAD 侧 `LibIiwa` 应用主动回连 |
| 状态读取 | `get_state(refresh=True)` 可读关节角、笛卡尔位姿、外部力矩、错误码、运动状态、就绪状态 |
| 夹爪控制 | 开度 0–100% 可回读，动作后校验到位 |
| 直线运动 | World Z ±50 mm，保持姿态，5 mm/s，异步下发 + 轮询到位 |
| 安全机制 | RUN 二次确认、起点校验、错误码检查、45 s 超时、异常 `command_stop()` |
| 运行模式 | T1 与 AUT 均已在现场启动验证 |

### 离线已完成

感知（平面拟合 + 背景空洞平面补齐 + 背景差分 + 顶面高度带选点 + 候选评分）、位姿链合成、六步动作序列、六分类试次日志与统计（含成功试次单独耗时统计）、独立点误差评估、实测姿态模式（`tool_abc_rad` → TCP 与序列），以及执行层的精确 TCP 帧收发封装（`comm_guard`）、自动分步关节复位、高空分步竖直摆正脚本（`align_vertical.py`）与可选空夹中止（`--abort-empty-grasp`）。352 个测试全部离线，不连机器人。

### 待建设

独立物理点误差复核（<20/<25 mm）、随机 ≥27/30 连续统计、指定放置位关节重规划（避开 A4 内盲区）、木块 yaw 自动对齐、阶段 1 毛绒玩偶迁移、交付材料。

---

## 四、系统架构

```
图漾 FM851-E2（手外固定）
    │  彩色图 + 深度图
    ▼
感知层  perception/plush.py
    RANSAC 去桌面 + 空桌背景差分 → 目标 2D 位置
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

## 五、代码目录

根目录只有两个 `.py`，一个管离线算、一个管记录；其余是可复用的包。

```
├── pipeline.py              离线入口：一帧深度 → 候选点 → 位姿 → 序列，输出 JSON
├── trials.py                试次台账：CSV 读写与成功率统计
├── perception/
│   ├── plush.py             单目标深度感知，全部候选逻辑
│   └── surface.py           掩膜内 PCA 闭合轴 yaw / 投影宽度（移植自 RobotVison，仅方向参考）
├── grasp/
│   ├── pose.py              位姿合成、欧拉角、矩阵校验、实测姿态 TCP 反算
│   ├── sequence.py          六步动作序列与节拍估算（place_tcp_mm 覆盖）
│   ├── calibration.py       独立点毫米误差与验收判定
│   ├── tcp_four_point.py    工具 TCP 四点法解算（12-15 实测）
│   ├── board_pose.py        棋盘格在相机系的位姿（手眼采集）
│   ├── handeye_session.py   手眼采集会话：追加/覆盖检查/生成输入
│   ├── handeye.py           Eye-to-Hand 解算（AX=XB）+ 残差/粗差/退化检查 + 冻结闸门
│   └── graspgen.py          GraspGen 6-DoF 候选接入：相机系米制 → T_world_tcp（毛绒阶段）
├── Code/robot/libiiwa/      联调包（三个原脚本 + 执行入口与通信/自检封装）
│   ├── read_iiwa.py         读关节角与法兰位姿
│   ├── gripper.py           以太网夹爪协议
│   ├── move_z_close_libiiwa.py   World Z ±50 mm 自检
│   ├── grasp_run.py         按流水线 JSON 执行完整抓取（含分步复位、空夹检测与台账记录）
│   ├── align_vertical.py    高空 SLERP 分步摆正到竖直顶抓（消掉 27° 倾角并输出新 SAFE 读数）
│   ├── comm_guard.py        精确 TCP 帧收发封装（不改上游 libiiwa.py，修复拆包/过读/EOF 误报）
│   └── requirements.txt     numpy 1.26.4 + scipy 1.13.1
├── tests/                   全部离线单测（unittest discover -s tests）
├── RobotVison/              组内交接参考快照（手眼 GUI / 位姿窗口，不接入主链路，见 SOURCE.md）
├── Fast-RUA/                上游 Fast-RUA 源码快照（仅参考，见 SOURCE.md）
├── docs/graspgen.md         GraspGen 候选输入格式、转换公式、云端部署与边界（毛绒阶段）
├── examples/demo_config.json   配置骨架：工具 TCP、0.01° 竖直 ABC、12-23 16:01 新机位外参与 20/100 提速参数已填
├── examples/camera_fm851_e2.json  FM851-E2 出厂内参冻结（1280×960，12-15）
├── requirements-offline.txt    numpy + opencv（离线部分只依赖这两个）
└── README.md
```

### pipeline.py — 离线入口

把一帧深度跑完整条链，结果打成 JSON。它是唯一需要手动跑的离线模块，其余文件都被它调用。

| 函数 | 作用 |
| --- | --- |
| `replay(bg, current, config)` | 主函数。`config` 带内参、阈值、外参、TCP、放置位 |
| `_grasp(result, config)` | 加 World 表面点与 `T_world_tcp`；有 `tool_abc_rad` 时按实测姿态反算抓取/放置 TCP，否则沿用垂直顶抓；无候选、缺外参、缺 TCP 分别标 `no_candidate`、`no_extrinsics`、`tcp_uncalibrated`，都不出目标 |
| `demo()` | 合成 65×81 深度帧：桌面 700 mm + 椭圆目标 650 mm + 4 mm 起伏小面 |

能不能出目标只由 `grasp.status` 表达，只有 `ok` 才带 `plan`。不要在这里加「用默认值兜底」的分支——那会把未标定的数字送进实机。

### trials.py — 试次台账

一次抓取写一行 CSV。行必须自洽：成功则失败类别是 `无`，失败则必须填类别，矛盾行直接抛错。

| 函数 | 作用 |
| --- | --- |
| `append_attempt(path, row)` | 校验并追加一行 |
| `read_attempts(path)` | 读回全部行 |
| `summarize(rows)` | 按固定/随机分组统计成功率、误差均值与最大值、全试次与成功试次耗时（`success_duration_mean_s` / `success_duration_max_s`）、失败类别分布（误差列为执行残差，非验收定位偏差，见下） |

分组口径写在 `TARGETS`：固定组 10 次全成，随机组 ≥30 次且 ≥90%。样本不够时 `pass=false`，`enough_trials` 单独给出。

CSV 列固定为 `trial, time, group, pose, target_x_mm, target_y_mm, target_z_mm, actual_x_mm, actual_y_mm, actual_z_mm, error_mm, opening_percent, duration_s, result, failure, note`。`failure` 只取 `无`、感知、标定定位、运动、夹持、掉落放置、通信。`duration_s` 是执行段耗时：`grasp_run.py --log` 从回连完成后（装好精确帧收发）起表，**不含**等待 smartPAD 启动 LibIiwa 的回连耗时，也不含采图/感知与起点位姿到预抓点的空行程；回连阶段失败没有执行段，记实际等待时长。判断 30 s 节拍须把 `duration_s` 与采图感知、起点位姿到预抓点的空行程、执行前 A7 对齐转角（见 `sequence.py` 的 `perception_s` / `from_pose_mm` / `a7_align_deg`）相加，不能直接拿它当完整循环时间。

`actual_*` 与 `error_mm` 由 `grasp_run.py --log` 在下降到位后**自动回填**：`actual_*` 是末端 TCP 的到位回读坐标（World，mm），`error_mm = |actual − target|`（`trials.pose_error_mm`），语义是**执行残差**（指令抓取点 vs 到位回读，量级 0.5–2 mm），**不是**验收用的 20 mm 独立点定位偏差——后者由 `grasp.calibration` 拿未参与标定的独立物理点单独评定（见第七节）；`summarize()` 的 `error_mean_mm` / `error_max_mm` 同样只是执行残差统计，不得当定位验收指标引用。物体落点与目标损坏不在 `actual_*` / `error_mm` 里，需目视/视频确认后人工写进 `note` 或单独台账。下降到位之前就中止的试次（无候选、外参/TCP 缺失、回连失败、起点闸门拒绝）`actual_*` 与 `error_mm` 留空，不补 0。

### perception/plush.py — 单目标感知

只用深度，不碰 RGB。所有阈值来自配置，不硬编码。

| 函数 | 作用 |
| --- | --- |
| `rays(shape, intrinsics)` | 逐像素视线向量 `(u-cx)/fx, (v-cy)/fy, 1` |
| `table_plane(points, tol)` | RANSAC 抽平面（100 次迭代）+ SVD 精化，法向朝相机 |
| `candidate(bg, current, intrinsics, policy)` | 主流程，见下 |

`candidate` 的顺序：拟合桌面 → 同时筛「比背景近」且「高于桌面」的像素 → 开运算去碎点 → 连通域按面积筛 → 只允许 1 个区域（0 个 = 空桌，多个 = 多目标）→ 触边拒抓 → 可选长宽比过滤（`max_aspect`）→ 侧视顶面高度带隔离（`height >= p95 - top_band_mm`，默认 `6 mm`，避免立面面积把选点拉到前缘；顶面过窄时自动回退整块并标 `surface_band="full_fallback"`）→ 距离变换量离边界多远 → 5×5 邻域**桌面法向高度**方差过滤（顶视等价于深度方差，侧视消除视角斜率对顶面的误惩罚）→ 按「距边界 / 平整度 / 距支撑区质心居中」评分取最高 → 局部中值深度反投影。

命中给 `uv_px`、`camera_mm`、`clearance_px`、`depth_std_mm`、`surface_height_mm`、`surface_band`、`top_band_px`、`mask_px`、`roi_invalid_depth_ratio`；拒抓给 `reason`，取值 `table_fit`、`empty`、`multiple_targets`、`clipped_target`、`aspect_out_of_range`、`no_supported_patch`。每个拒抓原因对应一个能定位的约束，不许静默吞掉。

`roi_invalid_depth_ratio` 是 ROI 框内的空洞率上界。真实数字要用人工标注掩膜测——空洞本身不会进入由有效深度生成的掩膜，直接统计会低估。

### grasp/pose.py — 位姿合成

纯矩阵运算，不连机器人。整条链最容易出错的地方在这里。

| 函数 | 作用 |
| --- | --- |
| `validate_rigid(matrix, name)` | 4×4 合法性：有限、底行 `0 0 0 1`、旋转正交、右手 |
| `tool_rotation(yaw_deg)` | 顶抓姿态：工具 Z 轴朝 World −Z，绕 World Z 转 `yaw_deg` |
| `euler_zyx(rotation)` | 转 KUKA A/B/C。内禀 ZYX，等价 `Rotation.from_euler("ZYX")`；含万向锁分支与重建校验 |
| `tcp_target(surface, yaw, t_grasp_tcp, depth)` | 理论顶抓姿态：工具 Z 朝下 |
| `approach_from_abc(abc)` | 实测 A/B/C 对应的抓取系 +Z（接近方向） |
| `tilt_from_vertical_deg(abc)` / `nearest_vertical_abc(abc)` | 计算工具相对竖直的倾角，以及保留当前腕部 yaw 的最小旋转竖直顶抓姿态 |
| `tcp_from_surface(surface, abc, t_grasp_tcp, depth, vertical_depth=False)` | 实测姿态主函数：支持沿接近轴或纯竖直 World −Z 下压 depth，倾斜 >5° 时附告警 |
| `tcp_from_tip(tip, abc, t_grasp_tcp)` | 实测姿态补偿：给定尖端落点与当前 A/B/C，返回 `T_world_tcp`（现场 27° 倾斜工具用这个） |
| `tip_from_tcp(t_world_tcp, t_grasp_tcp)` | 上式的逆：由 TCP 位姿反推尖端落点，用于下降到位后的独立核对 |

```
T_world_tcp = T_world_grasp @ translate(0, 0, grasp_depth_mm) @ T_grasp_tcp
xyz_m   = T_world_tcp[:3, 3] / 1000
abc_rad = euler_zyx(T_world_tcp[:3, :3])
```

- `T_grasp_tcp`：抓取系 → 控制柜 TCP。**必须实测**。工具数据还停在法兰（`/Tcp1` 与 `Gripper (Root)` 重合）时它等于 `translate(0,0,-L)`，L 是 Tcp1 系下接触点到原点的距离（12-15 四点法实测 `p≈(-0.58, 3.00, 200.45) mm`，已填入 `examples/demo_config.json`），漏掉就是同量级系统偏差，直接击穿 20 mm 指标。
- `grasp_depth_mm`：TCP 越过表面点的深度，正值表示继续下压。
- 顶抓且 `yaw_deg=0` 时解为 `A=0, B=0, C=π`；`yaw_deg` 直接进 A。
- 配置填 `tool_abc_rad` 后主链路走 `tcp_from_surface`：下压方向由该 A/B/C 决定，`yaw_deg` 被忽略；`plan.steps[].abc_rad` 保持实测姿态，`grasp_run` 的 5° 起点闸门按它判定。

`T_grasp_tcp` 传 `None` 抛异常；平移接近 0 时在结果里挂 `warning`——那基本意味着没标定，仍是法兰中心。

### grasp/tcp_four_point.py — 工具 TCP 四点法解算

示教器「工具 Gripper / TCP Tcp1 / 全局」页的四组读数进来，输出 Tcp1/法兰系下的接触点偏移 `p`、固定点 `q`、逐点残差、留一法漂移和 `T_grasp_tcp`。纯离线，不连机器人。

| 函数 | 作用 |
| --- | --- |
| `solve(points)` | 解 `R_i·p + t_i = q`；设计矩阵秩 <6（姿态共轴）直接拒绝；残差 >10 mm 或留一法漂移 >15 mm 标 `check`（只是粗筛，不是验收口径） |
| `grasp_tcp_matrix(p_mm)` | 按仓库约定（抓取系与 Tcp1 同姿态，R=I）生成 `T_grasp_tcp`，平移 = `-p` |
| `parse_point(text)` | `标签\|X,Y,Z\|A,B,C` 或 `X,Y,Z\|A,B,C`（mm/度） |

```
.venv/Scripts/python -m grasp.tcp_four_point --point "P1|X,Y,Z|A,B,C" --point ...
```

只解位置，不解绕 Z 的安装角（ABC）：四点法对这个角不可观，`R=I` 假定两指张开方向沿 Tcp1 的 Y；实际安装有偏角时用 `yaw_deg` 吸收。**四点法结果只填 PC 侧 `T_grasp_tcp`，柜内 `Tcp1` 保持与法兰根重合**，两边都填会重复补偿一个杆长。

### grasp/board_pose.py 与 grasp/handeye_session.py — 手眼标定采集（D3–D5）

出厂内参冻结在 `examples/camera_fm851_e2.json`（FM851-E2，`1280×960`，`fx=fy=1101.37, cx=640.51, cy=485.00`，`depth_scale_mm=1.0`，畸变按 0 处理）。**12-15 决定直接使用出厂内参，不做棋盘格自标核对**；分辨率必须锁定 `1280×960`，切到 `640×480` 必须换那一套内参。

| 模块 | 作用 |
| --- | --- |
| `grasp.board_pose` | 从一张 1280×960 棋盘格图测 `T_camera_target`：图像尺寸必须等于内参分辨率；角点未检出不兜底；板心解到相机后方或重投影 RMS > 2 px 拒绝。输出 4×4 矩阵、`reprojection_rms_px` 与所用棋盘规格 |
| `grasp.handeye_session` | 采集会话：`--add` 把 `board_pose --out` 的 JSON 和 `read_iiwa` 的 `X,Y,Z,A,B,C` 追加成一条（自动转 `T_world_tcp`）；默认输出进度、旋转覆盖、重投影告警与 `ready`；`--write-handeye` 生成 `grasp.handeye --input` 输入；`--solve` 直接解；样本 `split` 仅接受 `train`/`validation`/`excluded`（省略即 `train`），拼错如 `val` 直接报错拒绝，不会被悄悄当训练样本 |

现场采集（建议 12–20 组、至少 6 组；需 ≥3 个不平行旋转轴，单轴相对转角 20–30°）：

```
.venv/Scripts/python -m grasp.board_pose --image calib\p01.png --cols 9 --rows 6 --square-mm 20 --out calib\p01_target.json
.venv/Scripts/python -m grasp.handeye_session --session calib\handeye.json --add p01 --tcp "50.4,341.2,543.7,94.68,30.04,109.73" --target-file calib\p01_target.json
.venv/Scripts/python -m grasp.handeye_session --session calib\handeye.json                # 进度与旋转覆盖检查
.venv/Scripts/python -m grasp.handeye_session --session calib\handeye.json --solve        # 解 T_world_camera
.venv/Scripts/python -m grasp.handeye_session --session calib\handeye.json --write-handeye calib\handeye_input.json
.venv/Scripts/python -m grasp.handeye --input calib\handeye_input.json --out calib\handeye_report.json
```

- 棋盘格刚性固定在夹爪/工具上；整场板面朝向相机不要倒置（对称棋盘倒置会被从对角起排，表现为一条坏位姿）。方格边长按**实测**填，填错只等比缩放平移、不会报错。
- `--tcp` 用 `read_iiwa` 的 Tcp1 读数（柜内工具数据为 0，即法兰位姿）；不要把 `T_grasp_tcp` 混进手眼输入，板子在 TCP 系的固定偏置由 `T_gripper_target` 一起解出。
- 彩色图若未与深度图配准，用 `--intrinsics` / `--distortion` 覆盖为彩色内参；直接套深度内参会把板位姿系统带偏。
- 解出的 `T_world_camera` 填进 `examples/demo_config.json`，再用 `grasp.calibration` 拿独立点复核 `<20 mm`。
- **冻结闸门 `acceptance`（12-16 新增）**：`grasp.handeye` 报告多出 `acceptance`，四项全过才 `freezable=true`：①闭合残差均值 ≤5 mm 且最大 ≤10 mm（`status=ok`）；②旋转刚性：两两 `||Δangle(板)−Δangle(夹爪)||` 最大 ≤0.3°（与手眼外参无关，专门抓棋盘相对夹爪微动）；③留一法外参平移散布最大 ≤10 mm；④留出验证：样本标 `split:"validation"`（至少 3 个，不参与求解），板心/角点误差 ≤20 mm（给 `board{cols,rows,square_mm}` 才算角点误差，否则只算板心）。`split:"excluded"` 不参与求解也不计入总数。`grasp.handeye_session` 的 `--write-handeye`/`--solve` 会保留 `board` 与 `split`。**validation 不足或任一项不过时，禁止把该 `T_world_camera` 填进配置。**

### grasp/sequence.py — 动作序列

只产出数据，不下发。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `pre_grasp_mm` | 100 | 预抓点高度，方案区间 80–150；越界只 warning 不阻断 |
| `lift_mm` | 60 | 抓后抬升 |
| `descend_mm_s` | 5 | 下降与抬升速度，慢速段 |
| `transfer_mm_s` | 50 | 空行程速度，待实测可提高 |
| `close_percent` / `open_percent` | 0 / 100 | 夹爪开度；木块 0% 起步，玩偶试中间值 |
| `transfer_motion` | `lin` | 改 `ptp` 会挂「PTP 未实机验证」警告 |

步骤字段：`name`、`motion`（`lin`/`ptp`/`gripper`）、`target_mm`、`abc_rad`、`speed_mm_s`；夹爪步骤只有 `gripper_percent`。给 `place_mm` 才生成 `transfer` + `open`，否则序列止于 `lift`。`place_mm` 是方块底面落点，不是 TCP；实测姿态模式下 pipeline 会传入 `place_tcp_mm`（底面点 + 方块高 + 工具补偿反算），`transfer` 下发该 TCP，旧调用不给时仍把 `place_mm` 直接当 TCP。

`estimated_s` 是序列内各段距离/速度加夹爪稳定时间，**不含**从当前位姿到预抓点的空行程。节拍预算逐相位统计 `perceive`、`align_a7`、`approach`、`descend`、`close`、`lift`、`transfer`、`open`：当 `pipeline.py` 的 `auto_yaw` 或 `grasp.graspgen` 可执行模式需要执行前原地转 A7（传入 `a7_align_deg`，绝对角 >0.5°）时，`align_a7` 作为**待实测缺口**入账（不计 0 秒），`cycle_decision` 不会给出 `fits`；缺 `perception_s` 或 `from_pose_mm` 同样只给 `unknown`，已知相位合计超 30 s 则直接 `over`。

**节拍是个真问题**：预抓 100 mm 按 5 mm/s 下降，单这一段就 20 s，加抬升 12 s、转移若干秒，30 s 目标结构上就达不到。下降速度必须先实测再定，下降段保持低速、空行程提速是唯一出路。

### grasp/calibration.py — 标定误差评估

拿未参与标定的独立物理点，比「视觉预测的 World 坐标」和「机器人实到坐标」的欧氏距离。`mean < 20 mm` 且 `max < 25 mm` 才给 `verdict.pass`。可选传 `reprojection_residual_px` 一并汇总，但那只作过程指标，不进验收。`--example` 印出输入 JSON 格式。

木块阶段用块顶点当独立点，精度验证会扎实得多——这是先做木块的另一个价值。

### grasp/graspgen.py — GraspGen 6-DoF 候选接入（毛绒阶段，默认不启用）

把云端 GraspGen ZMQ 服务导出的候选 JSON（相机系、米）转成本仓库的 `T_world_tcp`，供 `grasp.sequence.plan` 使用。上游约定：4×4 位姿是夹爪 base link、+Z 接近、+X 闭合、base→指尖 = `depth`；本仓库抓取系 Y 为两指张开方向，所以先 `@ translate(0,0,depth) @ Rz(-90° + yaw_offset)` 再走 `world_camera_matrix(T_world_camera, T_texture_depth) → T_grasp_tcp`（配置的 `T_world_camera` 与 `pipeline.py` 同义为 Texture→World 手眼外参，给出 `T_texture_depth` 时其逆被折入；不要把已折好的 Depth→World 再配 `T_texture_depth` 造成双重折入）。不加载模型、不依赖 torch/pyzmq；完整格式、云端启动与未做项见 `docs/graspgen.md`。

| 函数 | 作用 |
| --- | --- |
| `parse_result(data)` | 严格校验导出 JSON：`source=graspgen`、`frame=camera_depth_optical`、`unit=m`、`gripper.depth_m>0`、`grasps` 与 `confidences` 等长且为刚体 / [0,1]；米换算成 mm |
| `to_targets(data, config, policy)` | 主函数。缺 `T_world_camera` / `T_grasp_tcp` 分别 `blocked/no_extrinsics`、`blocked/tcp_uncalibrated`；过滤置信度与顶抓倾角（默认 ≤15°），按置信度排序取前 K；挂 `T_grasp_tcp` 近零与夹爪 `depth` 与实测不符的警告 |
| `demo_data()` | 合成 GraspGen 导出（未接真实模型），供 `--demo` 与单测 |

```
.venv/Scripts/python -m grasp.graspgen --demo --with-plan
.venv/Scripts/python -m grasp.graspgen --input result.json --config examples/demo_config.json --with-plan
```

**边界**：这是候选转换与筛选，不是模型推理；桌面间隙、手指碰撞、可达性、逐候选宽度与夹爪实测几何均未校核，真实输出与真机表现未经验证。

### Code/robot/libiiwa/ — 执行层

前三个是联调包原脚本，**一个字节没改**；`grasp_run.py` 是新增的唯一执行入口。

| 文件 | 作用 |
| --- | --- |
| `read_iiwa.py` | 只读。等 smartPAD 回连后打印关节角、法兰 XYZ 与姿态。`--ip` 改监听地址 |
| `gripper.py` | 夹爪 14 字节协议。`opening_percent()` 回读，`set_and_verify_opening()` 下发并等到位。命令行 `python gripper.py status / open / close` |
| `move_z_close_libiiwa.py` | 联调自检：World Z ±50 mm、5 mm/s、到位后开或合。带 RUN 二次确认、起点校验、错误码检查、45 s 到位等待、异常 `command_stop()`。`grasp_run.py` 的安全分支从这里来 |
| `grasp_run.py` | 按 `pipeline.py` 的 JSON 逐段执行：预检姿态一致性 → 打步骤表 → RUN → 逐段下发并轮询 `near_pose` → 夹爪按百分比动作 |

`grasp_run.py` 有三处跟示例脚本不同，都是实战必需：

1. **夹爪不许等到「开度 == 目标」**。合爪到 0% 时指间夹着 30 mm 的木块，物理上到不了 0%，示例脚本的 `set_and_verify_opening` 会一直等到超时报错。这里的判定改成：**到达目标（空夹），或在「不等于指令前开度」的开度上连续三次读数不变（被物体挡住）**，都算就位，并打印实际开度。指令前那次读数必须先读——帧发出到手指动起来之间有一段静止，把这段静止当成稳定，会让合爪以原开度报成功。
2. **抬升后复读一次开度**。开度变化超过 5% 说明在滑脱，立即中止后续转移，抛 `FailureAbort` 并按**掉落放置**记失败（不再只打警告后记为成功）。文档说得很清楚：开度回读不能单独证明夹住了，但它是唯一可程序化的旁证。
3. **通信类异常单独归因与精确 TCP 帧收发**。回连超时（`TimeoutError`/`socket.timeout`）、连接断开（`ConnectionError`）和运动中偶发短包（`struct.error`）记**通信**，不再兜底成运动；有显式类别时仍以显式类别为准，夹爪指令异常仍是夹持。**回连阶段**（`LibIiwa` 构造里的 bind/accept、设置 socket 超时）的失败同样包成 `FailureAbort(..., "通信")` 并写一行 `失败/通信` 到 CSV（带 `--log` 时），而不是在 try 之外冒泡漏记——拒抓也计入总试次。回连由 `netwait.wait_for_connect` 承载：每 10 s 报一次已等待时长，`--connect-timeout` 默认 120 s（`<=0` 表示一直等），超时按「通信」落一行 CSV，不再无声挂死。连上后由 `comm_guard.install_exact_framing()` 接管实例收发（不改动上游钉死的 `libiiwa.py`），按单/双精度精确字节数（152/304 B）循环拼包并用 `sendall` 发送，避免拆包/越界过读触发 `struct.error`，对端断开则明确报 `ConnectionResetError`。
4. **分步关节复位与可选空夹中止**。`--home-joints` 经 `home_to_joints()` 按最大单轴步长 `10°` 自动插值分步复位（避开大跨度一步 PTP 被柜侧拒绝），终步连续两帧静止确认吸收 `has_active_motion` 偶发回弹，并在异常/超时时主动 `command_stop()`。合爪开度 `<= 目标+5%` 时在 `note` 中标记 `疑似空夹`；传 `--abort-empty-grasp` 可在抬升前立刻中止并按 `失败/夹持` 落账（适合刚性木块批测）。运动轮询 `is_ready_to_move` 连续 3 帧掉线才判退出就绪（单帧抖动不误中止）；退出就绪与到位超时的异常都会附带最后一帧 `last_error`/`ready`/`active`/`fired`/关节角/末端位置/姿态读数，便于现场直接归因，不改变等待与判定逻辑。

只做保持姿态的平移，序列里出现姿态变化会拒绝执行。

### tests/ — 离线测试

| 文件 | 覆盖 |
| --- | --- |
| `test_plush.py` | 合成帧命中、空桌、多目标、触边、空洞、反射矩阵拒绝、完整链路、无候选时的阻断 |
| `test_pose.py` | 工具轴朝下、TCP 偏置方向、下压深度、yaw 映射、欧拉角往返、非刚体拒绝 |
| `test_pose_tip.py` | 倾斜姿态补偿 `tcp_from_tip`/`tip_from_tcp`：与 `tcp_target` 等价、往返、杆长只计一次、非法输入拒绝、12-16 日志数值回放 |
| `test_sequence.py` | 步骤顺序、预抓高度、姿态保持、节拍估算、参数越界 |
| `test_calibration.py` | 独立点误差、20/25 判定、重投影汇总 |
| `test_trials.py` | CSV 往返、六分类、分组统计、矛盾行拒绝 |

---

## 六、怎么跑

### 离线

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-offline.txt

.\.venv\Scripts\python pipeline.py --demo
.\.venv\Scripts\python pipeline.py --demo --config examples\demo_config.json
.\.venv\Scripts\python -m unittest discover -s tests
```

`--demo` 应得到 `status=candidate`、`source=synthetic`、相机系 Z 650 mm。不带配置时 `grasp.blocked` 为 `no_extrinsics`；外参填上、TCP 留空则变成 `tcp_uncalibrated`。**这两个阻断状态是故意设计的**，说明链路在正确的位置停下了。

标定误差用 `python -m grasp.calibration --demo` 验证。真实数据用 `--record 记录.json` 回放。

### 深度帧记录格式

空桌背景与当前帧存进同一个 NPZ 的两个数组 `background_mm`、`current_mm`，形状相同、对齐，0 或非有限值为无效。输入是去畸变的光轴深度 Z；SDK 给的是沿射线距离时需先换算。彩色图仅供人工复核，用于掩膜前要注册到深度系。相机或工作台动过必须重采空桌。

```json
{
  "source": "recorded",
  "frame_id": "block-001",
  "frames_npz": "block-001.npz",
  "intrinsics": [600, 600, 320, 240],
  "depth_scale_mm": 1.0,
  "thresholds": {
    "plane_tol_mm": 3, "min_height_mm": 12, "min_delta_mm": 10,
    "max_std_mm": 5, "min_clearance_px": 4, "min_area_px": 80
  }
}
```

`intrinsics` 顺序 fx、fy、cx、cy。裁过图就要把主点减去裁剪偏移。阈值按空桌波动、目标最低高度、工作距离三者定，别照抄。`perception.record` 写出的 `background_mm` / `current_mm` 已经换算成毫米，所以 `depth_scale_mm` 固定为 `1.0`（原始换算系数留在 `_camera.source_depth_scale_mm`）；若再填原始系数，回放会二次缩放。

### 实机

```powershell
cd Code\robot\libiiwa

python read_iiwa.py --ip <上位机IP>
python move_z_close_libiiwa.py                    # 预览
python move_z_close_libiiwa.py --execute          # 手放急停上，输 RUN

python grasp_run.py --target 结果.json --execute --group 固定 --log ..\..\..\trials.csv
```

`grasp_run.py` 不带 `--execute` 只打印步骤表，不下发运动指令，但预览同样要回连读起点状态并过起点校验；柜子不连时按 `--connect-timeout`（默认 120 s）报时并超时退出。写日志必须带 `--group 固定|随机`，避免两组数据混在一起统计。`duration_s` 从回连完成后起算，与随机连续会话的执行段同口径；等 smartPAD 回连的时间单列在终端「回连耗时」里，不写进试次耗时。

---

## 七、性能指标与验收口径

| 指标 | 目标 | 口径 |
| --- | --- | --- |
| 独立点定位偏差 | 均值 <20 mm、最大 <25 mm | 未参与标定的独立物理点，机器人实到 vs 视觉输出，欧氏距离 |
| 重投影残差 | 记录并报告 | 标定内部指标，不作验收依据 |
| 固定点重复性 | 10 次全部成功 | 同一位置多次抓取，验证序列与夹持稳定 |
| 随机抓取成功率 | ≥90%（30 次中 27 次） | 位置随机不重复，失败按原因分类 |
| 单次循环时间 | ≤30 s | 采图开始到放置完成，待实测 |
| 目标损坏 | 0 次 | 目视检查压痕/变形，单独计数不稀释成功率 |
| 通信可靠性 | 100/100 | 连发指令执行次数与回传 ID 的一致率 |

固定点与随机点两组数据分开统计，不合并。每个摆位独立编号，首次与允许重试后的成功率分别记，拒抓也计入总试次。记录摆姿、图像、候选/实际点、开度、耗时、放置与损伤。

失败分六类：**感知、标定定位、运动、夹持、掉落放置、通信**。改算法前先用同一批留出摆位比较，再上机复核。

木块阶段与玩偶阶段分别跑一套、分别达标；不要拿木块的成功率代表玩偶。

---

## 八、三阶段实施计划

### 阶段一：链路收尾（D1–D8，里程碑 D8 首通闭环）

- **D1–D2 前置关卡**：确认零点/位置与转矩传感器参照已消除 Safety 报错；确认 SmartServo 授权；确认相机与控制器同网段；测量工具 TCP。
- **D3–D5 标定**：相机内参 + Eye-to-Hand，20–30 组多样位姿（至少 3 个不平行旋转轴，单轴转 20–30°），逐组残差分析、粗差剔除后重解，独立点物理验证 <20 mm。
- **D6–D8 首通**：采集空桌基准图，跑 `pipeline.py` 得候选点，填外参与 TCP，生成 `T_world_tcp` 与序列，用 `grasp_run.py` 完成第一次抓放。**第一次抓放用木块**。

**验收**：独立点物理偏差达标 + 木块首次抓取成功。

### 阶段二：连续稳定（D9–D16，里程碑 D14 达标）

- **D9–D11 动作序列**：调预抓高度、下降速度、夹持开度；木块试 yaw 对齐；空行程速度提到实测安全值。
- **D12–D14 连续测试**：木块固定点 10 次 + 随机点 ≥30 次，逐次写进 CSV。
- **D15–D16 调参**：按失败占比最高的那一类改，改完再测 30 次对比。

**验收**：木块固定点重复性达标，随机点 ≥90%，失败原因可分类归因。

### 阶段三：换目标与交付（D17–D21）

木块达标后切到玩偶，只调阈值与夹持参数，重跑阶段二的测试流程；同时归档交付材料。

---

## 九、技术选型

| 维度 | 方案 | 理由 |
| --- | --- | --- |
| 通信 | libiiwa + SmartServo，PC 端 12225 | 已实测跑通，状态回传可靠 |
| 运动 | LIN 为主，PTP 转移段按需引入 | 直线轨迹可预测、到位判定可靠；PTP 需重新验证路径 |
| 感知 | RANSAC 去平面 + 空桌背景差分，ROI 动态生成，Z 取局部中值 | 单目标固定相机，几何条件足够；不引入神经网络 |
| 抓取点 | 距离变换 + 形态学 + 局部深度方差评分 | 可解释、可调参，失败时能定位是哪个约束没满足 |
| 抓取候选（毛绒阶段） | GraspGen 6-DoF（NVIDIA，云端 GPU ZMQ 服务；本仓库只做候选转换与过滤） | 官方开源权重、多候选可排序；与规则几何互补但不替换，木块阶段不启用；上游源码为 NVIDIA License，见 `docs/graspgen.md` |
| 夹持 | 以太网夹爪，开度可回读；按目标硬度选开度 | 协议支持任意 0–100，改第 9 字节即可 |
| 标定 | Eye-to-Hand，20–30 组多样位姿，独立点复核；工具 TCP 单独标定 | 手外固定相机外参稳定；TCP 未标定会造成系统性偏差 |
| 架构 | 执行层三个已验证脚本不动 + 感知/位姿/序列/台账四层新增 | 已验证的部分不加复杂度，只补缺口 |
| 鲁棒性 | 复用现有状态机，六分类失败日志自动记录 | 状态码与开度回读可程序化获取 |

---

## 十、风险与应对

1. **工具 TCP 已实测（12-15 四点法），但只标了位置**。`/Tcp1` 与 `Gripper (Root)` 重合时 TCP 在法兰中心；接触点实测在 Tcp1 系 `p=(-0.576, 2.999, 200.449) mm`（残差 RMS 2.85 mm、留一法最大漂移 8.4 mm），已填入 `examples/demo_config.json` 的 `T_grasp_tcp`。绕 Z 的安装角四点法测不出，由 `yaw_deg` 吸收，首通前须目视确认两指方向；该偏移只填 PC 配置，柜内工具数据保持为 0，否则重复补偿一个杆长。
2. **上位机 IP 会变**。libiiwa 是反向连接：上位机 bind 端口等机器人回连，所以 IP 一变就有三处要同步，漏一个就收不到回连——控制柜 Java 工程的 `controller_ip`、`read_iiwa.py` 的 `--ip`、`move_z_close_libiiwa.py` 里硬编码的 `PC_IP`（这个脚本没有 `--ip` 参数，换了机器要改那一行）。`grasp_run.py` 用 `--ip` 覆盖，不用改文件。
3. **SmartServo 授权与端口**。现场跑过的是 `PcControl`（30006），libiiwa 需要 `LibIiwa`（12225），两者不是一回事。日志出现过 `PC request: request_incomplete`，协议健壮性要盯。
4. **部署依赖**。`libiiwa.py` 不在联调包内，需从上游 commit `a17a49114cbbbc1a794d66eaccd6e41586c75441` 取；Java 6 构建需 4 处显式类型转换；`processDataContainer` 合入 `RoboticsAPI.data.xml`。
5. **节拍**。5 mm/s 下 50 mm 要走 10 秒，30 次连续抓取仅空行程就 10 分钟。空行程速度必须实测后提高，下降段保持低速。
6. **夹持粒度**。示例只有 0%/100% 两档，木块可能 0% 就够，玩偶多半要中间开度；协议支持任意值，代码已支持。
7. **深度缺失**。先看 `roi_invalid_depth_ratio`，再决定是否要中值滤波、空洞填补或 RGB 掩膜兜底。可靠 Z 缺失时应拒抓该候选。
8. **手眼退化**。只平移会让 AX=XB 退化；位姿需覆盖至少 3 个不平行旋转轴，单轴转 20–30°，20–30 组多样位姿优于 30 组近重复姿态。
9. **木块斜放打滑**。夹爪没有自动对齐朝向，`yaw_deg` 目前手填。木块长宽比大时这个误差直接变成滑脱，务必先手动量角。
10. **内参直接使用出厂值（12-15 决定）**。`examples/camera_fm851_e2.json` 里的 `1280×960` 内参来自 SDK 出厂读数，没有棋盘格自标核对；畸变系数未读出、按 0 处理。手眼与感知必须锁死 `1280×960`；若彩色图与深度图未配准，棋盘格位姿要改用彩色内参。外参精度最终由 `grasp.calibration` 的独立点误差验收兜底。

---

## 十一、交付物

| 交付物 | 产出时点 | 归档 |
| --- | --- | --- |
| 工具 TCP 标定记录 | D1–D2 | D17 |
| 相机内参 + 手眼标定报告（残差表、独立点误差） | D3–D5 | D17 |
| 抓取点检测代码 + 参数说明 | D6–D8 | D17 |
| 连续抓取日志 CSV（目标、实到、开度、失败类别） | D12–D16 | D18 |
| 可执行代码仓库（含 README 与运行说明） | 持续 | D19 |
| 实机抓取视频 + PPT 与经验总结 | D18–D20 | D21 |

## 十二、待确认参数

| # | 问题 | 未确认时的默认 |
| --- | --- | --- |
| 1 | 联调包的 iiwa 14 R820 是否就是本项目机器人 | 按是处理，现场核对铭牌 |
| 2 | 工具 TCP 是否已另行标定 | 12-15 四点法已实测并填入 `T_grasp_tcp`；绕 Z 安装角由 `tool_abc_rad` 现场确认 |
| 3 | 木块尺寸与材质（浅色亚光为宜） | 按 50 mm 立方、浅色处理 |
| 4 | 玩偶尺寸、颜色、重量 | 按 200 mm / 300 g、浅色处理 |
| 5 | SmartServo 授权是否到位 | 按已授权处理（联调已跑通） |
| 6 | 评分细则原文 | 按「链路完整 + 误差可归因」优先 |

## 十三、安全边界

全程 T1 / 低倍率验证；PTP 路径首次运行前先空跑预览；所有运动脚本保留 RUN 二次确认与 `command_stop()`；修改 `SafetyConfiguration.sconf` 前先备份；首次抓放手扶保护，夹持力从小往大试。

仓库里没有任何连接过真实机器人的参数，也没有写死任何上位机 IP。速度、TCP、外参一律现场确认，别把示例数字当实测值用。

---

## 协作

分工按采集/标定、感知、执行、测试记录四项开 Issue。PR 附复现命令，并注明证据是合成、现场回放还是实机。
