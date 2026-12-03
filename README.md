# KUKA iiwa 单玩偶视觉抓取

固定图漾 FM811-E2 看桌面上的单个毛绒玩偶（坐、躺或侧翻），LBR iiwa 14 R820 从上方抓起，移到固定放置位。

当前状态：**执行层实机跑通，感知层离线可跑，两者的接口已接上，但手眼外参与工具 TCP 仍是空档**——没有这两个实测值，流水线不出机器人目标，也不会拿默认数字去跑实机。

## 三层现状

| 层 | 入口 | 状态 |
| --- | --- | --- |
| 执行 | `Code/robot/libiiwa/read_iiwa.py`、`gripper.py`、`move_z_close_libiiwa.py` | 实机跑通：状态读取、World Z ±50 mm（5 mm/s）、夹爪端点开合、RUN 确认、到位轮询、异常停机。原包脚本，本次未改 |
| 执行 | `Code/robot/libiiwa/grasp_run.py` | 新增。消费流水线 JSON 逐段下发，复用同一套状态检查；支持夹爪中间开度。未接实机 |
| 感知 | `perception/plush.py` | 空桌平面拟合、深度差分、区域清理、距边界与局部深度波动评分、ROI 空洞率。合成帧回放通过 |
| 位姿 | `grasp/pose.py` | 表面点 + 接近方向 + 实测 TCP → `T_world_tcp`、`xyz_m`、`abc_rad`。缺外参或 TCP 时明确阻断 |
| 序列 | `grasp/sequence.py` | 预抓 / 下降 / 合爪 / 抬升 / 转移 / 开爪，含节拍估算与参数越界提示 |
| 记录 | `app/attempts.py` | 六分类失败日志 CSV 与按组成功率统计（固定 10/10、随机 ≥27/30） |
| 标定 | `grasp/calibration.py` | 独立物理点毫米误差、20/25 mm 判定、重投影残差汇总 |

## 目录

```
app/          pipeline.py 离线入口   attempts.py 试次日志与统计
perception/   plush.py 单目标深度候选
grasp/        pose.py 位姿合成  sequence.py 动作序列  calibration.py 误差评估
Code/robot/libiiwa/   联调包原样 + grasp_run.py
docs/         interfaces.md 记录格式、坐标与位姿链、日志口径
examples/     demo_config.json 需填实测值的配置骨架
tests/        夹爪/位姿/序列/日志/标定
```

## 离线快速开始

Windows Python 3.12 + 独立虚拟环境：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-offline.txt
.\.venv\Scripts\python -m app.pipeline --demo
.\.venv\Scripts\python -m app.pipeline --demo --config examples/demo_config.json
.\.venv\Scripts\python -m grasp.calibration --demo
.\.venv\Scripts\python -m unittest discover -s tests
```

`--demo` 得到 `status=candidate`、`source=synthetic`、相机系 Z 650 mm，并按检查点报告 `grasp.blocked`（`no_extrinsics` 或 `tcp_uncalibrated`）。`examples/demo_config.json` 里三处 `null` 换成实测值后才会产出 `T_world_tcp` 与完整序列。真实数据用 `--record 记录.json` 回放。

详细字段见 [接口、坐标与记录格式](docs/interfaces.md)。

## 位姿链

```
T_world_tcp = T_world_grasp @ translate(0, 0, grasp_depth_mm) @ T_grasp_tcp
xyz_m = T_world_tcp[:3,3]/1000        abc_rad = euler_zyx(T_world_tcp[:3,:3])
```

`T_grasp_tcp` 必须实测。工具数据停在法兰（`/Tcp1` 与 `Gripper (Root)` 重合）时漏掉它，目标就差一个夹爪长度，50–100 mm，远超 20 mm 指标。工具 TCP 没标定之前，流水线拒绝出目标——这是设计意图，不要绕过。

## 动作序列

预抓点（表面点上方 80–150 mm）→ 低速垂降 → 合爪（开度回读）→ 抬升 → 转移到放置位 → 开爪。每一步都走 `require_accepted()` 查控制柜应答、`checked_state()` 查错误码、`near_pose()` 判到位，异常一律 `command_stop()`。

节拍提醒：`estimated_s` 不含到预抓点的空行程。100 mm 预抓高度按 5 mm/s 下降，单段就 20 s，加上抬升与转移已经越过 30 s 目标。下降速度必须先实测再定，空行程可提高，下降段保持低速。

## 验收口径

独立物理点三维误差均值 **<20 mm**、最大 **<25 mm**（`grasp.calibration` 判定）；固定点 **10/10**、随机摆位 **≥27/30**、每次成功须放到位（`app.attempts.summarize` 判定）；循环 **≤30 s**；损坏 **0 次**；通信 **100/100**（需记录发送与回执，现有脚本不提供跨指令 ID 对账）。固定组与随机组分开统计，不合并。

每个摆位独立编号，首次与重试后成功率分别记录，拒抓也计入总试次。失败按感知、标定定位、运动、夹持、掉落放置、通信六类归因；改算法前先用同一批留出摆位比较，再上机复核。

## 团队节点

| 节点 | 内容 |
| --- | --- |
| D1–D2 | 核对型号与 Sunrise 工程、网络、SmartServo 授权、工具负载与 TCP；记录 World 与基座关系；相机小组带回空桌与坐/躺/侧翻各一组同分辨率深度帧 |
| D3–D5 | 绕多条不平行轴采 20–30 组配对位姿，求内参与手外外参；留原始样本、逐组残差与剔除原因；独立物理点验证 <20 mm |
| D6–D8 | 回放定候选，再核 TCP、夹爪朝向、接触深度、净空、路径与放置位；D8 目标是有记录的第一次抓放 |
| D9–D14 | 逐段验证六步序列；固定点 10 次、随机 30 次，两组分别统计；D14 为阶段交付 |
| D15–D21 | 按占比最高的失败类型只改一项，再测 30 次对照；归档代码、参数、标定报告、视频与总结 |

## 任务边界

单目标、桌面平面内任意位置、姿态随机、从上往下抓、固定放置位。不做多目标分拣、堆叠遮挡、移动目标跟踪、多相机融合。视觉只输出一个可抓的 3D 点加固定接近方向（5DoF），不求完整 6D 位姿——玩偶柔软易变形，没有稳定的 6D 真值可验证。

## 现场前置

开始第一段实机运动之前，这几项必须落地：零点/位置与转矩传感器参照已消除 Safety 报错；SmartServo 授权到位且跑的是 `LibIiwa`（12225），不是 `PcControl`（30006）；相机与 `192.168.1.x` 同网段；工具 TCP 已按 KUKA 流程测完并写入工具数据；桌面空桌基准图已采。

全程 T1 / 低倍率验证，首次抓放手扶保护，夹持力从小到大。PTP 路径首次运行前先空跑预览。改 `SafetyConfiguration.sconf` 前先备份。仓库里没有任何连接过真实机器人的参数，速度、TCP、外参一律现场确认。

分工按采集/标定、感知、执行、测试记录四项开 Issue。PR 附复现命令，并注明证据是合成、现场回放还是实机。
