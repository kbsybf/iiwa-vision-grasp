# GraspGen 接入说明（6-DoF 抓取候选）

> 状态：**离线适配已写**（`grasp/graspgen.py` + `tests/test_graspgen.py`），**未在真实模型输出与真机上验证**。
> 木块阶段不启用，仍是规则几何 + `perception/surface.py`；毛绒阶段作为 6-DoF 候选来源评估。

## 1. 上游与边界

- 上游仓库：https://github.com/NVlabs/GraspGen ，本仓库按其 `commit 2dd8852e1be60f5f9d277fafcc621835cdf59110`（2026-06-21）的约定对接；**未把上游源码与权重拷进本仓库**。
- 许可证：上游源码为 `NVIDIA License`（不是 Apache/MIT）；模型权重在 Hugging Face `adithyamurali/GraspGenModels`。引用/再分发前按上游 `LICENSE`、`LICENSE_ASSETS.md` 与权重页条款核对。
- 上游 ZMQ 服务只支持三种夹爪定义：`franka_panda`、`robotiq_2f_140`、`single_suction_cup_30mm`。本项目的以太网夹爪不在其中；要么先用 `robotiq_2f_140` 代理（`depth=0.195 m`、`width=0.136 m`），要么按上游 `docs/GRIPPER_DESCRIPTION.md` 准备 URDF + YAML + py 三件套重新训练（或看 GraspGen-X）。**代理夹爪的偏差必须用独立点误差与 30 次试次验收，不能拿候选分数当精度证据。**

## 2. 数据流与坐标约定

- 点云在**本地生成**（Depth 光学系，与 `pipeline.py` 同一套 `camera_mm`），以**米**发送；只放目标（掩膜内）点。
- 坐标链：

```
P (GraspGen 4x4，相机系，米；夹爪 base link，+Z 接近，+X 闭合，base→指尖 = depth)
    │  @ translate(0, 0, depth_mm) @ Rz(-90° + yaw_offset_deg)
    ▼
T_camera_grasp（本仓库抓取系：原点在指尖，+Z 接近，Y 为两指张开方向）
    │  @ world_camera_matrix(T_world_camera, T_texture_depth)   # Depth→World 有效矩阵
    │  @ T_grasp_tcp（实测）
    ▼
T_world_tcp → grasp.sequence.plan
```

- 坐标约定（与 `pipeline.py` / `examples/demo_config.json` 一致）：
  - 配置里的 `T_world_camera` 是 **Texture 系**（手眼标定板图像）解出的 Texture→World 外参，不是已经折好的 Depth→World。
  - `T_texture_depth` 是出厂 Texture→Depth（`p_depth = T_texture_depth @ p_texture`）；代码把它折入为 `T_world_camera @ inv(T_texture_depth)`，把 Depth 点云对齐到 Texture 后再变 World。
  - **不要把已经折好的 Depth→World 填进 `T_world_camera` 又保留 `T_texture_depth`**：基线逆变换会被乘两次，本机出厂基线下 0.65 m 处偏约 55 mm、1.25 m 处偏约 85 mm。只有手眼本身在 Depth 系求解且配置不提供 `T_texture_depth` 时，才直接填 Depth→World 矩阵。
- 两个必踩的坑：
  1. **不要照抄上游 `client-server/graspgen_client.py` 里的 `xyz -= xyz.mean(axis=0)`**：它把点云平移到质心再发，返回的候选也就在质心系；服务端内部自己会中心化并在输出时加回均值。我们直接发相机系原始点云（米），返回的候选就在同一相机系。
  2. 上游按**米**训练（夹爪 width/depth 都是米）；发毫米会让模型看到的物体放大 1000 倍。
- 导出 JSON（`--input`）字段：

| 字段 | 约束 | 说明 |
| --- | --- | --- |
| `source` | 必须 `"graspgen"` | 防止把 GraspNet / 其它来源误送入口 |
| `frame` | 必须 `"camera_depth_optical"` | Depth 光学系，与 pipeline 点云一致 |
| `unit` | 必须 `"m"` | 上游单位；本仓库内部换算 mm |
| `gripper.name` | 非空字符串 | 服务端夹爪名 |
| `gripper.depth_m` | > 0，米 | 训练所用夹爪 YAML 的 `depth`（base→指尖）；必须与服务端同源 |
| `gripper.max_opening_m` | 可选，> 0 | 夹爪 YAML 的 `width`；本模块只透传，ZMQ 响应不含逐候选宽度 |
| `grasps` | 非空列表，每项 4×4 刚体矩阵，米 | `GraspGenClient.infer` 返回的 `grasps` 直接 `tolist()` |
| `confidences` | 与 `grasps` 等长，[0, 1] | 判别器分数，只用于排序与阈值 |

导出脚本示例（在云端或任一装有 `pyzmq`、`msgpack`、`msgpack-numpy` 的独立环境跑，**不要装进本仓库 `.venv`**）：

```python
import json
from grasp_gen.serving.zmq_client import GraspGenClient

# points_m: (N, 3) float32，Depth 光学系 + 米，只放目标（掩膜内）点
with GraspGenClient(host="127.0.0.1", port=5556) as client:
    grasps, confidences = client.infer(points_m, num_grasps=200, topk_num_grasps=50)
    meta = client.server_metadata
json.dump({
    "source": "graspgen", "frame": "camera_depth_optical", "unit": "m",
    "gripper": {"name": meta["gripper_name"], "depth_m": 0.195, "max_opening_m": 0.136},
    "grasps": grasps.tolist(), "confidences": confidences.tolist(),
}, open("graspgen_result.json", "w"))
```

`depth_m` / `max_opening_m` 以训练所用夹爪定义为准：上游 `config/grippers/robotiq_2f_140.yaml` 为 0.195 / 0.136，`franka_panda.yaml` 为 0.10527314 / 0.10537486；换自定义夹爪时换成自己的实测值。

## 3. 本仓库怎么用（离线）

```bash
cd D:/iiwa-vision-grasp
.venv/Scripts/python -m grasp.graspgen --demo --with-plan
.venv/Scripts/python -m grasp.graspgen --input graspgen_result.json --config examples/demo_config.json --with-plan
```

- 闸门与 `pipeline.py` 同口径：缺 `T_world_camera` → `blocked/no_extrinsics`；缺 `T_grasp_tcp` → `blocked/tcp_uncalibrated`；候选全被滤掉 → `reject/filtered_out`。**不猜外参或 TCP。**
- 过滤：`--min-confidence`（默认 0.5）、`--max-tilt-deg`（默认 15°，接近轴与 World −Z 的夹角）、`--max-candidates`（默认 20）；`--yaw-offset-deg` 吸收工具绕 Z 的安装偏角（与 `yaw_deg` 的固定偏角同义）。
- 警告：`T_grasp_tcp` 平移接近 0（疑似仍是法兰中心）；`gripper.depth_m` 与实测接触点距离差 > 10 mm（差多少接触点就整体偏多少）。
- 候选字段：`T_world_grasp`、`T_world_tcp`、`xyz_mm`、`xyz_m`、`abc_rad`、`grasp_index`、`confidence`、`tilt_deg`；`--with-plan` 用最高分候选接 `grasp.sequence.plan`。
- `examples/demo_config.json` 的 `T_world_camera` 仍是 provisional（validation=0），拿它转换真实候选只用于调试，不是验收。

## 4. 云端 GPU 部署与第一阶段竖直验证（端到端）

为避免在本地 Windows `.venv` 混装 `pyzmq`/`msgpack`/`torch`，仓库提供了两段式桥接：
- **云端机器**跑 `tools/graspgen_cloud_proxy.py`（把同机 `graspgen_server.py` 的 ZMQ 服务包成仅监听 `127.0.0.1:5557` 的 JSON HTTP 接口）；
- **本地上位机**通过 SSH 隧道转发 `5557`，直接用现有 `.venv` 跑 `tools/graspgen_bridge.py`（零新增依赖），自动完成「目标前景点云提取（米、无质心平移）→ 云端推理 → 竖直顶抓投影 + A7 对齐 → 输出可直接喂 `grasp_run.py --align-a7` 的 JSON」。

1. **云端 GPU 机器**：clone GraspGen 并安装（PyTorch + `pointnet2_ops`），下载 Hugging Face `GraspGenModels` 权重；将本仓库 `tools/graspgen_cloud_proxy.py` 拷到云端，在两个终端启动：

   ```bash
   # 终端 1：上游 ZMQ 服务
   python client-server/graspgen_server.py \
       --gripper_config /path/to/GraspGenModels/checkpoints/graspgen_robotiq_2f_140.yml --port 5556

   # 终端 2：轻量 HTTP 代理（仅绑定本机回环）
   python graspgen_cloud_proxy.py --zmq-port 5556 --http-port 5557
   ```

2. **本地 Windows 上位机建 SSH 隧道**（并可用 `/health` 自检）：

   ```powershell
   ssh -N -L 5557:127.0.0.1:5557 <user>@<cloud-host>
   ```

3. **本地一键端到端推理与规划（第一阶段竖直顶抓）**：

   ```powershell
   # 先用真实帧做离线 --mode mock 链路自检（无需云端）
   .venv\Scripts\python.exe tools\graspgen_bridge.py `
       --record captures\run02\record.json --mode mock `
       --out captures\run02\target_graspgen_mock.json

   # 接云端 GPU 实跑（先采好最新帧 record.json）
   .venv\Scripts\python.exe tools\graspgen_bridge.py `
       --record captures\run02\record.json --mode http --url http://127.0.0.1:5557 `
       --save-raw captures\run02\graspgen_raw.json `
       --out captures\run02\target_graspgen.json

   # 离线或真机预览（不加 --execute 绝不动臂）
   .venv\Scripts\python.exe Code\robot\libiiwa\grasp_run.py `
       --target captures\run02\target_graspgen.json --align-a7
   ```

- 第一阶段 `to_vertical_executable`（对应 `python -m grasp.graspgen --executable`）会保留 GraspGen 在 World 系预测的指尖接触点 `tip_mm`，过滤低置信度、`raw_tilt_deg > 15°`、`tip_z < 5 mm`（防撞桌）和超出 A7 限位的候选，把闭合轴投影到 World XY 并按 180° 并行夹爪对称性复用实机已验证的 `tool_abc_rad` + `--align-a7` 链路。
- 若实测发现 GraspGen 闭合轴与实机夹爪存在固定安装偏角，可通过 `--yaw-offset-deg` 显式标定补偿。

## 5. 没做 / 仍需真机与实测

- 未做逐候选宽度过滤、桌面间隙/手指碰撞/可达性检查、场景点云碰撞（上游 ZMQ `infer` 只返回位姿与分数）。
- 未接真实模型与相机；`--demo` 是合成候选。上游模型在 FR3/Robotiq 分布上训练，换到 iiwa + 以太网夹爪 + 单外置相机属域偏移，**真机零样本效果未知**。
- 未进入 `pipeline.py` 默认路径，未计入 30 s 节拍；ZMQ 往返与预处理耗时需实测。
- 仍需真机：`T_world_camera` 冻结、`T_grasp_tcp` 绕 Z 安装角目视确认、夹爪实测开口/指尖几何、独立点误差 <20 mm（最大 <25 mm）、木块 10/10 与随机 ≥27/30、目标损坏 0。
- 神经分割（SAM3 等）与 Fast-RUA 联动不在本模块范围；原 `RobotVison/` 里的 GraspNet 仅作历史参考，不再作为候选来源。

## 6. 回滚

本模块独立，**不改变 `pipeline.py --demo` 行为**。回滚直接 revert 对应提交（或删 `grasp/graspgen.py`、`tests/test_graspgen.py`、`docs/graspgen.md` 并去掉 README 引用）。上游源码与权重从未拷入仓库，无需清理。
