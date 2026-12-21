# RobotVison 交接包（组内参考资料）

本目录是组员交接的 `RobotVison_Team_SetupFix.zip`（压缩包日期 2026-12-15）中**手眼标定与位姿窗口源码/配置**的快照，经组内确认可公开到本仓库，仅作参考与后续适配来源。

## 来源与范围

- 包名：`RobotVison_Team_SetupFix.zip`
- 已收录（39 个文件，约 213 KB）：
  - `HandEyeCalibration/`：独立 Eye-to-Hand 标定窗口（棋盘格 PnP + OpenCV PARK）
  - `Scripts/`：位姿窗口、神经分割、GraspNet 调用入口、规则表面点几何与说明文档
  - `Config/`：出厂内参基线（`T_world_camera` / `T_grasp_tcp` / `place_mm` 均为 `null`）与深度尺度记录
  - `Setup/`、根目录 `.cmd` 与 `README_FIRST.md`
- 未收录：
  - `Software/GraspNet/`（约 18 MB，上游 `graspnet-baseline` + `graspnetAPI` 源码与示例）
  - `Models/`（约 4 MB，含第三方镜像转换的 `checkpoint-rs-mirror.safetensors` 权重）
  - `Results/`、`Sessions/`（包内本就没有实测结果）

## 边界与注意事项

- 本目录**不接入** `pipeline.py` 主链路；其窗口/脚本依赖独立的 Python 3.13（相机侧）与 3.10（模型侧）环境及图漾 SDK wheel，不得装入本仓库的 `.venv`（Python 3.12 锁版本）。
- 包内没有 `LICENSE` 文件；GraspNet 上游源码与第三方镜像权重未随本快照再分发。使用前请自行核对上游许可证与权重来源（详见 `Scripts/readme/GRASPNET_README.txt`）。
- 所有 GraspNet 输出带 `executable=false`；`Config/experiment_baseline.json` 中 `T_world_camera` / `T_grasp_tcp` / `place_mm` 均为 `null`，不构成实测标定结果。
- 源码中保留的原工作站路径（如 `/home/cheng/...`、`D:\RobotVison`）仅作追溯。

## 已移植到主链路的部分

- `perception/surface.py`：按 `Scripts/plush_geometry.py` 的规则几何思路重写为毫米制、适配本仓库 `[fx, fy, cx, cy]` 内参的模块（掩膜内 PCA 闭合轴 yaw、投影宽度与可信度），接入 `perception/plush.py` 的候选输出。
- 神经分割与 GraspNet 仍保持外部工具定位，不进主链路；毛绒阶段的 6-DoF 抓取候选来源已改用 GraspGen（见 `docs/graspgen.md` 与 `grasp/graspgen.py`），其上游源码与权重均未收入本仓库。木块阶段仍以规则几何 + `perception/surface.py` 为唯一路径。
