# 相机帧 → 可回放 record（2026-12-14 补充件）

> 这份是专题记录，不是日报。日报见 `reports/2026-12-14.md`（七段结构保持不动）。

## 为什么加这一层

SDK 落盘的是 `depth_raw`(uint16) + `metadata_json`，`pipeline.py --record` 要的是
`background_mm` / `current_mm` 两个同形数组加一份 JSON。中间差三件事：单位、无效值、
**裁 ROI 之后主点必须跟着平移**。前两件错了会立刻报错，第三件不会——主点漏平移，回放
照跑，只是整幅点云绕错了光轴，人看到的现象是"手眼标定不准"，于是回去重标一遍，问题还在。

## 做了什么

| 文件 | 内容 |
| --- | --- |
| `perception/record.py` | `load_depth` / `scale_to_mm` / `crop_window` / `intrinsics_for` / `depth_summary` / `build_record`，另有 CLI |
| `tests/test_record.py` | 14 项：裁剪窗口、越界拒绝、**主点按裁剪偏移平移**、单位来源与覆盖、缺单位拒绝、深度分布统计、端到端"建 record → `replay` 出 candidate"、形状不符拒绝、两台相机混帧拒绝 |

**行为约束**（都写成拒绝，不写成兜底）：

- ROI 越界直接抛错，不静默截断——裁剪边界错了没人看得出来。
- 缺 `depth_scale_mm` 直接抛错，不默认 1.0——单位错 k 倍时全链路坐标等比缩放，症状伪装成"算法坏了"。
- 背景帧与当前帧形状不一致、或 `serial` 不是同一台相机，拒绝拼 record。
- `depth_summary()` 先回答一个更基本的问题：**画面里到底有没有工作台**（有效占比、最近距离、近于 1200 mm 的像素占比、8×12 块状中值）。

## 用法

```powershell
# 只看画面里有没有桌面
.venv\Scripts\python -m perception.record --background <空桌.npz> --current <当前帧.npz> --summary

# 建 record 并立刻回放
.venv\Scripts\python -m perception.record --background <空桌.npz> --current <当前帧.npz> ^
    --roi 320 240 640 480 --out records\block-001 --frame-id block-001 --replay

# 或者走既有入口（record JSON 与 pipeline 兼容）
.venv\Scripts\python pipeline.py --record records\block-001\block-001.json
```

## 证据（现场回放，来源 = 12-14 12:09/12:13 两台 npz）

原始帧：`FM851-E2_depth_20261214_120951.npz` + `FM851-E2_backgrounddepth_20261214_121340.npz`，
`1280×960`，`depth_scale_mm=1.0`，出厂内参 `fx=fy=1101.37, cx=640.51, cy=485.00`。

| 命令 | 结果 |
| --- | --- |
| `-m unittest tests.test_record -v` | `Ran 14 tests`，`OK` |
| `-m unittest discover -s tests` | `Ran 196 tests`，`OK`（182 → 196） |
| `-m perception.record … --summary --replay` | 有效 59.1%，最近 **696 mm**、中值 2357 mm、最远 7995 mm，近于 1200 mm 占 16.1%；回放 `{"status": "reject", "reason": "table_fit"}` |
| `pipeline.py --record fm851-1214.json` | 同一个结论：`reject / table_fit`，`grasp.reason = no_candidate` |
| 9 个 ROI 穷举（四角 640×480、中心、三条 1280×320、近景竖条） | **全部 `table_fit`** |
| 平面容差扫描（全画面，200 次 RANSAC/档） | `tol=3 mm → 最大内点率 16.5%`；`8 mm → 29.4%`；`20 mm → 37.5%`；`50 mm → 39.2%`；**每一档都低于 `table_plane` 要求的 60%** |

**结论（可以当判据用）：** `table_fit` 不是阈值没整定。容差放到 50 mm 仍凑不出 60% 的
平面内点，说明这一帧里**没有占主导的平面**——相机当前朝向是平视/斜视整个房间
（深度从 0.7 m 连续铺到 8 m），不是俯视一张桌面。**此时调 `plane_tol_mm` 只会把墙当桌面。**

**证据等级：现场回放**（真实相机帧 + 真实出厂内参，全部离线计算）。不涉及机器人，
所以不含任何抓取成功率、独立点误差或节拍数字。

## 边界与未做

- `thresholds` 仍用 README 示例值，**未按本场景整定**；JSON 里带 `_thresholds_note` 明示。
- 不做自动 ROI 选择。`--summary` 只给分布，ROI 由人给——自动挑一个框再报"命中"，等于把
  选框的责任藏进代码里。
- 不做分辨率缩放（1280→640 要连 `fx, fy` 一起缩），需要时再单独加，免得和主点平移混在一起。
- 未接相机、未重采帧：这两件都必须在真机做。
