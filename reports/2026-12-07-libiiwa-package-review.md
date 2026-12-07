# 联调包 `kuka-iiwa-libiiwa-control` 代码审查

审查对象：`kuka-iiwa-libiiwa-control-7b1efaf.zip`（3.6 MB，13 个条目，提交 `7b1efaf`）
审查日期：2026-12-07
证据等级：**源码阅读 + 静态比对**，无实机运行

---

## 一句话结论

**这个包里没有 libiiwa 库，也不需要 wheel。** libiiwa 是一个单独的 `.py` 文件，按 README 从上游提交 `a17a491` 取来放进 `Code/robot/libiiwa/` 即可。此前"找 libiiwa wheel"的判断作废。

---

## 包的实际构成

| 文件 | 大小 | 作用 |
| --- | --- | --- |
| `README.md` | 7918 B | 部署步骤、smartPAD 操作、视觉接入公式、实机记录 |
| `Code/robot/libiiwa/read_iiwa.py` | 806 B | 读一次状态：七轴角、法兰 XYZ、法兰姿态 |
| `Code/robot/libiiwa/move_z_close_libiiwa.py` | 5323 B | World ±Z 移 50 mm，到位后夹爪动作 |
| `Code/robot/libiiwa/gripper.py` | 3366 B | 夹爪 14 字节 TCP 协议，开/合/读开度 |
| `Code/robot/libiiwa/requirements.txt` | 30 B | `numpy==1.26.4`、`scipy==1.13.1` |
| `图片—README/*.png` | 2 张 | smartPAD 应用栏位置、绿色启动键位置 |

**没有** `libiiwa.py`、没有 `setup.py`/`pyproject.toml`、没有 `.whl`、没有柜侧 Java 源码。

---

## 与仓库的差异

四个源文件与 `D:/iiwa-vision-grasp/Code/robot/libiiwa/` 下同名文件 **逐字节完全相同**，说明本仓库该目录直接来自此包。

仓库多出 `grasp_run.py`（11436 B），是本项目自写的序列执行器；它 `import` 了 `libiiwa` 的 5 个符号和 `move_z_close_libiiwa` 的 4 个符号（`PC_IP`、`PC_PORT`、`checked_state`、`near_pose`、`require_accepted`），与后者强耦合。

仓库缺 `libiiwa.py` —— 这是 `grasp_run.py` 无法导入的唯一原因。

---

## 五个关键发现

### 1. libiiwa 是单文件，不是包

README 部署第 1 条：从上游 `Toni-SM/libiiwa` 提交 `a17a49114cbbbc1a794d66eaccd6e41586c75441` 取 `libiiwa/libiiwa.py`，放进 `Code/robot/libiiwa/`。

因此 `requirements.txt` 里没有它、`pip index versions libiiwa` 报"无匹配分发"都是正常的。它靠同目录导入生效，不走 pip。

**推论**：不存在"libiiwa wheel 找不到"这个问题；需要的是一个单文件。

**取件元数据（2026-12-07 经 GitHub API 实测，非估计）**：

| 项 | 值 |
| --- | --- |
| 路径 | `libiiwa/libiiwa.py` |
| 大小 | **76,258 字节**（约 74 KB，约 1500 行）。此前本报告写的"14 KB 量级"是错的，按那个数字核对会误判拿错文件 |
| git blob sha | `36d17a02a26860c29f4e2d3ce2503d58c8171b0b` |
| 版本 | `__version__ = '0.1.1-beta'`、`API_VERSION = "0.3.1-beta"` |
| 依赖 | `socket` `struct` `threading` `collections` `time` `enum` `numpy` `scipy.spatial.transform` |
| 静态检查 | 无 `eval` / `exec` / `subprocess` / `requests` / `urllib` |
| 许可证 | MIT，`Copyright (c) 2022 Toni-SM`（仓库根 `LICENSE`，1064 字节） |

直链：
`https://raw.githubusercontent.com/Toni-SM/libiiwa/a17a49114cbbbc1a794d66eaccd6e41586c75441/libiiwa/libiiwa.py`

**校验两步**：`git hash-object libiiwa.py` 应得 `36d17a02a26860c29f4e2d3ce2503d58c8171b0b`（这是 git blob sha，不是 sha256，别用 `sha256sum` 对）；`python -c "import libiiwa; print(libiiwa.API_VERSION)"` 应得 `0.3.1-beta`。

**取件后最容易漏的一步**：`API_VERSION` 必须与柜内 `LibIiwa.java` 的版本一致。上游仓库同时带 `java/` 目录（柜内应用的源码），核对版本用得上。版本不匹配的典型症状是柜子回的数据长度对不上、解析出垃圾位姿——这种故障查起来极其费时，不如取件时对一次。

### 2. 网段是 `192.168.1.x`，不是 `172.31.1.x`

| 端点 | 地址 | 出处 |
| --- | --- | --- |
| 上位机（PC，监听方） | `192.168.1.182` | `move_z_close_libiiwa.py:14` `PC_IP` |
| libiiwa 端口 | `12225` | 同上 `PC_PORT` |
| 夹爪 | `192.168.1.29:8888` | `gripper.py:8` `GRIPPER_ADDRESS` |
| 控制柜 | 未知（同网段） | README 未给 |

**这修正了此前的 `172.31.1.25/24` 方案**：静态 IP 应设为 `192.168.1.182/24`，否则 `PC_IP` 与网卡不匹配，柜子回连会失败。

`PC_IP` 是硬编码常量，不是配置项——换机器要改代码。

### 3. 截图里的应用是 `PcControl`（30006），不是 `LibIiwa`（12225）

两张截图日志均为：

```
[Info]    PcControl listening on TCP 30006; PC 192.168.1.182
[Info]    PC session code: 83200785
[Warning] PC request: request_incomplete
```

README 自己也说明"截图当时显示的是 `PcControl`"，只是拿它标应用栏位置。但这暴露一个事实：**该工位存在另一套端口不同的控制应用**。

**风险**：现场 Sunrise 工程里是否已导入 libiiwa 的 `java/src/application/` 三个文件？若没有，`LibIiwa` 应用不会出现在应用栏，`grasp_run.py` 将永远等不到回连。这是 B 阶段之前必须先确认的事。

截图另可读出：站点 `KUKA_Sunrise...SunriseProjekt...`、模式 `T1`、状态"移动已暂停"、机器人 `LBR_iiwa_14_R...`。

### 4. 工具数据 `/Tcp1` 与 `Gripper (Root)` 重合 —— 已确认

README 部署第 4 条原文：*"当前站点工具 `Gripper` 的默认运动坐标系 `/Tcp1` 与 `Gripper (Root)` 重合。移动脚本通过 `set_tool(0)` 选择 `Gripper` 并以 KUKA `World` 为参考。"*

**推论**：`T_grasp_tcp` 应填 `translate(0, 0, -L)` 形式，而不是单位阵；`pose.py` 的"平移接近 0"警告不会误报。此前留的"待确认①"由此关闭——走"控制器不动 + 配置填 -L"路线，无需改控制器工具数据。

`move_z_close_libiiwa.py:56` 的打印文案也自证：`"World 中 Gripper /Tcp1 的起点 XYZ [mm]"`。

### 5. 运动速度 5 mm/s，节拍预算严重超标

| 参数 | 值 | 出处 |
| --- | --- | --- |
| 直线速度 | `0.005 m/s` = 5 mm/s | `SPEED_M_S` |
| 位置容差 | 1 mm | `POSITION_TOLERANCE_M` |
| 姿态容差 | 0.5° | `ANGLE_TOLERANCE_DEG` |
| 轮询周期 | 0.15 s | `sleep(0.15)` |
| 单段超时 | 45 s | `deadline = monotonic() + 45` |

按 5 mm/s，仅"下降 100 mm + 抬升 100 mm"就需 40 s，已超 30 s 验收口径。这是演示用的保守速度，**不是抓取节拍可用的速度**。等外参和 TCP 就位后必须重估速度，否则 D 阶段节拍项必然不过。

---

## 依赖版本不一致

| 清单 | numpy | scipy |
| --- | --- | --- |
| 包内 `Code/robot/libiiwa/requirements.txt` | 1.26.4 | **1.13.1** |
| 仓库 `.venv` 实际 | 1.26.4 | **1.17.1** |
| `requirements-offline.txt` | 1.26.4 | 1.17.1 |

scipy 从 1.13 到 1.17，`Rotation.from_euler("ZYX", ...)`、`as_euler`、`inv() *` 行为一致，`move_z_close_libiiwa.py` 的用法不受影响。但两套清单并存说明离线锁定与联调包不是同一次导出的，后续若出现数值差异，先查这里。

---

## 柜侧 Java 补丁（源码可代做，部署不可代做）

README 第 2 条：Java 6 构建时 `LibIiwa.java` 读取 ProcessData 的四处 `getValue()` 需加显式类型转换——

- `verbose_info` → `(Boolean)`
- `verbose_warn` → `(Boolean)`
- `communication_double_precision` → `(Boolean)`
- `controller_port` → `(Integer)`

这属于"柜侧 Java 补丁的源码"，可以写；**导入 Sunrise 工程、同步 `RoboticsAPI.data.xml` 属于真机操作，不做**。

README 第 3 条另需：把上游 `processDataContainer` 合入站点原有 `RoboticsAPI.data.xml`，`controller_ip` 填上位机有线 IP，`tools` 填 `Gripper`。

---

## 对路线图的修正

| 原计划 | 修正后 |
| --- | --- |
| 静态 IP 设 `172.31.1.25/24` | 设 **`192.168.1.182/24`** |
| 找 `libiiwa` wheel 安装 | 取上游提交 `a17a491` 的 **`libiiwa.py`** 放入 `Code/robot/libiiwa/` |
| 确认柜侧 IP | 仍待确认；`PC_IP` 已定，柜侧地址未在包内出现 |
| 未列 | 新增：**确认 Sunrise 应用栏里有 `LibIiwa`**（截图只有 `PcControl`） |

---

## 待确认

1. 现场 Sunrise 工程是否已导入 libiiwa 的三个 Java 文件、`LibIiwa` 是否在应用栏（截图未见）。
2. 控制柜 IP（`192.168.1.x` 段的具体地址）。
3. `PcControl`（30006）与 `LibIiwa`（12225）是否共存，共存时是否抢占同一网口/端口。
4. 是否允许从 GitHub 上游取 `libiiwa.py`（供应链确认）。
5. 抓取阶段的目标速度（当前 5 mm/s 仅为演示值）。
