"""首个接触自检：连上柜子之后，先判断收到的数是不是"真的机器人状态"。

为什么需要它
------------
`libiiwa.py` 用 `recv(STATE_LENGTH * 8)` 一次最多收 304 字节，再按
`struct.unpack('!' + 'f' * 38, data)` 解析。单精度状态只有 38×4 = 152 字节。
如果柜内 LibIiwa 应用按**双精度**发（304 字节），PC 侧不会抛异常——它只是把
前 152 字节当成 19 个 float 用，剩下 19 个 float 落在缓冲区外。结果是"读到了
状态"，但数值是假的：常见形态是全零、1e-38 量级、或 3e38 量级。

这个错误在离线阶段完全看不见，但在现场很难靠肉眼分辨：`read_iiwa.py` 原本只把
`[ 0.  0.  0.]` 或 `[ 3.4e-38 ...]` 打印出来，人得自己判断"这像不像一个位姿"。
而 D1 之后的工具 TCP 打点、手眼标定、抓取序列，全部建立在"读到的位姿可信"上。

所以这里把判断做成函数：给定一帧 state，返回问题列表；空列表才算通过。
判据是标称限位与伸展范围，不涉及实测，证据等级为**合成**。

判据来源
--------
- 各轴限位：KUKA LBR iiwa 14 R820 标称值 A1±170°、A2±120°、A3±170°、
  A4±120°、A5±170°、A6±120°、A7±175°（标称值，未与现场机器人逐轴核对）。
- 最大伸展 820 mm；判据放宽到 1.00 m 作余量，避免安装在偏置底座上误报。
- 姿态 A/B/C 走线为弧度（libiiwa `command_cartesian_pose` 的 `degrees=False`
  默认值即如此），故 |A|、|B|、|C| 必须 ≤ π。
"""
import math

JOINT_LIMIT_DEG = (170.0, 120.0, 170.0, 120.0, 170.0, 120.0, 175.0)
REACH_M = 0.82
MAX_REACH_M = 1.00
MIN_REACH_M = 0.05
ORIENTATION_LIMIT_RAD = math.pi
# 位姿分量超过这个量级，只能是解析口径错了，不可能是真值
ABSURD = 1.0e3

FIELDS = ("joint_position", "cartesian_position", "cartesian_orientation")
LENGTHS = {"joint_position": 7, "cartesian_position": 3, "cartesian_orientation": 3}


def _values(state, key):
    """取字段并转成 float 列表；缺失或长度不对时抛 ValueError（由调用方归类）。"""
    raw = state.get(key)
    if raw is None:
        raise ValueError(f"缺少字段 {key}")
    values = [float(v) for v in raw]
    if len(values) != LENGTHS[key]:
        raise ValueError(f"{key} 长度应为 {LENGTHS[key]}，实际 {len(values)}")
    return values


def _structural(state):
    """解析层面的问题：这些一旦命中，数值检查没有意义。"""
    out = []
    try:
        values = {key: _values(state, key) for key in FIELDS}
    except (ValueError, TypeError) as error:
        return [f"状态结构异常：{error}"]

    flat = [v for key in FIELDS for v in values[key]]
    if not all(math.isfinite(v) for v in flat):
        out.append("状态含 NaN/Inf，柜子没有返回有效位姿")
        return out

    if all(v == 0.0 for v in flat):
        out.append("七轴角、法兰位置、姿态全为 0——柜子没有真的发数，"
                   "先查 LibIiwa 应用是否在运行、是否已 accept 回连")
        return out

    absurd = [v for v in flat if abs(v) > ABSURD]
    if absurd:
        out.append(f"位姿分量出现 {absurd[0]:.3e} 这一量级，只能是字节解析口径不对："
                   f"柜内 LibIiwa 应用与 PC 侧 double_precision 不一致"
                   f"（改 netcfg.DOUBLE_PRECISION，或本次运行加 --double）")
        return out
    return out


def _values_ok(state):
    out = []
    joints = _values(state, "joint_position")
    for index, (value, limit) in enumerate(zip(joints, JOINT_LIMIT_DEG), 1):
        if abs(math.degrees(value)) > limit + 1.0:  # 1° 容差，读数是 float32
            out.append(f"A{index} = {math.degrees(value):.1f}°，超出标称限位 ±{limit:g}°")

    position = _values(state, "cartesian_position")
    norm = math.sqrt(sum(v * v for v in position))
    if norm > MAX_REACH_M:
        out.append(f"法兰距基座 {norm:.3f} m，超出 iiwa 14 标称伸展 {REACH_M:g} m"
                   f"（判据上限 {MAX_REACH_M:g} m）——位置单位或解析口径可疑")
    elif norm < MIN_REACH_M:
        out.append(f"法兰距基座仅 {norm:.3f} m，小于 {MIN_REACH_M:g} m，不像是可工作的位姿")

    orientation = _values(state, "cartesian_orientation")
    for name, value in zip("ABC", orientation):
        if abs(value) > ORIENTATION_LIMIT_RAD + 0.01:
            out.append(f"{name} = {value:.3f}，绝对值超过 π——角度疑似以“度”上报，"
                       f"而 libiiwa 约定走线为弧度")
            break
    return out


def problems(state):
    """返回问题描述列表；空列表表示这一帧状态通过自检。"""
    return _structural(state) or _values_ok(state)


def describe(state):
    """把一帧状态整理成给人看的几行，单位标在行内。

    自检未通过时也要能打印——那时最需要看到原值，所以这里不抛异常。
    """
    try:
        joints = _values(state, "joint_position")
        position = _values(state, "cartesian_position")
        orientation = _values(state, "cartesian_orientation")
    except (ValueError, TypeError) as error:
        return [f"状态无法排版：{error}", f"原值：{dict(state)}"]
    norm = math.sqrt(sum(v * v for v in position))
    return ["Joints [deg]: " + " ".join(f"{math.degrees(v):8.2f}" for v in joints),
            "Flange XYZ [mm]: " + " ".join(f"{1000 * v:8.1f}" for v in position),
            f"Flange |p| [mm]: {1000 * norm:.1f}",
            "Flange ABC [deg]: " + " ".join(f"{math.degrees(v):8.2f}" for v in orientation)]
