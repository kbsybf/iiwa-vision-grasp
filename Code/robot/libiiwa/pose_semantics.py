"""位姿语义归因：把「示教器读数与 read_iiwa 读数不一致」收成一个可判定的结论。

为什么需要它
------------
D1 实机联调后柜子回连、夹爪开合、Z 向 50 mm 直线运动都通了，但示教器上的法兰
位置与 `read_iiwa.py` 打印的 XYZ/ABC 有差别。这件事不定性，后面的活全是白做：
工具 TCP 四点法要把「法兰位姿」与「标定点」一起解，手眼标定要把「TCP 位姿」与
「相机看到的板位姿」配对。如果 `cartesian_position` 给的其实是 TCP 而不是法兰，
四点法就是在用 TCP 标 TCP，残差会很小、结果却是错的——这类错误没有现场症状，
只在最后抓偏 20 mm 时才暴露。

两种「不一致」的处理方式完全不同
--------------------------------
  A 语义差异（给的是 TCP 而非法兰 / World 原点不在基座）
    → 两侧相差一个**恒定刚体变换**。必须先定标这个变换，读数才能用于标定。
  B 抄写或约定差异（度/弧度、A/B/C 顺序、符号）
    → 数值看着差很多，其实是同一个姿态，读数本身可信，不用改任何东西。

这两类的判据不同，不能混着猜。本模块把它们拆成可计算的候选，逐个算残差。

单点为什么不够（这是本模块存在的核心理由）
------------------------------------------
A 里最常见的两种是「左乘一个世界系偏移 D」与「右乘一个工具系偏移 E」：

    P = D · L        （World 原点偏移 / 底座偏置）
    P = L · E        （法兰 → TCP 的工具偏移）

只有一个位姿时，D = P·L⁻¹ 与 E = L⁻¹·P 都能把它精确拟合，**数学上不可分**。
要有第二个姿态且姿态明显不同，左乘与右乘才会给出不同的预测：

    P₂ = D·L₂  ⇒  E₂ = L₂⁻¹·D·L₂ ≠ E₁ = L₁⁻¹·D·L₁   （除非 D 与 L 的旋转可交换）

所以本模块在只有一个样本时**拒绝给结论**，只报「差一个恒定变换，还差什么才能归因」。
这比给一个看着像结论的猜测有用：现场只会为「需要姿态差多少度」多跑一次，不会为
「再确认一遍」跑第二次。

约定
----
- 角度输入统一用**度**（现场抄的是 `read_iiwa` 的 `[deg]` 行与示教器的度），内部转弧度。
- KUKA A/B/C = 内禀 ZYX，R = Rz(A)·Ry(B)·Rx(C)，与 `grasp/pose.py` 一致。
- 平移 mm，全部是 4x4 列向量左乘。
- 阈值：平移 0.5 mm、姿态 0.2°。这两个是**判「同一个位姿」**的量级，不是精度指标；
  实机绝对定位重复性在十分之一毫米到毫米级，所以 0.5 mm 已经偏严，宁可先报警。
"""
import argparse
import math
import sys
from itertools import permutations

import numpy as np

DEG = math.pi / 180.0
TOL_MM = 0.5
TOL_DEG = 0.2
# 两个姿态的相对旋转小于这个角，左乘/右乘在数值上就分不开
MIN_RELATIVE_DEG = 20.0


def _rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _zyx(a, b, c):
    """KUKA A/B/C：内禀 ZYX。"""
    return _rot_z(a) @ _rot_y(b) @ _rot_x(c)


def _xyz(a, b, c):
    """外禀 XYZ 的写法，只在怀疑对方系统用了另一种顺序时才用。"""
    return _rot_x(a) @ _rot_y(b) @ _rot_z(c)


def pose_matrix(xyz_mm, abc_rad):
    """由平移(mm)与 ZYX 欧拉角(rad)组装 4x4。"""
    xyz = [float(v) for v in xyz_mm]
    abc = [float(v) for v in abc_rad]
    if len(xyz) != 3 or len(abc) != 3:
        raise ValueError("xyz 与 abc 都必须是 3 个数")
    if not all(math.isfinite(v) for v in xyz + abc):
        raise ValueError("xyz/abc 含 NaN 或 inf")
    matrix = np.eye(4)
    matrix[:3, :3] = _zyx(*abc)
    matrix[:3, 3] = xyz
    return matrix


def euler_deg(rotation):
    """3x3 旋转 → 内禀 ZYX 的 (A,B,C)，单位度。万向锁时按 pose.py 的同一套分支处理。"""
    r = np.asarray(rotation, dtype=float)
    cos_b = math.hypot(r[0, 0], r[1, 0])
    if cos_b > 1e-9:
        angles = (math.atan2(r[1, 0], r[0, 0]), math.atan2(-r[2, 0], cos_b),
                  math.atan2(r[2, 1], r[2, 2]))
    else:
        beta = math.pi / 2 if r[2, 0] < 0 else -math.pi / 2
        angles = (math.atan2(-r[0, 1], math.copysign(1.0, beta) * r[0, 2]), beta, 0.0)
    return [math.degrees(angle) for angle in angles]


def angle_between_deg(rotation_a, rotation_b):
    """两个旋转之间的夹角（度）。"""
    delta = np.asarray(rotation_a, dtype=float).T @ np.asarray(rotation_b, dtype=float)
    cosine = (float(np.trace(delta)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def translation_between_mm(matrix_a, matrix_b):
    return float(np.linalg.norm(matrix_a[:3, 3] - matrix_b[:3, 3]))


class Sample(object):
    """一组对照读数：同一时刻，示教器与 read_iiwa 各记一次。"""

    def __init__(self, label, pendant_xyz_mm, pendant_abc_deg, iiwa_xyz_mm, iiwa_abc_deg):
        self.label = label
        self.pendant_xyz = [float(v) for v in pendant_xyz_mm]
        self.pendant_abc_deg = [float(v) for v in pendant_abc_deg]
        self.iiwa_xyz = [float(v) for v in iiwa_xyz_mm]
        self.iiwa_abc_deg = [float(v) for v in iiwa_abc_deg]
        self.pendant = pose_matrix(self.pendant_xyz, [v * DEG for v in self.pendant_abc_deg])
        self.iiwa = pose_matrix(self.iiwa_xyz, [v * DEG for v in self.iiwa_abc_deg])

    def residual_mm(self):
        return translation_between_mm(self.pendant, self.iiwa)

    def residual_deg(self):
        return angle_between_deg(self.pendant[:3, :3], self.iiwa[:3, :3])

    def __repr__(self):
        return f"<Sample {self.label}>"


# 只改「角度怎么读」的候选：不影响平移。用在"平移一致、姿态不一致"这一支。
_PERMUTATIONS = {
    (0, 1, 2): "A,B,C 原序",
    (2, 1, 0): "A↔C 互换",
    (1, 0, 2): "A↔B 互换",
    (0, 2, 1): "B↔C 互换",
}


def _conventions(name, angles_deg):
    """给定一组角度(度)，返回该约定下的 3x3 旋转。"""
    a, b, c = (v * DEG for v in angles_deg)
    if name == "ZYX":
        return _zyx(a, b, c)
    if name == "XYZ":
        return _xyz(a, b, c)
    if name == "ZYX 取反":
        return _zyx(-a, -b, -c)
    raise ValueError(f"未知约定 {name}")


def _convention_candidates(samples, tol_deg):
    """找出能同时解释所有样本姿态的读法约定。原序 ZYX 已在基础残差里查过，不重复报。"""
    found = []
    for name in ("XYZ", "ZYX 取反", "ZYX"):
        for order, description in _PERMUTATIONS.items():
            if name == "ZYX" and order == (0, 1, 2):
                continue  # 这就是基础假设，基础残差已经报过
            worst = 0.0
            for sample in samples:
                angles = [sample.pendant_abc_deg[i] for i in order]
                rebuilt = _conventions(name, angles)
                worst = max(worst, angle_between_deg(rebuilt, sample.iiwa[:3, :3]))
            if worst <= tol_deg:
                label = f"{name}（{description}）"
                found.append((label, worst))
    return found


def _spread(matrices):
    """一组 4x4 相对首个元素的偏离：最大平移(mm)、最大姿态角(度)。"""
    base = matrices[0]
    worst_mm = max(translation_between_mm(base, item) for item in matrices)
    worst_deg = max(angle_between_deg(base[:3, :3], item[:3, :3]) for item in matrices)
    return worst_mm, worst_deg


def _relative_rotation_deg(samples):
    """样本两两之间的最小相对旋转角。它决定左乘/右乘能不能分开。"""
    if len(samples) < 2:
        return 0.0
    angles = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            angles.append(angle_between_deg(samples[i].iiwa[:3, :3], samples[j].iiwa[:3, :3]))
    return min(angles)


def _fmt(values, digits=2):
    # 1e-17 量级的残差会打成 "-0.00"，在报告里会被当成"方向反了"来读。
    # 先 round 再判零，比直接加 0.0 可靠（后者对 -1e-17 无效）。
    out = []
    for value in values:
        rounded = round(float(value), digits)
        out.append(f"{0.0 if rounded == 0 else rounded:.{digits}f}")
    return "[" + ", ".join(out) + "]"


DEG_PER_RAD = 180.0 / math.pi


def _unit_ratio(samples):
    """角度列是否整体差 57.3 倍。

    read_iiwa 的原始行是弧度，示教器是度。把弧度那行当度抄进对照表，数值会小 57 倍，
    看起来像"姿态完全不对"，其实是抄错列。判据：所有非零分量的比值都落在 57.3 附近
    （或它的倒数），且平移一致。
    """
    ratios = []
    for sample in samples:
        for pendant, iiwa in zip(sample.pendant_abc_deg, sample.iiwa_abc_deg):
            if abs(iiwa) > 0.5:  # 接近 0 的分量比值不稳定，不参与判断
                ratios.append(pendant / iiwa)
    if not ratios:
        return None
    for target, note in ((1.0 / DEG_PER_RAD, "示教器按度、read_iiwa 按弧度抄的"),
                         (DEG_PER_RAD, "示教器按弧度、read_iiwa 按度抄的")):
        if all(abs(r - target) <= 0.02 * target for r in ratios):
            return note
    return None


def analyse(samples, tol_mm=TOL_MM, tol_deg=TOL_DEG):
    """返回 (code, lines)。code 为 identical / unit / convention / world / tool / ambiguous /
    insufficient / data，lines 是可直接打印的结论文本。"""
    if not samples:
        raise ValueError("至少需要一个样本")

    lines = []
    worst_mm = max(s.residual_mm() for s in samples)
    worst_deg = max(s.residual_deg() for s in samples)
    for sample in samples:
        lines.append(f"  {sample.label}: 平移差 {sample.residual_mm():8.2f} mm，"
                     f"姿态差 {sample.residual_deg():7.3f} °")

    if worst_mm <= tol_mm and worst_deg <= tol_deg:
        lines.append(f"  判据：平移 ≤ {tol_mm:g} mm 且姿态 ≤ {tol_deg:g} °")
        return "identical", lines + [
            "",
            "两侧读数一致。若你肉眼觉得差得多，先确认是不是看错了列（示教器同时显示",
            "法兰与世界坐标两套读数）、或者两次读数不是同一时刻取的。",
        ]

    # 平移一致、姿态不一致 → 先查「抄错列」，这比任何坐标系假设都更常见。
    if worst_mm <= tol_mm:
        unit = _unit_ratio(samples)
        if unit:
            lines.append("")
            lines.append(f"角度整体差 {DEG_PER_RAD:.2f} 倍：{unit}。")
            return "unit", lines + [
                "",
                "结论：差在单位，不是差在坐标系。两侧其实是同一个姿态。",
                "`read_iiwa` 的原始字段是弧度，打印的 `[deg]` 行是换算后的；",
                "照抄时不要跨行混用。读数本身可信，不影响后续标定。",
            ]

        candidates = _convention_candidates(samples, tol_deg)
        if candidates:
            lines.append("")
            lines.append("平移一致、姿态不一致，且下列读法能同时解释全部样本：")
            for label, residual in candidates:
                lines.append(f"  · {label} → 残差 {residual:.3f} °")
            best = min(candidates, key=lambda item: item[1])[0]
            return "convention", lines + [
                "",
                f"结论：差在角度约定，不是差在坐标系。最符合的是「{best}」。",
                "读数本身可信，不需要动标定；但要把示教器上 A/B/C 的约定记进项目档案，",
                "否则手眼标定那一轮会把两组角度混着用。",
            ]

    # 至此需要一个恒定刚体变换来解释。单点必然能拟合，所以先看样本够不够。
    relative = _relative_rotation_deg(samples)
    lines.append("")
    if len(samples) < 2:
        implied = samples[0].pendant @ np.linalg.inv(samples[0].iiwa)
        length = float(np.linalg.norm(implied[:3, 3]))
        lines.append(f"单样本：必然可以用一个恒定变换拟合（平移 {length:.2f} mm、"
                     f"姿态 {angle_between_deg(np.eye(3), implied[:3, :3]):.2f} °）。")
        lines.append("但这个变换是「世界系左乘」还是「工具系右乘」在这里**不可分**，")
        lines.append("而两者对应的处理完全不同（改 World 原点 vs 改 T_grasp_tcp）。")
        return "insufficient", lines + [
            "",
            "要定性，至少再取一个姿态与当前明显不同的读数：",
            f"  · 相对旋转 ≥ {MIN_RELATIVE_DEG:g} °，且不要只绕工具 Z 转；",
            "  · 取数时机器人静止、夹爪不动、示教器停在同一个坐标系/工具页；",
            "  · 两组读数尽量同时取，避免中间有人动过 World。",
            "",
            "在此之前的读数只能当「相对同一参考的连续位姿」用，不能进四点法与手眼标定。",
        ]

    # 两个以上样本：分别拟合左乘与右乘，看哪个是恒定的。
    world_offsets = [s.pendant @ np.linalg.inv(s.iiwa) for s in samples]
    tool_offsets = [np.linalg.inv(s.iiwa) @ s.pendant for s in samples]
    world_mm, world_deg = _spread(world_offsets)
    tool_mm, tool_deg = _spread(tool_offsets)
    lines.append(f"左乘（世界系恒定偏移 D）：{len(samples)} 个样本间散布 "
                 f"{world_mm:.2f} mm / {world_deg:.3f} °")
    lines.append(f"右乘（工具系恒定偏移 E）：{len(samples)} 个样本间散布 "
                 f"{tool_mm:.2f} mm / {tool_deg:.3f} °")
    lines.append("")
    fits_world = world_mm <= tol_mm and world_deg <= tol_deg
    fits_tool = tool_mm <= tol_mm and tool_deg <= tol_deg

    if fits_world and fits_tool:
        if relative < MIN_RELATIVE_DEG:
            lines.append(f"两种模型都能拟合，但样本间相对旋转只有 {relative:.1f} °"
                         f"（< {MIN_RELATIVE_DEG:g} °）：")
            lines.append("姿态几乎没变，左乘与右乘在这个条件下本来就分不开。")
            return "ambiguous", lines + [
                "",
                "补一个绕 X 或 Y 明显转过的姿态（不是只绕工具 Z 转），再跑一次。",
            ]
        lines.append("两种模型都能拟合，且姿态差足够——说明两侧位姿之差小到两个模型都吞得下，")
        lines.append("这时差异量级本身就在测量噪声附近，不构成阻断。")
        return "ambiguous", lines

    if fits_world:
        offset = world_offsets[0]
        lines.append("只有「左乘」是恒定的 → 差在世界系一侧。")
        lines.append(f"  D 平移 {_fmt(offset[:3, 3])} mm，"
                     f"姿态 {_fmt(euler_deg(offset[:3, :3]))} °")
        return "world", lines + [
            "",
            "典型原因：World 原点不在基座、底座有偏置、或示教器选的是 Base 而 libiiwa 报 World。",
            "处理：这是**一个固定变换**，用它做一次左乘即可对齐；但必须写进配置文件当常量，",
            "不能每次读的时候现算——否则手眼标定会把同一个偏移重复吸收进外参。",
        ]

    if fits_tool:
        offset = tool_offsets[0]
        length = float(np.linalg.norm(offset[:3, 3]))
        lines.append("只有「右乘」是恒定的 → 差在工具系一侧。")
        lines.append(f"  E 平移 {_fmt(offset[:3, 3])} mm（模长 {length:.2f} mm），"
                     f"姿态 {_fmt(euler_deg(offset[:3, :3]))} °")
        if abs(offset[0, 3]) < 5 and abs(offset[1, 3]) < 5 and offset[2, 3] > 0:
            lines.append("  形态就是沿工具 Z 的一根杆长——这正是「法兰 → TCP」的样子，")
            lines.append("  与柜内已存在的 `Gripper` 工具（`Robot: Tools=Gripper`）吻合。")
        return "tool", lines + [
            "",
            "结论：`read_iiwa` 报的是 TCP，不是法兰。",
            "后续影响（必须改，不能绕过）：",
            "  · 工具 TCP 四点法必须用 `E` 把读数换回法兰再解，否则等于用 TCP 标 TCP；",
            "  · 手眼标定的 A 矩阵要用 TCP 位姿（可用现值），但 `T_grasp_tcp` 的语义要跟着改；",
            "  · `statecheck` 的伸展判据（1.0 m）对 TCP 也成立，但贴边时结论会差一个杆长。",
        ]

    lines.append("两个模型都不恒定 → 这些读数不是「同一台机器同一时刻」的对照。")
    return "data", lines + [
        "",
        "先排查记录过程，不要改标定：",
        "  · 是否两次读的时刻不同（中间机器人动过）；",
        "  · 示教器是否切过工具/基坐标（切换后读数一起变）；",
        "  · 是否有样本的 A/B/C 抄错一个数字（这类错最像「两个都不拟合」）。",
    ]


def parse_pair(text):
    """`label|px,py,pz|a,b,c|qx,qy,qz|u,v,w`，前三个是示教器(mm/度)，后三个是 read_iiwa(mm/度)。"""
    parts = [item.strip() for item in text.split("|")]
    if len(parts) != 5:
        raise ValueError("每条 --pair 需要 5 段：label|示教器XYZ|示教器ABC|iiwaXYZ|iiwaABC")
    label = parts[0] or "sample"
    numbers = []
    for chunk in parts[1:]:
        try:
            values = [float(v) for v in chunk.replace(";", ",").split(",")]
        except ValueError:
            raise ValueError(f"「{chunk}」里有不是数字的项")
        if len(values) != 3:
            raise ValueError(f"「{chunk}」应为 3 个数")
        numbers.append(values)
    return Sample(label, numbers[0], numbers[1], numbers[2], numbers[3])


def demo_lines():
    """合成两组场景，证明「左乘/右乘可分开」这件事真的成立，不是纸上推理。"""
    out = []
    true_l1 = pose_matrix([-140.0, 586.0, 553.0], [53.0 * DEG, 5.0 * DEG, -164.0 * DEG])
    true_l2 = pose_matrix([-60.0, 520.0, 470.0], [40.0 * DEG, 18.0 * DEG, -120.0 * DEG])

    tool = pose_matrix([0.0, 0.0, 120.0], [0.0, 0.0, 0.0])
    out.append("场景一：真值＝读数右乘一个 120 mm 的工具杆长（法兰 vs TCP）")
    samples = []
    for index, (base, label) in enumerate(((true_l1, "pos1"), (true_l2, "pos2")), start=1):
        pendant = base @ tool
        samples.append(Sample(label,
                              pendant[:3, 3], euler_deg(pendant[:3, :3]),
                              base[:3, 3], euler_deg(base[:3, :3])))
    code, lines = analyse(samples)
    out.append(f"  判定 code = {code}")
    out.extend(f"  {line}" for line in lines)

    world = pose_matrix([-30.0, 12.0, 45.0], [1.0 * DEG, -2.0 * DEG, 3.0 * DEG])
    out.append("")
    out.append("场景二：真值＝读数左乘一个世界系偏移（World 原点不在基座）")
    samples = []
    for base, label in ((true_l1, "pos1"), (true_l2, "pos2")):
        pendant = world @ base
        samples.append(Sample(label,
                              pendant[:3, 3], euler_deg(pendant[:3, :3]),
                              base[:3, 3], euler_deg(base[:3, :3])))
    code, lines = analyse(samples)
    out.append(f"  判定 code = {code}")
    out.extend(f"  {line}" for line in lines)

    out.append("")
    out.append("场景三：只有一个样本时的行为（必须拒绝给结论）")
    code, lines = analyse([samples[0]])
    out.append(f"  判定 code = {code}")
    out.extend(f"  {line}" for line in lines)
    return out


def main():
    parser = argparse.ArgumentParser(description="示教器与 read_iiwa 读数差异归因")
    parser.add_argument("--pair", action="append", default=[],
                        help="label|示教器XYZ(mm)|示教器ABC(度)|iiwaXYZ(mm)|iiwaABC(度)")
    parser.add_argument("--tol-mm", type=float, default=TOL_MM)
    parser.add_argument("--tol-deg", type=float, default=TOL_DEG)
    parser.add_argument("--demo", action="store_true", help="跑合成场景自检")
    args = parser.parse_args()

    if args.demo:
        for line in demo_lines():
            print(line)
        return 0
    if not args.pair:
        parser.error("至少给一条 --pair，或用 --demo")

    try:
        samples = [parse_pair(text) for text in args.pair]
    except ValueError as error:
        print(f"输入有误：{error}")
        return 2

    code, lines = analyse(samples, args.tol_mm, args.tol_deg)
    for line in lines:
        print(line)
    print()
    print(f"判定：{code}")
    return 3 if code in ("data", "insufficient", "ambiguous") else 0


if __name__ == "__main__":
    sys.exit(main())
