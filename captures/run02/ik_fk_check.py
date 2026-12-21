"""离线校验：用标准 iiwa14 DH 实现正运动学，看能否复现实测的 (关节角 -> TCP位姿)。

实测数据从 run02 各日志整理：
  joints(deg) -> TCP xyz(mm), ABC(deg)
如果 FK 复现误差在几 cm 内，说明模型可用，随后可做数值 IK。
不连接机器人，纯离线。
"""
import numpy as np

# KUKA iiwa 14 R820 常用 DH（modified DH, Craig 约定），单位 m
# 来源为公开运动学参数；此处用实测点校验其适用性。
A = np.array([0, 0, 0, 0.0825, -0.0825, 0, 0.088])
ALPHA = np.radians([0, -90, 90, 90, -90, 90, 90])
D = np.array([0.1575, 0, 0, 0.2025, 0, 0.280, 0])


def dh_T(a, alpha, d, theta):
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0, sa, ca, d],
        [0, 0, 0, 1],
    ])


def fk(joints_deg):
    T = np.eye(4)
    for a, alpha, d, th in zip(A, ALPHA, D, np.radians(joints_deg)):
        T = T @ dh_T(a, alpha, d, th)
    return T


# 实测样本（来自 run02 日志）
SAMPLES = [
    ([125.91, 16.28, 5.47, -85.36, 150.25, -79.18, -174.72], [-285.7, 428.7, 571.4]),
    ([125.91, 16.28, 7.48, -85.36, 150.25, -79.18, -174.72], [-298.2, 420.1, 571.3]),
    ([114.58, 14.27, 7.48, -87.91, 150.51, -73.54, -99.80], [-211.0, 465.5, 571.3]),
    ([120.6, 15.4, 32.5, -84.7, 169.1, -77.6, -109.1], [-417.5, 283.9, 586.0]),
]

print("=== FK 复现实测点（法兰原点，未含工具偏移/基座变换）===")
for joints, xyz_mm in SAMPLES:
    T = fk(joints)
    p = T[:3, 3] * 1000.0
    err = np.linalg.norm(p - np.array(xyz_mm))
    print(f"joints {joints[0]:.0f},{joints[2]:.0f},{joints[4]:.0f}  "
          f"FK={p.round(1).tolist()}  measured={xyz_mm}  |err|={err:.1f}mm")
