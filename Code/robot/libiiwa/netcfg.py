"""现场网络常量，PC 侧脚本与装机脚本的唯一来源。

数值出处是联调包 `kuka-iiwa-libiiwa-control`（见
reports/2026-12-07-libiiwa-package-review.md），不是猜的：

- libiiwa 是反向连接：PC 监听，柜内 LibIiwa 主动回连。所以 `PC_IP` 必须是
  有线网卡上的地址，柜子按这个地址拨进来。
- 夹爪与控制柜同一台交换机，`GRIPPER_HOST` 因此可以当"网段是否通"的探针用
  ——它的地址是确定的，控制柜地址不是。
- 控制柜自己的 IP 在包里从未出现，只能现场在 smartPAD 上读，不要在这里编一个。

tests/test_netcfg.py 会拦住"脚本又改回另一个网段"这类漂移。
"""

PC_IP = "192.168.1.182"
PC_PORT = 12225

GRIPPER_HOST = "192.168.1.29"
GRIPPER_PORT = 8888
GRIPPER_ADDRESS = (GRIPPER_HOST, GRIPPER_PORT)

PREFIX_LENGTH = 24
SUBNET = "192.168.1.0/24"

# 包内没有给出；现场在 smartPAD 的 Network 页面读，填进来之后 setup_pc_env.ps1 才能 ping 它。
CABINET_HOST = None
