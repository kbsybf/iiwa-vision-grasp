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

# 2026-12-08 从 smartPAD「站点 / 信息」页读出：站点服务器 IP = 192.168.1.100。
# 与 PC_IP、夹爪同处 192.168.1.0/24，说明现场把 KUKA 出厂默认的 172.31.1.147 改过。
# 注意口径：这是"从界面读到的配置"，不是"ping 通的实测"。第一次配好静态 IP 后，
# 用 setup_pc_env.ps1 第 5 步的 ARP 探测证实它确实在这根线上（ICMP 常被柜子过滤）。
CABINET_HOST = "192.168.1.100"
