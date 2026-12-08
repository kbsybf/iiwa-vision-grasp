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
#
# 2026-12-08 15:05 实测，口径从"界面读数"升级为"界面读数 + 链路可达"：
#   ping 192.168.1.100 → 3/3 应答；ARP 动态表 MAC = 90-1b-0e-ed-3a-4b（Fujitsu）。
#   同段还有第三台设备 192.168.1.112（MAC d0-c5-d3-69-fe-ef，AzureWave；
#   22 端口 OpenSSH_7.6p1 Ubuntu-4ubuntu0.3，80 端口接受连接但不应答 HTTP）。
#   **归属未定**：它可能是 smartPAD 本机，也可能是柜子 KLI。在拿到
#   `[INFO] Connection from` 那行之前，不要把它写进 CABINET_HOST。
#   判定方式：smartPAD 网络页同时读"本机 IP"与"KLI/站点服务器 IP"两个数。
#
# 另记两处旧结论已被推翻，别再复用：①"192.168.1.0/24 全段零 MAC"只在那次测量的
# 条件下成立；②"柜子可能过滤 ICMP"不成立，192.168.1.100 正常回 ICMP。
CABINET_HOST = "192.168.1.100"
