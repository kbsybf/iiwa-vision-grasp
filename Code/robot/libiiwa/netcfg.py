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

# 单/双精度口径的唯一来源。
#
# 出处：2026-12-08 在 smartPAD「站点 / 过程数据」页、T1 下读出
#   `Use double precision = false`（与 PC 侧客户端默认值一致，这是第二个独立来源）。
# 为什么必须集中一处：libiiwa 只按"每个值几字节"拆状态帧。两端不一致时状态侧
# 不抛异常、只给假数（见 statecheck.py），命令侧才会报错。所以口径不能每个脚本
# 各写死一份——那是最典型的"改了一处、忘了另一处"。
# 现场若把该页改成 true：改这里一个布尔即可，三个构造 LibIiwa 的脚本
# （read_iiwa / move_z_close_libiiwa / grasp_run）一起跟着变，不用逐个加参数。
DOUBLE_PRECISION = False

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
#
# 2026-12-08 重新监听：裸 TCP 探针 knock.py 在 192.168.1.182:12225 收到来自
#   192.168.1.100:18002 的主动连接，首包为空（等上位机先发）。柜子 KLI 地址
#   由它自己拨入时暴露，归属坐实：.100 就是柜子，不是 .112。
#   这个地址来自连接对端，比界面读数和 ARP 扫描都可靠。
#
# 另记两处旧结论已被推翻，别再复用：①"192.168.1.0/24 全段零 MAC"只在那次测量的
# 条件下成立；②"柜子可能过滤 ICMP"不成立，192.168.1.100 正常回 ICMP。
CABINET_HOST = "192.168.1.100"
