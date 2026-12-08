"""网段常量不能分叉：netcfg、机器人脚本、装机脚本必须说同一件事。

2026-12-07 之前仓库里有两套地址：代码用 192.168.1.182，tools/setup_pc_env.ps1 却把
网卡设成 172.31.1.25 并 ping 172.31.1.147。柜子按 PC_IP 回连，网卡不在那个网段上
就永远等不到连接——现场表现为"脚本跑完，smartPAD 上什么也没发生"。这类错误在
离线阶段完全看不见，只能靠测试拦。
"""
import ipaddress
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "Code" / "robot" / "libiiwa"
SETUP_SCRIPT = ROOT / "tools" / "setup_pc_env.ps1"

sys.path.insert(0, str(ROBOT_DIR))

import netcfg  # noqa: E402

QUAD = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
ROBOT_SCRIPTS = ("move_z_close_libiiwa.py", "read_iiwa.py", "gripper.py")


class NetcfgTests(unittest.TestCase):
    def test_pc_and_gripper_share_the_declared_subnet(self):
        network = ipaddress.ip_network(netcfg.SUBNET)
        self.assertEqual(network.prefixlen, netcfg.PREFIX_LENGTH)
        self.assertIn(ipaddress.ip_address(netcfg.PC_IP), network)
        self.assertIn(ipaddress.ip_address(netcfg.GRIPPER_HOST), network)
        self.assertNotEqual(netcfg.PC_IP, netcfg.GRIPPER_HOST)
        self.assertEqual(netcfg.GRIPPER_ADDRESS, (netcfg.GRIPPER_HOST, netcfg.GRIPPER_PORT))

    def test_pc_address_is_routable_not_link_local(self):
        # 169.254.x means "no link, no DHCP" - exactly the state found on 2026-12-06.
        self.assertFalse(netcfg.PC_IP.startswith("169.254."))
        self.assertTrue(ipaddress.ip_address(netcfg.PC_IP).is_private)

    def test_robot_scripts_carry_no_hardcoded_address(self):
        for name in ROBOT_SCRIPTS:
            text = (ROBOT_DIR / name).read_text(encoding="utf-8")
            self.assertEqual(QUAD.findall(text), [], f"{name} 仍写死了地址")

    def test_robot_scripts_import_the_addresses_from_netcfg(self):
        for name, symbol in (("move_z_close_libiiwa.py", "PC_IP"),
                             ("read_iiwa.py", "PC_IP"),
                             ("gripper.py", "GRIPPER_ADDRESS")):
            text = (ROBOT_DIR / name).read_text(encoding="utf-8")
            self.assertIn("from netcfg import", text, name)
            self.assertIn(symbol, text, name)

    def test_cabinet_address_is_in_the_same_subnet_when_known(self):
        # 柜子地址是从 smartPAD 读来的，不是设计值。读到之后必须落在同一网段，
        # 否则 PC 配好静态 IP 也连不上——这正是 12-07 那次"两套网段"的另一面。
        if netcfg.CABINET_HOST is None:
            self.skipTest("柜子地址尚未读到")
        network = ipaddress.ip_network(netcfg.SUBNET)
        self.assertIn(ipaddress.ip_address(netcfg.CABINET_HOST), network)
        self.assertNotIn(netcfg.CABINET_HOST, {netcfg.PC_IP, netcfg.GRIPPER_HOST})

    def test_setup_script_only_mentions_known_endpoints(self):
        text = SETUP_SCRIPT.read_text(encoding="utf-8-sig")
        allowed = {netcfg.PC_IP, netcfg.GRIPPER_HOST,
                   str(ipaddress.ip_network(netcfg.SUBNET).network_address)}
        if netcfg.CABINET_HOST:
            allowed.add(netcfg.CABINET_HOST)
        self.assertEqual(set(QUAD.findall(text)) - allowed, set(),
                         "装机脚本里出现了未知地址（旧的 172.31.x 就是这样漏进来的）")
        self.assertIn(netcfg.PC_IP, text)
        self.assertIn(f"-PrefixLength $prefix", text)
        self.assertIn(f"$prefix = {netcfg.PREFIX_LENGTH}", text)

    def test_setup_script_probes_a_host_whose_address_is_known(self):
        # 探针必须打确定存在的设备（夹爪），不能打一个没人确认过的控制柜地址。
        text = SETUP_SCRIPT.read_text(encoding="utf-8-sig")
        self.assertIn(netcfg.GRIPPER_HOST, text)
        self.assertIn(str(netcfg.GRIPPER_PORT), text)
        self.assertIn("TcpTestSucceeded", text)
        self.assertIn(str(netcfg.PC_PORT), text)

    def test_setup_script_probes_the_cabinet_once_its_address_is_known(self):
        # 夹爪探针只证明"这条线上有设备"，证明不了"对面是柜子"。
        # 柜子是反向连接的发起方，它不在线上，PC 监听再久也没用。
        if not netcfg.CABINET_HOST:
            self.skipTest("柜子地址尚未读到")
        text = SETUP_SCRIPT.read_text(encoding="utf-8-sig")
        self.assertIn(netcfg.CABINET_HOST, text)
        self.assertIn("Get-NetNeighbor", text)


if __name__ == "__main__":
    unittest.main()
