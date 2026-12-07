"""Read joint angles and flange pose from the Sunrise LibIiwa application."""
import argparse

from libiiwa import LibIiwa
from netcfg import PC_IP, PC_PORT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default=PC_IP, help="Local wired IPv4")
    parser.add_argument("--port", type=int, default=PC_PORT)
    args = parser.parse_args()
    print(f"Waiting for Sunrise LibIiwa at {args.ip}:{args.port} ...", flush=True)
    robot = LibIiwa(ip=args.ip, port=args.port, double_precision=False)
    state = robot.get_state(refresh=True)
    print("Joints [rad]:", state["joint_position"])
    print("Flange XYZ [m]:", state["cartesian_position"])
    print("Flange orientation [rad]:", state["cartesian_orientation"])


if __name__ == "__main__":
    main()
