"""Slowly flash every LED on the controller one colour, ignoring the map. Ends dark.

  python maps/flash_all.py 192.168.0.10 [--level .3] [--seconds 60] [--color 0,1,0]
"""
import argparse
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cube_dance.hardware.sacn import SACN_PORT, build_e131  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("host")
p.add_argument("--level", type=float, default=.3, help="true share of full brightness")
p.add_argument("--seconds", type=float, default=60)
p.add_argument("--color", default="0,1,0", help="first, second, third channel of each LED")
p.add_argument("--universes", type=int, default=71)
a = p.parse_args()
on = bytes(round(255 * min(1, max(0, a.level * float(v)))) for v in a.color.split(",")) * 170
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
n = 0


def send(data):
    global n
    for u in range(1, a.universes + 1):
        s.sendto(build_e131(u, data, n & 255), (a.host, SACN_PORT))
    n += 1


start = time.monotonic()
print(time.strftime("%H:%M:%S"), "flashing", tuple(on[:3]), "of 255, one second on, one second off", flush=True)
try:
    while (t := time.monotonic() - start) < a.seconds:
        send(on if t % 2 < 1 else bytes(510))
        time.sleep(1 / 25)
finally:
    for _ in range(10):
        send(bytes(510))
        time.sleep(.03)
    print(time.strftime("%H:%M:%S"), "dark,", n, "frames sent", flush=True)
