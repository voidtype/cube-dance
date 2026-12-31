"""Lights chosen strips on the real cube, one after another, dimly, to check the map. Everything else stays dark.

  python maps/light_one.py HOST "*-6"            each strip whose name matches, in turn
  python maps/light_one.py HOST "*-6" --together  all of them at once
  python maps/light_one.py list "*-6"             only list them; sends nothing

The first LEDs of a strip are red and the last ones green, so its direction shows. It ends dark.
"""
import argparse
import fnmatch
import time

import numpy as np

MAP = "maps/rear-corners.toml"


def picture(mapping, names, level):
    """Colours for every light in the map, in the order the output takes them."""
    out = []
    for f in mapping.output_order():
        n = f.raw.led_count
        c = np.zeros((n, 3), np.float32)
        if f.raw.name in names:
            c[:] = level * .4, level * .4, level * .4
            k = min(4, n // 3)
            c[:k], c[-k:] = (level, 0, 0), (0, level, 0)
        out.append(c)
    return np.concatenate(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("host")
    p.add_argument("strips", nargs="+")
    p.add_argument("--artnet", action="store_true", help="if the controller is set to ArtNet rather than sACN")
    p.add_argument("--offset", type=int, default=1, help="added to every universe number (sACN): the map counts from 0, the controller from 1")
    p.add_argument("--seconds", type=float, default=3)
    p.add_argument("--level", type=float, default=.25)
    p.add_argument("--together", action="store_true")
    p.add_argument("--map", default=MAP)
    a = p.parse_args(argv)
    from cube_dance.hardware.mapping import build_mapping

    mapping = build_mapping(config_path=a.map)
    chosen = [f for f in mapping.output_order() if any(fnmatch.fnmatchcase(f.raw.name, s) for s in a.strips)]
    if not chosen:
        p.error("no strip in this map has that name")
    if a.host == "list":
        for f in chosen:
            print(f"{f.raw.name:24} universe {f.raw.artnet.universe:3} channel {f.raw.artnet.start_channel:3}  {f.raw.led_count} LEDs")
        return
    if a.artnet:
        from cube_dance.hardware.artnet import make_sink
        sink = make_sink(a.host, config_path=a.map)
    else:
        from cube_dance.hardware.sacn import make_sacn_sink
        sink = make_sacn_sink(a.host, config_path=a.map, universe_offset=a.offset)
    try:
        for group in [chosen] if a.together else [[f] for f in chosen]:
            print(time.strftime("%H:%M:%S"), ", ".join(f.raw.name for f in group), flush=True)
            frame, end = picture(mapping, {f.raw.name for f in group}, min(1, max(0, a.level))), time.monotonic() + a.seconds
            while time.monotonic() < end:
                sink.send_frame(frame)
                time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        sink.blackout()
        sink.close()


if __name__ == "__main__":
    main()
