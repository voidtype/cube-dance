"""Booth in mm, viewed from the performer. +u right, +z away, +h up.

Chassis envelopes from the CDJ-3000 and DJM-A9 specifications. Controls
estimated from the manufacturer's top views. The browser reads LAYOUT too.
"""

from math import cos, sin

LAYOUT = dict(
    centres=(-378, 378),
    jogZ=-84,
    wheel=103,
    screenZ=136,
    screenH=100,
    tilt=0.21,
    transport=-137,
    play=-198,
    cue=-152,
    pitch=137,
    pitchZ=-145,
    hotZ=58,
    hotX=[(i - 3.5) * 29.8 for i in range(8)],
    channels=[-80, -37, 6, 49],
    channelZ=-113,
    crossX=-15.5,
    crossZ=-202,
    eqZ=[100, 68, 36],
    meters=[-99, -56, -13, 30, 86, 107],
)

BLACK = (0.036, 0.039, 0.048)
PLATE = (0.138, 0.143, 0.154)
KNOB = (0.076, 0.081, 0.092)
RIM = (0.32, 0.335, 0.36)
WHITE = (0.82, 0.84, 0.86)
BLUE = (0.03, 0.52, 1.16)
AMBER = (1.2, 0.59, 0.04)
GREEN = (0.04, 1.09, 0.32)
CUES = [
    (1.12, 0.19, 0.25),
    (0.18, 0.93, 1.16),
    (0.7, 1.14, 0.03),
    (0.8, 0.5, 1.16),
    GREEN,
    AMBER,
    BLUE,
    (1.1, 1.1, 0.22),
]


def build_booth(box, dial, interactive):
    cfg = LAYOUT

    def rect(u, z, h, w, d, t, col, angle=0):
        box(-(centre + u) * 0.001, h * 0.001, z * 0.001, w * 0.001, t * 0.001, d * 0.001, col, angle)

    def disc(u, z, h, r, t, col):
        dial(-(centre + u) * 0.001, h * 0.001, z * 0.001, r * 0.001, t * 0.001, col)

    def body(w, d):
        for u in (w / 2 - 34, 34 - w / 2):
            for z in (d / 2 - 40, 40 - d / 2):
                disc(u, z, 0, 21, 15, RIM)
                disc(u, z, 0, 22, 4, BLACK)
        rect(0, 0, 39, w - 6, d - 7, 54, KNOB)
        rect(0, 0, 69, w, d, 14, BLACK)
        rect(0, 0, 77, w - 2, d - 3, 2, PLATE)
        for u in (-w / 2 + 8, w / 2 - 8):
            for z in (-d / 2 + 9, d / 2 - 9):
                disc(u, z, 78, 2.3, 0.5, BLACK)

    def button(u, z, w=16, d=10, col=KNOB):
        rect(u, z, 79, w + 2, d + 2, 2, BLACK)
        rect(u, z, 80.75, w, d, 1.5, col)

    def pot(u, z, r=8, top=98, rim=RIM, live=False):
        disc(u, z, 78, r + 2, 1, BLACK)
        disc(u, z, 79, r + 1, 2, rim)
        disc(u, z, 81, r, top - 81, KNOB)
        disc(u, z, top, r * 0.84, 0.6, RIM)
        if not live:
            rect(u, z + r * 0.52, top + 1, 1.65, r, 0.7, WHITE)

    def fader(u, z, travel, live=False):
        rect(u, z, 78.5, 3, travel + 6, 1, BLACK)
        for j in range(11):
            for side in (-1, 1):
                rect(u + side * 7, z + travel * (j / 10 - 0.5), 78.5, 10, 0.65, 0.6, RIM)
        if not live:
            rect(u, z, 85, 22, 12, 11, BLACK)
            rect(u, z, 91, 21, 1.5, 1, WHITE)

    for centre in cfg["centres"]:
        body(329, 453)
        # Sloped display housing. The upper surface meets the fascia at its foot.
        angle = cfg["tilt"]

        def display(u, v, lift, w, d, t, col):
            rect(
                u,
                cfg["screenZ"] + v * cos(angle) - lift * sin(angle),
                cfg["screenH"] + v * sin(angle) + lift * cos(angle),
                w,
                d,
                t,
                col,
                -angle,
            )

        rect(0, 169, 85, 229, 112, 14, BLACK)
        display(0, 13, -7, 232, 145, 13, KNOB)
        rect(0, 220, 108, 230, 11, 20, KNOB)
        display(0, 1, -1, 225, 126, 2, BLACK)
        display(0, 0, 0.25, 199, 111, 0.5, (0.04, 0.065, 0.10))
        if not interactive:
            for j in range(48):
                display(
                    (j - 23.5) * 4,
                    5,
                    1,
                    3,
                    6 + 21 * abs(sin(j * 1.7) * cos(j * 0.4)),
                    0.6,
                    BLUE if j > 13 else AMBER,
                )
            display(0, -36, 1, 158, 4, 0.6, BLUE)
            display(-43, 2, 2, 1, 69, 0.7, WHITE)
        for i in range(6):
            display((i - 2.5) * 36, 69, -0.2, 30, 8, 2, PLATE)
        display(0, 82, -0.35, 37, 1, 1, BLUE)
        # USB, SD, browser, player mode, sync and navigation banks.
        button(-147, 181, 20, 18, BLUE)
        rect(-147, 181, 82, 17, 14, 1, BLACK)
        button(-139, 145, 35, 18)
        rect(-139, 137, 82, 22, 1.2, 1, BLUE)
        for u in (-149, -129):
            button(u, 89, 14, 8, (0.44, 0.12, 0.12))
        for u in (121, 145):
            for z in (170, 112, 10):
                button(u, z, 18, 13)
        pot(130, 141, 21, 106, BLACK)
        disc(130, 141, 107, 12, 1.6, WHITE)
        disc(130, 141, 108.6, 10, 2, BLACK)
        pot(137, 58, 6)
        pot(91, 4, 6)
        button(137, 34, 34, 13)
        button(137, -12, 23, 7)
        for z in (-45, -69):
            disc(137, z, 78, 4, 3, KNOB)
        disc(106, -145, 78, 6, 3, BLACK)
        rect(118, -145, 79, 5, 1.3, 1, GREEN)
        button(-145, 58, 21, 12)
        for u, col in zip(cfg["hotX"], CUES):
            button(u, cfg["hotZ"], 21, 12)
            if not interactive:
                rect(u, 54, 82, 16, 1, 1, col)
        for u in (-147, -122, -91):
            disc(u, 34, 78, 9, 2, BLACK)
            disc(u, 34, 80, 6.5, 2, AMBER if u < -100 else KNOB)
        for u in (-147, -122):
            disc(u, 7, 78, 6, 3, KNOB)
            button(u, -17, 14, 12)
        button(-137, -51, 36, 21)
        rect(-146, -51, 84, 12, 6, 6, RIM)
        for u in (-147, -127):
            for z in (-88, -115):
                disc(u, z, 78, 8, 3, BLACK)
        for u in (46, 64, 85, 104):
            disc(u, 34, 78, 5, 3, BLACK)
        for z, col in ((cfg["play"], GREEN), (cfg["cue"], AMBER)):
            for h, r, t, c in [
                (78, 19, 2, BLACK),
                (80, 17.5, 1.5, col),
                (81.5, 15, 1.5, RIM),
                (83, 13.8, 1, KNOB),
            ]:
                disc(cfg["transport"], z, h, r, t, c)
        fader(cfg["pitch"], cfg["pitchZ"], 100, interactive)
        z = cfg["jogZ"]
        # Stationary outer race, scalloped rim, platter and recessed jog display.
        for h, r, t, c in [
            (78, 110, 2, BLACK),
            (80, 109, 2, (0.56, 0.57, 0.61)),
            (82, 102, 6, PLATE),
            (88, 91, 5, BLACK),
            (93, 86, 2, WHITE),
            (95, 85, 2, RIM),
            (97, 84, 6, KNOB),
            (103, 35, 0.5, BLACK),
            (103.5, 25, 0.6, WHITE),
            (104.1, 20, 0.6, BLUE),
            (104.7, 17, 0.55, BLACK),
        ]:
            disc(0, z, h, r, t, c)
        for j in range(24):
            a = j * 3.14159265 / 12
            disc(96 * sin(a), z + 96 * cos(a), 88, 5, 0.8, BLACK)
    centre = 0
    body(407.4, 458.3)
    for i, u in enumerate(cfg["channels"]):
        rect(u - 23, 29, 78.5, 0.65, 302, 0.6, RIM)
        pot(u, 160, 6)
        pot(u, 131, 7, 97)
        live = interactive and i in (1, 2)
        for z in cfg["eqZ"]:
            pot(u, z, 8, 100, WHITE, live)
        pot(u, -8, 11, 106.55, WHITE)
        button(u - 8, -46, 15, 8, AMBER)
        button(u + 11, -46, 9, 8)
        rect(u, -60, 79, 7, 1.5, 1, BLUE)
        fader(u, cfg["channelZ"], 46, live)
        button(u, -165, 13, 6)
    for i, u in enumerate(cfg["meters"]):
        rect(u, 89, 79, 4, 101, 2, BLACK)
        if not interactive:
            for j in range(15 if i in (1, 2, 4, 5) else 0):
                rect(u, 42 + j * 5, 81, 2.5, 3, 1, GREEN if j < 11 else AMBER)
    rect(cfg["crossX"], cfg["crossZ"], 79, 54, 3, 2, BLACK)
    if not interactive:
        rect(-15.5, -202, 84, 11, 24, 11, BLACK)
        rect(-15.5, -202, 90, 1.5, 24, 1, WHITE)
    # Connectors occupy the last 34 mm behind the faceplate.
    for u in (-170, -154, -112, -94, -52, -34, 14, 32, 80, 98, 146, 164):
        rect(u, 216, 72, 12, 22, 14, RIM)
        rect(u, 226, 72, 9, 3, 9, BLACK)
    # Dual USB inputs, microphone strips, Sound Color FX and headphone buses.
    for u in (-177, -130):
        button(u, 160, 32, 21)
        rect(u, 151, 82, 28, 1, 1, BLUE)
    for z in (127, 102, 77, 52, -69, -128):
        pot(-177, z)
    for z in (126, 101, 78, 54):
        button(-129, z, 13, 8)
    for z in (2, -18, -38):
        for u in (-139, -119):
            button(u, z, 12, 8, RIM)
    for z in (3, -18, -38, -104, -160):
        button(-177, z, 11, 7, BLUE)
    for z in (-69, -128, -157):
        pot(-129, z)
    for u, z, r in [
        (96, 163, 10),
        (96, 25, 6),
        (96, 5, 6),
        (96, -21, 9),
        (96, -103, 6),
        (96, -128, 6),
        (132, 163, 7),
        (132, 134, 7),
        (159, -49, 10),
        (159, -116, 6),
        (159, -159, 9),
    ]:
        pot(u, z, r)
    for u in (-151, -100, -57, -14, 29, 73, 115):
        rect(u, -5, 78.6, 0.65, 376, 0.7, RIM)
    button(96, -46, 14, 8, AMBER)
    for z in (-82, -150, -176):
        button(96, z)
    # Beat FX screen, X-pad and illuminated routing keys.
    rect(159, 88, 80, 69, 57, 4, BLACK)
    rect(159, 89, 82.5, 58, 2, 1, (0.53, 0.12, 0.9))
    button(159, 39, 60, 12)
    for z, n in ((18, 3), (-25, 3), (-80, 4), (-97, 4)):
        for j in range(n):
            button(159 + (j - (n - 1) / 2) * 15, z, 10, 5, BLUE if z < 0 else RIM)
    disc(159, 0, 78, 8, 4, GREEN)
    disc(159, 0, 82, 7, 1, BLACK)
    disc(159, -195, 78, 11, 2, BLACK)
    disc(159, -195, 80, 9, 3, BLUE)
