"""Kernkraft as a chain reaction in a blocky old arcade display. Each synth attack
splits a sulphur block at the height of its note, leaving a glowing isotope behind.
Blue impacts travel out of the floor and orange debris flies off the roof. In the
break only a pair of atoms drift apart. At critical mass all eight corners emit
rays, then the second reaction folds back in and splits the daughters too."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kernkraft 400", "artist": "Zombie Nation", "bpm": 140.08, "seconds": 285}
SWATCHES = {"ion": "#133dff", "arc": "#00b9ff", "atom": "#ffee16",
            "core": "#ffffad", "shard": "#ffb000"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    axis = np.argmin(np.abs(cube.xyz), axis=1)
    # Unroll the front square into four units, zero in the middle of the right post.
    face = np.flatnonzero((z > .79) & ((axis != 2) | g.corner))
    u = np.where(axis == 1, np.where(x > 0, y*.5, 2-y*.5),
                 np.where(y > 0, 1-x*.5, 3+x*.5))[face] % 4
    arm = g.arm.astype(np.float32)
    side = np.sign(x)
    floor = np.flatnonzero((y < 0) & ((axis != 1) | g.corner))
    roof = np.flatnonzero((y > 0) & ((axis != 1) | g.corner))
    return dict(score=Score(), hero=Hero("lead", 300, 1000), face=face, u=u,
                arm=arm, side=side, upper=y > 0, depth=np.where(z > 0, 1, .56).astype(np.float32),
                floor=floor, roof=roof, short=False, diagonal=cube.diagonals,
                ribs=(axis == 2), time=0., kick=9., clap=9., flip=1,
                notes=[], pitch=.5, n=0, bass=0., base=0)


def add(rgb, c, amount, indices=None):
    a = np.flatnonzero(amount > .012)
    if a.size:
        rgb[a if indices is None else indices[a]] += c * amount[a, None]


def band(x, w):
    return np.clip((w - np.abs(x))*38 + .5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(notes=[], kick=9., clap=9., n=0, bass=0., base=0, time=0., hero=Hero("lead", 300, 1000))
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        st["base"] = e.beats
        st["notes"].clear()
        st["short"] = bool(f.track and (f.track.next_phrase_in or 99) < 24*s.span)
    b = e.beats - st["base"]
    turn = b//8 % 2
    pair = b//16 % 2
    act = (s.scene + s.drops) % 4
    second = s.drops >= 2 or st['short']
    blast = np.clip((10-s.since)/2, 0, 1)
    drive = max(s.drive, blast)
    st["time"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + dt
    st["clap"] = 0. if e.snap else st["clap"] + dt
    if e.snap:
        st["flip"] *= -1
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.14))
    bass = st["bass"]
    arm, side, upper = st["arm"], st["side"], st["upper"]
    depth = st["depth"]
    k, clap = st["kick"], st["clap"]

    # Kick starts at the two feet. Rays are split by a black slot after the impact.
    if k < 1.05:
        d = arm - (.09 + 1.14*k)
        tilt = np.where(side == (1 if turn else -1), 1., .56) if act in (0, 2) else 1.
        shock = band(d, .14) + .56*band(d+.32, .034)*pair
        add(rgb, c["arc"], shock * (~upper) * depth * tilt * min(1., (1.05-k)*4)*(.3+.7*drive))

    # The bass pulls a notched mass out of the middle of each lower beam.
    idx = st["floor"]
    gap = 1-arm[idx]
    lobe = .055 + .29*bass
    if pair:
        gap = np.abs(gap-.39)
        lobe *= .63
    field = band(gap, lobe) * (1-.96*band(gap-.64*lobe, .037))
    add(rgb, c["ion"], field * (.32+.64*bass) * (.3+.7*drive), idx)

    # Air opens the teeth of a comb between beats. A clap knocks a cap off
    # one side and sends two different sizes of fragment across the roof.
    idx = st["roof"]
    phase = f.audio.beat
    teeth = np.cos((5+2*pair)*np.pi*arm[idx] + turn*np.pi) > .23
    hat = max(0., 1-abs(phase-.51)*5.3)*min(1., 3*e.air)
    add(rgb, c["atom"], teeth*(.16*e.air+.83*hat)*depth[idx], idx)
    if clap < .87:
        gap = arm - .14 - 1.27*clap
        hit = band(gap, .145) + .64*band(gap+.36, .045)*turn
        shard = np.where((side == st["flip"]) | pair, 1., .08)
        add(rgb, c["shard"], hit * upper * shard * (.44+.56*drive)*min(1., (.87-clap)*4))

    # Secondary particles in the depth beams, reversing after each eight.
    wave = .52+.27*np.sin(np.pi*(st["time"]/(2 if act == 0 else 1)+side*.45+turn))
    add(rgb, c["ion"], band(arm-wave, .092+.055*bass)*st["ribs"]*drive*.72)
    if blast > 0:
        distance = 1-arm if second else arm
        shells = band(distance-.62-.20*np.sin(s.since*np.pi), .105)
        if not second:
            shells += band(distance-.18, .092) * (side == np.where(upper, 1, -1))
        add(rgb, c["shard"] if second else c["arc"], shells*blast*.65*depth)
        add(rgb, c["atom"], st["diagonal"] * (.72*blast) * (upper if second else ~upper))
    build = .24+.76*min(1., max(0., s.togo/8))
    rgb *= s.light * build * (1-.23*h.level)

    # A nucleus on each front post. A new pitch can articulate a legato note.
    step = abs(h.pitch-st["pitch"]) > .19 and h.on and h.level > .46
    if h.note or step and (not st["notes"] or st["notes"][-1][0] > .26):
        st["n"] += 1
        st["pitch"] = h.pitch
        st["notes"] = st["notes"][-1:] + [[0., round((h.pitch-.42)*6)*.105, (st["n"]+turn)%2]]
    u = st["u"]
    rest = .23*np.sin(st["time"]*np.pi/5)
    idle = band(np.abs(u-2)-2+abs(rest), .066) + band(np.abs(u-2)-abs(rest), .066)
    add(rgb, c["atom"], idle*(.43*(1-h.shine))*s.hero_light, st["face"])
    for note in st["notes"]:
        age, pos, swap = note
        note[0] += dt
        newest = note is st["notes"][-1]
        sustain = h.level if newest else 0.
        power = max(sustain, np.exp(-age/.45))
        if power < .04:
            continue
        # Mirror the two reactions, or turn one upside down.
        sep = min(1.25, age*(.45+.80*drive)) + .035
        if second and pair:
            sep = abs(.76-sep)
        u1 = np.abs(u-pos)
        left = np.abs(u-2+(pos if act != 3 else -pos))
        right = np.minimum(u1, 4-u1)
        main, echo = (left, right) if swap else (right, left)
        d = np.minimum(np.abs(main-sep), np.abs(echo-sep) + .038*(1-pair))
        light = power*s.hero_light*(.57+.43*build)
        daughter = band(d, .088+.019*drive)
        if (second or act == 2) and newest and age < .56:
            daughter += .61*band(d-.20, .03)
        add(rgb, c["core"] if age < .14 else c["atom"], daughter*light, st["face"])
        add(rgb, c["shard"], band(main, .09)*light*.76, st["face"])
    st["notes"] = [v for v in st["notes"] if v[0] < 1.52 or v is st["notes"][-1] and h.on]
    rgb *= min(1., .18+f.energy*3)
