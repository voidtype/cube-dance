"""Amygdala. A small red nucleus on each post flinches at different notes.
Four pale scars record the last four shocks. The alarm tears the nuclei
in two and sends their tips into the truss. The next alarm plays the scars
backwards, each one pulling the two halves across to a new height."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Amygdala", "artist": "Chords", "bpm": 174.0, "seconds": 320}
SWATCHES = {"vein": "#a00424", "alarm": "#ff0712", "nerve": "#ff4061", "shock": "#ffe3d5"}
KNOBS = {"reflex": Knob(1., .35, 1.5), "divide": Knob(1., .3, 1.3)}
PADS = {"alarm": Pad("fire", "alarm"), "recall": Pad("hold", "shock")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    post, corner = np.flatnonzero(cube.posts), np.flatnonzero(cube.corners)
    bars = []
    for upper in (False, True):
        i = np.flatnonzero(cube.rails & ((y > 0) == upper))
        across = abs(x[i]) < abs(z[i])
        u = np.where(across, x[i], z[i])
        bars.append((i, u, across, z[i] > 0, x[i] > 0))
    side = (x[post] > 0).astype(int)
    # The outer strand reaches the two pointed ends, inner strands the belly.
    taper = np.clip((abs(x[post])+abs(z[post])-1.65)*2.9, 0, 1)
    return dict(score=Score(), hero=Hero("lead", 328, 920), bars=bars,
                lobes=(post, y[post], side, z[post] > 0, taper),
                joint=(corner, x[corner]*y[corner] > 0, z[corner] > 0, cube.diagonals[corner]),
                pitch=np.array([.3, .7]), level=np.zeros(2), scars=np.zeros(4),
                side=0, last=.5, hit=9., kick=9., snap=9., tear=99., start=0, t=0.,
                history=[], recall=[], step=-1, low=0., phase=0., second=False)


def paint(rgb, ids, col, light):
    sel = np.flatnonzero(light > .009)
    k, v = ids[sel], light[sel]
    for ch in range(3):
        rgb[k, ch] += col[ch]*v


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead", 328, 920), history=[], recall=[], hit=9., kick=9.,
                  snap=9., tear=99., start=0, t=0., low=0., phase=0., second=False)
        st["level"][:] = st["scars"][:] = 0.
        st["pitch"][:] = [.3, .7]
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    st["t"] += b
    st["hit"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.15))
    st["level"] *= np.exp(-b/.58)
    st["scars"] *= np.exp(-b/6)
    if s.drop or f.pad["alarm"].pressed:
        if s.drop:
            st["second"] = s.drops >= 2 or bool(f.track and f.track.phrase and any(
                p.kind == "down" and p.time < (f.track.elapsed or 0) for p in f.track.phrases))
        st.update(tear=0., start=e.beats, step=-1, recall=st["history"][::-1])
        st["level"][:] = 1.
    t = st["t"]
    k, sn = st["kick"], st["snap"]
    st["tear"] += b
    age = st["tear"]
    flare = min(1., max(0., (10-age)/2))
    n = e.beats-st["start"]
    block, act = n//8, n//32 % 4
    # Both marked choruses are long, full-weight breaks. Keep the quiet
    # Up and Down passages distinct even when the listener has just started.
    part = f.track.phrase.kind if f.track and f.track.phrase else ""
    rest = part in ("up", "down", "intro", "outro")
    go = max(flare, s.drive*(.36 if rest else 1.), .82*s.storm if part == "chorus" else 0.)
    low = st["low"]
    st["phase"] += b*(.36+go*(.84+.68*low))
    second = st["second"]
    # A fresh pitch can arrive inside a held note without a gap.
    side = st["side"]
    if h.note or (h.on and st["hit"] > .32 and abs(h.pitch-st["last"]) > .175):
        side = 1-side if .27 < h.pitch < .73 else int(h.pitch >= .73)
        st.update(side=side, hit=0., last=h.pitch)
        st["pitch"][side], st["level"][side] = h.pitch, 1.
        st["history"] = (st["history"]+[(side, h.pitch)])[-4:]
        st["scars"][:-1] = st["scars"][1:]
        st["scars"][-1] = 1.
    if h.on:
        st["level"][side] = max(st["level"][side], .62*h.level)
    replay = (second and (flare or (block%4 == 3 and go > .5))) or f.pad["recall"].held
    if replay:
        slot = int(age*2) if flare else int(t*2)
        if slot != st["step"]:
            if slot%4 == 0 or not st["recall"]:
                st["recall"] = st["history"][::-1]
            if st["recall"]:
                j, pitch = st["recall"][slot%len(st["recall"])]
                st["pitch"][1-j], st["level"][1-j] = pitch, 1.
            st["step"] = slot

    # Bass flexes both lobes. A snap splits the membranes, then the
    # two tips spring back past their resting positions.
    i, y, side, front, taper = st["lobes"]
    phase = st["phase"]
    push = max(0., 1-k/1.1)
    twitch = np.sin(min(1., sn/.84)*np.pi)
    split = (.11 + .19*low + .14*twitch)*go
    if flare:
        split = .50+.12*np.sin(age*np.pi)
    if act == 1 and not flare:
        split *= .55
    apart = split*f.knob["divide"]
    if second or act == 2:
        apart = apart*np.where(side == block%2, 1.12, .54)
    level = st["level"][side].astype(np.float32)
    at = (st["pitch"][side].astype(np.float32)-.5)*(.69-.33*go)
    at += (.07+.12*go)*np.sin(phase+(side*2-1)*(1.5 if block%2 else .45))
    if act == 3:
        at *= np.where(side > 0, -1., 1.)
    centre = np.where(front, at, -at)
    d = abs(abs(y-centre)-apart)
    width = (.158+.038*go+.074*low+.055*level)*(.60+.49*taper)
    wall = np.clip((width-d)*36, 0, 1)
    weight = np.where(front, 1., .51*go*(side == (block%2)))
    paint(rgb, i, c["alarm"], wall*weight*(.49+.36*go+.22*push))
    paint(rgb, i, c["nerve"], (abs(width-d-.03)<.035)*weight*(.55+.42*twitch))
    scar = abs(y-centre) < .043+.03*level
    paint(rgb, i, c["vein"], scar*weight*.82*(go < .45))
    core = (d < width*.48)*front*(.11+.95*level)*f.knob["reflex"]

    # Bottom rail carries the kick out to both feet. A sharp transient
    # throws the roof sideways with a fork down the two depth beams.
    for top, (j, u, across, near, right) in enumerate(st["bars"]):
        span = np.where(across, abs(u), .5-.5*u)
        weight = np.where(across, np.where(near, 1., .42*go), .73*go)
        # Only the two nerves attached to the firing side conduct.
        weight *= np.where(across, near | (right == (block%2)), right == st["side"])
        if top:
            way = -1 if st["side"] ^ (block%2) else 1
            path = np.where(across, (1+way*u)*.5, .5-.5*u)
            streak = abs(path-1.42*sn)
            paint(rgb, j, c["nerve"], (streak < .18)*max(0., 1-sn)*weight*(.32+.78*go))
            paint(rgb, j, c["shock"], (streak < .085)*max(0., 1-sn)*weight*go)
            # Each new event pushes the previous three scars to the left.
            index = np.clip(((u+1)*2).astype(int), 0, 3)
            mark = abs(u-(index*.5-.75)) < .055+.09*st["scars"][index]
            paint(rgb, j, c["nerve"], mark*across*near*(.23+.62*st["scars"][index]))
        else:
            puck = abs(span-1.43*k) < .185
            paint(rgb, j, c["alarm"], puck*weight*(.35+.77*go)*max(0., 1-k))
        # A bundle of interrupted nerve fibres ties the two lobes together.
        count = (2, 3, 1, 4)[act]
        wave = np.sin(span*count*np.pi-phase*(1 if top else -1)+right*(block%2)*1.7)
        vein = (wave > .74-.32*low-.06*flare)
        paint(rgb, j, c["vein"], vein*weight*(.32+.63*go+.25*low))
        if flare:
            tear = abs(span-(.5+.48*np.cos(age*np.pi*(2 if second else 1)+top*np.pi)))
            paint(rgb, j, c["nerve"], (tear < .155)*weight*flare)
    j, diag, near, cross = st["joint"]
    select = (diag == bool((n//2)%2)) if not second else (diag == bool(st["side"]))
    paint(rgb, j, c["alarm"], near*(select | cross)*go*(.34+.53*low+.23*push))
    paint(rgb, j, c["nerve"], (cross ^ select)*near*flare*.77)
    hold = .18+.82*min(1., max(0., s.togo/8))
    rgb *= s.light*hold*(.75+.25*go)
    paint(rgb, i, c["shock"], core*s.hero_light*(.48+.52*hold))
    rgb *= min(1., .22+3.5*f.energy)
