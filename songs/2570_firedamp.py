"""Four safety lamps in a black pit. Butter-yellow wicks breathe in the silence.
The sung synth draws a pale tip out of one flame at a time. The kick pumps the
bellows, sub spreads along the floor grates and the snare tears a blue cap loose.
At ignition two fire fronts meet at the far roof joint and roll down into the pit.
The second burn starts at both front lamps, the third rolls back into their wicks."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lights", "artist": "The Prototypes", "bpm": 174.0, "seconds": 292}
SWATCHES = {"wick": "#ffb90a", "heart": "#fff585", "gas": "#1234ff",
            "flame": "#00cde7", "tip": "#baffff", "coal": "#da5403"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.30).T
    p = np.flatnonzero(cube.posts)
    # Number the wicks from left to right in pairs, front first.
    lamp = (x[p]>0).astype(int)+2*(z[p]<0)
    lane = g.lane[p].astype(np.float32)
    u = .5 + .5*y[p]
    rails = []
    for mask in (y>0, y<0):
        i = np.flatnonzero(mask & ~cube.posts)
        # Shortest of the two walks round the square from each front corner.
        left = 1 + (x[i]-z[i])*.5
        right = 1 - (x[i]+z[i])*.5
        along = np.where(abs(x[i]) < abs(z[i]), x[i], z[i])
        rails.append((i, left, right, abs(along), g.lane[i].astype(np.float32),
                      z[i]>.8, g.grain[i], cube.diagonals[i]))
    return dict(score=Score(), hero=Hero("lead", 305, 755), rails=rails, p=p, u=u,
                lamp=lamp, lane=lane, off=lane*6.28+lamp*1.7, t=0., kick=9.,
                snap=9., pick=0, notes=np.zeros(4, np.float32), beat=0, gas=0.)


def add(rgb, i, colour, amount):
    for k in range(3):
        rgb[i, k] += colour[k]*amount


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["hero"]
    s = a["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(t=0., kick=9., snap=9., pick=0, gas=0., beat=0)
        a["notes"].fill(0.)
    a["t"] += db
    if s.drop:
        a["beat"] = e.beats
    n = e.beats-a["beat"]
    block, scene = n//8, s.scene%4
    alive = min(1., 3.4*f.energy)
    burst = min(1., max(0., (11-s.since)/3))
    drive = max(s.drive, burst)
    a["snap"] = 0. if e.snap and a["snap"]>1.13 else a["snap"]+db
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+db
    a["notes"] *= np.exp(-db/.82)
    if h.note:
        a["pick"] = (a["pick"]+1)%4
        hand = int(h.pitch>.46) ^ (block%2)
        if a["pick"]%2:
            hand = 1-hand
        a["notes"][hand] = 1.
        a["notes"][3-hand] = .84
    aim = min(1., .13 + .62*drive + .21*h.held + .64*e.lift)
    a["gas"] += (aim-a["gas"])*(1-np.exp(-db/2.2))
    p, u, lane, lamp = a["p"], a["u"], a["lane"], a["lamp"]
    front = lamp<2
    t = a["t"]
    hot = a["notes"][lamp]
    # Each strip has its own tongue. The incandescent centre takes a kick
    # straight up the chimney while the colder outer strips lag behind.
    flicker = np.sin(a["off"] + t*3.4 + 1.1*np.sin(t*2.1-lamp))
    w = u - .094 - .009*flicker
    puff = np.exp(-a["kick"]*2.85)
    wick = .106+.035*lane+.016*flicker + (.09+.10*front)*puff*drive
    yellow = np.clip((wick-w)*62, 0, 1)*np.clip(w*50, 0, 1)
    add(rgb, p, c["wick"], yellow*(.79+.21*lane))
    add(rgb, p, c["heart"], yellow*np.clip((wick*.69-w)*60, 0, 1)*.62)
    # A column with a hollow neck, and blue cap that detaches on the crack.
    rank = ((lamp+block)%2==0)
    level = a["gas"]*(.21+.06*rank+.13*front) + .09*e.rumble
    if scene == 1:
        level *= .56 + .60*rank
    elif scene == 2:
        level *= .83 + .27*np.sin(t*1.57+lamp)
    elif scene == 3:
        level *= 1.18-.6*lane
    length = (.12+level+.23*hot+.065*flicker-.14*lane)
    crown = np.minimum(.83, np.maximum(wick+.055, length) + .24*burst + .19*e.lift)
    blue = np.clip((crown-w)*32, 0, 1)*np.clip((w-wick+.02)*35, 0, 1)
    hole = np.clip((abs(w-wick-.10)-.047)*55, 0, 1)
    add(rgb, p, c["gas"], blue*(.37+.49*drive+.23*burst)*hole*(front | (lane<.46)))
    add(rgb, p, c["flame"], blue*np.clip(1-(crown-w)*6, 0, 1)*(.47+.46*hot))
    plume = np.clip((.090-abs(u-.23-.72*a["snap"]+.07*lane))*38, 0, 1)
    add(rgb, p, c["flame"], plume*drive*(.43+.41*front)*(front | (lane>.6)))
    # Air comes in through slotted brass at the foot of each lamp.
    i, left, right, d, strip, near, grit, cross = a["rails"][1]
    slot = (near | (strip<.38)) * np.clip((np.sin(31*d + 2*strip + (block%2)*3.14)-.04)*4, 0, 1)
    inlet = np.clip((d-.92+.55*e.rumble+.17*near)*12, 0, 1)
    add(rgb, i, c["coal"], inlet*slot*(.45+.54*e.rumble)*drive)
    heel = np.clip((.22-abs(d-.83+1.70*a["kick"]))*14, 0, 1)
    add(rgb, i, c["wick"], heel*drive*(.32+.41*near)*(near | (strip>.76)))
    # Fire travels two edge lengths over the roof and recoils below.
    # In the long chorus, echoes of the ignition change direction every 8.
    for floor, (i, left, right, d, strip, near, grit, cross) in enumerate(a["rails"]):
        path = right if block%2 else left
        if s.drops == 2 or scene == 2:
            path = np.minimum(left, right)*1.33
        if s.drops >= 3 or scene == 3:
            path = 2-path
        if s.since < 999 and (s.storm > .57 or burst):
            age = s.since%8
            spread = age*.84+.47
            dist = 4.20-path if floor else path
            lag = spread-dist-.22*strip
            fire = np.clip(lag*13, 0, 1)*np.clip((1.08-lag)*2.6, 0, 1)
            add(rgb, i, c["gas"], fire*(.6+.45*burst))
            add(rgb, i, c["flame"], fire*np.clip(1.2-2*lag, 0, 1))
        if not floor:
            # Snare splits outwards from centre front, then answers in reverse.
            where = d if block%4<2 else 1-d
            lick = np.clip((.205-abs(where+.14*strip-a["snap"]*1.39))*9, 0, 1)
            add(rgb, i, c["flame"], lick*drive*(.35+.54*near)*(near | (strip<.42)))
            soot = (grit > .90-.12*e.air) & (cross | (d>.58))
            add(rgb, i, c["gas"], soot*e.air*(.3+.72*drive))
            if burst:
                add(rgb, i, c["gas"], (d>.66)*burst*(.43+.36*near)*(near | cross))
    dim = min(1., .24+.085*s.togo)
    rgb *= alive*s.light*dim*(1+.14*burst)*(1-.17*h.shine)
    # The lead speaks above the cap. The answering rear flame is shorter.
    lip = np.clip((.074-abs(w-crown))*45, 0, 1)
    add(rgb, p, c["tip"], lip*hot*(.74+.49*front)*s.hero_light*alive)
