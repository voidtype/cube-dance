"""Warrior's Dance under a black light. Two ranks of enamel shields march up
the front uprights. The kicks strike the bosses, the snare knocks chips down
the flanks and every stab hurls a silver spear over the battleground.
When the sub cuts out they crouch. Its return locks them into a vault, the
two lines fighting for the keystone above and below. At the next charge the
vault twists apart and the captains exchange sides under cover of spears."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Warrior's Dance (South Central Remix)", "artist": "The Prodigy", "bpm": 128.0, "seconds": 342}
SWATCHES = {"carmine": "#ff0529", "blue": "#005aff", "silver": "#c0faff", "spark": "#ff7032"}
KNOBS = {"stride": Knob(1, .4, 1.6), "lance": Knob(1, .5, 1.8)}
PADS = {"volley": Pad("fire", "silver"), "breach": Pad("hold", "carmine")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # Each rank has a vertical spine and two arms that hinge out from it.
    spine = cube.posts | cube.corners
    cross = cube.rails & (abs(x) < abs(z))
    sky = np.flatnonzero((z > .76) & ((y > .76) | cube.posts))
    arch = np.where(cube.posts, np.sign(x)*(2-y), x)
    return dict(hero=Hero("stab", 420, 1900), score=Score(), x=x, y=y, z=z,
                spine=spine, cross=cross, side=cube.rails & ~cross,
                front=z>.75, high=y>0, sky=sky, arch=arch[sky], grain=cube.rng.random(cube.n),
                step=0., count=0, side_hit=1, recoil=0., smash=9., toss=1, spears=[],
                age=99., rounds=0, low=0., peak=.001, hush=0., seam=0., start=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",420,1900), step=0., count=0, recoil=0., smash=9.,
                 spears=[], age=99., rounds=0, low=0., peak=.001, hush=0., seam=0., start=0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    # Catch the short sub breaks as well as a chorus marked by the deck.
    wave = f.audio.wave
    low = e.rumble
    if wave is not None and len(wave) >= 64:
        a = np.cumsum(np.mean(wave,axis=1), dtype=np.float64)
        size = len(a)//6
        low = np.sqrt(np.mean(((a[size:]-a[:-size])/size)**2))
    v["low"] = max(low, v["low"]*np.exp(-b/.32))
    v["peak"] = max(.001, v["low"], v["peak"]*np.exp(-b/38))
    sub = v["low"]/v["peak"]
    v["age"] += b
    charge = (s.drop and v["age"]>19) or (v["hush"]>3 and sub>.42 and v["age"]>16 and f.energy>.12)
    if sub < .24:
        v["hush"] += b
    elif sub > .42:
        v["hush"] = 0.
    if charge:
        v.update(age=0., rounds=v["rounds"]+1, start=e.beats, seam=0., step=0., count=0)
    age = v["age"]
    n = e.beats-v["start"]
    twist = v["rounds"]>0 and v["rounds"]%2 == 0
    act = (n//32 + int(twist))%3
    clash = np.clip((13-age)/2,0,1)
    weight = max(s.drive, clash)
    quiet = min(1., v["hush"]/2)
    v["smash"] = 0. if e.snap or charge else v["smash"]+b
    if e.kick or charge:
        v["count"] += 1
        v["side_hit"] *= -1
        v["recoil"] = 1.
    v["recoil"] *= np.exp(-b/.36)
    push = v["side_hit"]
    v["step"] += (v["count"]-v["step"])*(1-np.exp(-b/.16))
    step = v["step"]*f.knob["stride"]
    aim = push*(.18+.45*e.rumble)
    if act == 2:
        aim = .72*np.sin(.78*step)
    if f.pad["breach"].held:
        aim = .96
    v["seam"] += (aim-v["seam"])*(1-np.exp(-b/.14))
    x,y,z = v["x"],v["y"],v["z"]
    front, spine, cross = v["front"],v["spine"],v["cross"]
    seam = v["seam"] * (np.sign(y) if twist != bool(n//16%2) else 1)
    gap = (.75-.40*weight + .42*quiet)*(1-clash)
    if act==1 and not clash and n%4 in (1,2):
        gap += .27
    reach = abs(x-seam)-gap
    left = np.where(cross, x<seam, x<0)
    hit = (left == (push<0))*v["recoil"]
    # Long shields with a round boss and a narrow band just inside each rim.
    pace = .25 if n//8%2 else .5
    slope = 1 if act==0 else np.sign(x)
    row = (1.58+.34*(act==2))*y - slope*pace*step
    cell = np.where(spine, row, np.where(cross, 1.7*reach, 1.65*z-.42*step*np.sign(y)))
    ring = abs(cell-np.rint(cell))
    boss = ring < .052+.062*hit
    paint = ring < .164+.078*e.rumble+.05*clash
    rim = (ring>.316)&(ring<.352)&front&(spine | (clash>.1))
    # On the flanks the bass brings up a reserve line. The rear always
    # keeps an open file through which the front silhouettes can be read.
    shown = np.where(spine, front | ((y*push>0)&(x*push<0)&(weight>.42)),
                     np.where(cross, (reach>0)&(front | (clash>.1)),
                              (z > .68-.91*e.rumble-.55*clash)&(weight>.34)))
    depth = np.where(front,1.,np.where(z<-.76,.32,.61))
    power = shown*depth*(.40+.27*weight+.32*clash+.35*hit)
    power *= 1-.27*h.level
    flame = paint*power
    metal = (rim*(.48+.46*hit)+boss*(.32+.65*hit))*power
    # The two keystones squeeze the remaining gap out of the arch.
    lock = cross & front & (abs(x-seam)<(.067+.12*clash+.08*e.rumble))
    metal += lock*(.35+.56*clash+.21*v["recoil"])*(gap<.38)
    travel = np.where(spine, 1-y*push, 1-z)
    chip = (abs(travel-2.55*v["smash"])<.245)&(v["side"]|(spine & front))
    scale = np.column_stack((flame*left, flame*~left, metal,
                             chip*(v["grain"]>.29)*(.35+.6*weight)))
    rgb += scale.astype(np.float32) @ np.stack((c["carmine"],c["blue"],c["silver"],c["spark"]))
    rgb *= s.light*(1-.62*quiet)*(1-.38*clash*np.clip((5-age)/3,0,1))*(.24+.76*np.clip(s.togo/8,0,1))

    # The high spear goes on over the parapet and down the opposite post.
    # On a breach both sides throw together. Each attack gets its own head.
    if h.note or charge or f.pad["volley"].pressed:
        v["toss"] *= -1
        for sign in ((1,-1) if charge or f.pad["volley"].pressed else (v["toss"],)):
            v["spears"].append([0.,sign,2.4+.86*h.pitch+.62*weight])
    v["spears"] = [p for p in v["spears"] if p[0]<4.9][-6:]
    for p in v["spears"]:
        p[0] += b*p[2]
        d = (p[0]-.82-p[1]*v["arch"])/f.knob["lance"]
        shaft = (d>0)&(d<.78)
        lit = shaft*(.28+.9*(d<.19)+.32*(d>.67))
        rgb[v["sky"]] += c["silver"]*(lit*s.hero_light*(1-.53*quiet))[:,None]
    rgb *= min(1.,.12+3*f.energy)
