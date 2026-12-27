"""Supersonic. A steel nozzle spits a ragged peach plume across the front.
The bass opens the throat and straightens the flame into lilac. Each syllable
pinches the line of gold shock diamonds and strikes one of them white.
At Mach one nine diamonds lock in place, two black creases peel back the air
and the far end catches fire. The second pass fires both engines nose to nose.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Supersonic", "artist": "it's murph, Nonô, Jimmy James", "bpm": 124.0, "seconds": 188}
SWATCHES = {"steel": "#738dff", "peach": "#ff6338", "jet": "#a037ff", "gold": "#ffbb36", "core": "#fff6cd"}
KNOBS = {"throttle": Knob(1, .5, 1.55), "spacing": Knob(1, .72, 1.32)}
PADS = {"sonic boom": Pad("fire", "core"), "twin jets": Pad("toggle", "jet")}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    jet = cube.rails & (abs(x) < abs(z)) & (z>0)
    sides = cube.rails & (abs(x)>abs(z)) & (abs(x)>.93)
    r = np.flatnonzero(((cube.posts | cube.corners) & (z>0)) | sides)
    j = np.flatnonzero(jet)
    # Four sides of a nozzle, measured from the middle of its front upright.
    v, w = y[r], z[r]
    loop = np.where(abs(v) < abs(w), np.where(w > 0, v, 4-v),
                    np.where(v > 0, 2-w, 6+w)) / 8
    return dict(score=Score(), hero=Hero("voice", 300, 900), j=j, r=r,
                x=x[j]/(2.01*abs(x[j]).max())+.5, high=y[j]>0, front=z[j]>0,
                lane=g.lane[j].astype(np.float32), bevel=(abs(y[j])+abs(z[j])-1.82)*2,
                angle=(loop*6.283185).astype(np.float32), right=x[r]>0,
                sight=np.clip(.55+.56*w, .085, 1), post=cube.posts[r] & (w>0), y=v, seam=abs(v)+.37*(1-w),
                rim=(abs(x[r])>.925), diag=cube.diagonals[r],
                time=0., kick=8., clap=8., boom=99., note=8., pitch=.5, call=0,
                pressure=0., turn=0., start=0, count=0)


def add(rgb, ids, col, light):
    q = np.flatnonzero(light > .01)
    i, value = ids[q], light[q].astype(np.float32)
    for k in range(3):
        rgb[i,k] += col[k]*value


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(kick=8., clap=8., boom=99., note=8., pressure=0., start=0)
    h = a["hero"]
    s = a["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    a["time"] += b
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["clap"] = 0. if e.snap else a["clap"]+b
    a["boom"] = 0. if s.drop or f.pad["sonic boom"].pressed else a["boom"]+b
    a["note"] += b
    if s.drop:
        a.update(start=e.beats, count=s.drops)
        if f.track and f.track.phrase:
            a["count"] = sum(p.kind == "chorus" and (i == 0 or f.track.phrases[i-1].kind != "chorus")
                             for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    if h.note:
        a.update(call=a["call"]+1, note=0., pitch=h.pitch)
    n, t, boom = e.beats-a["start"], a["time"], a["boom"]
    kick, clap = a["kick"], a["clap"]
    strike = np.exp(-a["note"]/.38)
    burst = min(1., max(0., (10-s.since)/2))
    drive = max(s.drive, burst)
    hot = max(burst, s.storm if s.drops else 0., max(0., 1-boom/3))
    twin = (a["count"] > 1 and hot > .52) ^ f.pad["twin jets"].active
    flip = bool((n//16+s.scene)%2) and not burst and drive > .4
    a["pressure"] += (e.rumble-a["pressure"])*(1-np.exp(-b/.16))
    bass = a["pressure"]
    lock = min(1., .42*drive + .45*e.lift + .73*hot + .26*bass)
    a["turn"] += b*(.28+1.1*drive+.82*bass)*(-1 if n//8%2 else 1)
    dim = .2+.8*min(1., max(0., s.togo/8))
    # A contracting steel iris. Six iridescent vanes open under low pressure.
    r, theta = a["r"], a["angle"]
    active = a["right"] == flip
    power = np.where(active | twin, 1., .08+.45*drive+.38*hot)
    angle = theta*np.where(active, 1., -1.) + a["turn"]
    blades = np.cos((4 if s.scene%2 else 6)*angle)
    mouth = (blades > .71-.43*bass-.21*hot) & (a["rim"] | a["diag"])
    weight = power*a["sight"]
    add(rgb,r,c["steel"], mouth*weight*(.55+.28*drive+.25*e.thump))
    add(rgb,r,c["jet"], (blades < -.84)*~a["rim"]*weight*(.28+.7*bass))
    # Compression leaves the centre of each post on a kick. The clap tears
    # open the opposite lip and runs right round both depth beams.
    d = a["seam"]
    wave = np.clip(1.4-abs(d-2.2*kick)*5.7,0,1)
    add(rgb,r,c["peach"], wave*(.1+.72*drive)*a["sight"]*(.62+.38*active))
    cut = np.clip(1.7-abs(d-1.68+1.94*clap)*7,0,1)
    add(rgb,r,c["gold"], cut*(.18+.47*drive)*a["sight"]*(1-.48*active))
    if boom < 2.6:
        fold = d - np.where(active, .06, .64) - boom*.81
        rgb[r] *= np.clip((abs(fold)-.14)*14,0,1)[:,None]
        add(rgb,r,c["core"], (abs(fold-.24)<.095)*a["sight"]*.9)
        add(rgb,r,c["jet"], (fold<-.18)*mouth*a["sight"]*.6)
    if twin:
        # Deflect the exhaust up and down the two front posts. Twin trains
        # converge at the waist and leave a black break at the collision.
        v = abs(a["y"])*4.3 + .14*strike
        teeth = (abs(v-np.rint(v)) < .28) & a["post"] & (v>.6)
        rgb[r] *= np.where(a["post"], .25, 1.).astype(np.float32)[:,None]
        add(rgb,r,c["gold"], teeth*(.61+.32*strike))
        add(rgb,r,c["core"], teeth*(abs(v-1)<.3)*(.33+.52*e.thump))
    rgb *= s.light*dim

    # The four trusses are parallel cuts through the exhaust. Each rod
    # has a different flame length until the shock train forms.
    j, top, front = a["j"], a["high"], a["front"]
    u = a["x"]
    if flip:
        u = 1-u
    if twin:
        u = np.minimum(u,1-u)*2
    wavering = np.sin(8*a["lane"]+t*3.8-6*u)*.13+.085*np.sin(9*t+18*a["lane"])
    length = (.38+.19*drive+.23*bass+.23*e.lift+.5*hot+(1-lock)*wavering)*f.knob["throttle"]
    flame = np.clip((length-u)*16,0,1)
    beam = np.where(front,1.,.16+.36*drive+.29*hot)*np.where(top == bool(n//8%2),1.,.6+.4*hot)
    cells = 2.5 if twin else 9 if hot>.64 else 2+min(3,s.opened//16)
    interval = f.knob["spacing"]*(1+.125*strike*(1 if a["call"]%2 else -1))
    pos = u*cells/interval
    dist = abs(pos-np.floor(pos)-.5)+abs(a["bevel"])*.32
    jewel = np.clip((.26+.082*lock-dist)*12,0,1)*flame
    trench = np.abs(u-1.56*kick-.19*a["bevel"])
    spear = (a["lane"]<.29+.16*lock) | (trench<.17)
    add(rgb,j,c["peach"]*(1-lock)+c["jet"]*lock,
        flame*beam*spear*(.56+.29*drive+.26*hot)*(1-.83*jewel)*s.light*dim)
    add(rgb,j,c["peach"], (trench<.115)*beam*(.4+.52*drive)*s.light*dim)
    add(rgb,j,c["gold"], jewel*beam*(.26+.38*lock+.34*hot)*s.light*dim)
    chosen = abs(np.floor(pos)-np.floor(a["pitch"]*cells*.9)) < .5
    note = (chosen | (top == bool(a["call"]%2)))*front
    add(rgb,j,c["core"], jewel*note*(.22*h.level+.94*strike)*s.hero_light*dim**.55)
    rgb *= min(1.,.24+3*f.energy)
