"""Airbag as a crash test in two exposures. The chopped drums buckle the sled
under a pair of yellow targets. Guitar notes wrench the shoulders up and down,
with a cyan afterimage at the snare. Alone in the quiet the double barely
moves. On impact the dummy folds down and the double sails over the roof.
Next time one half of the film runs backwards, putting the body back together.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Airbag - Remastered", "artist": "Radiohead", "bpm": 167.64, "seconds": 283}
SWATCHES = {"test": "#ffbb02", "belt": "#ff4009", "ghost": "#00dfd4", "glint": "#dcfffa"}
KNOBS = {"recoil": Knob(1, .3, 1.6), "exposure": Knob(1, .25, 1.6)}
PADS = {"impact": Pad("fire", "belt"), "double": Pad("hold", "ghost")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    across = np.abs(x) < np.abs(z)
    # Two continuous strips from the centre of the bumper, up to the roof.
    path = np.where(cube.posts, 2+y, np.where(y<0, abs(x), 4-abs(x)))
    path[cube.corners] = np.where(y[cube.corners]>0, 3, 1)
    face = (cube.posts | cube.corners | across) & (z>0)
    front = np.flatnonzero(face)
    track = np.flatnonzero(cube.rails & ~across)
    rear = np.flatnonzero(~face & (cube.posts | across))
    return dict(score=Score(), hero=Hero("lead", 355, 865),
                front=front, u=path[front], sign=np.sign(x[front]),
                lane=abs(x[front])+abs(y[front])+abs(z[front])-np.minimum(abs(x[front]),abs(y[front]))>1.88,
                track=track, z=z[track], upper=y[track]>0, side=np.sign(x[track]),
                rear=rear, r=path[rear], clock=0., hit=9., snap=9., release=99.,
                turn=1, pitch=.45, note=9., shoulder=2., bass=0., shift=0., count=0)


def paint(rgb, ids, tone, value):
    j = np.flatnonzero(value > .006)
    rgb[ids[j]] += value[j,None]*tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hit=9., snap=9., release=99., note=9., shoulder=2., bass=0.,
                 count=0, reel=1, hero=Hero("lead",355,865))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["note"] += b
    v["release"] += b
    v["hit"] = 0. if e.kick else v["hit"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop or f.pad["impact"].pressed:
        v.update(release=0., hit=0., snap=0., count=e.beats)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.3):
        v.update(note=0., turn=-v["turn"], pitch=h.pitch)
    t, age = v["clock"], v["release"]
    n = e.beats-v["count"]
    act = (n//32+s.drops)%4
    way = 1-2*(n//8%2)
    # Recover which reel is playing even when cued into the second verse.
    if s.drop:
        v["reel"] = s.drops
    if s.drop and f.track and f.track.phrase:
        v["reel"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                        for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    reverse = v.get("reel",s.drops)%2==0 and s.drops>0
    throw = max(0.,min(1.,(12-age)/3))
    drive = max(throw, s.drive, .58*min(1.,e.rumble+e.crack))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.21))
    low = v["bass"]
    v["shift"] += b*(.055+drive*(.14+.52*low))
    punch = np.exp(-v["hit"]/.58)
    clap = np.exp(-v["snap"]/.62)
    live = min(1., .17+3*f.energy)
    build = min(1.,max(0.,s.togo/8))
    power = live*s.light*(.26+.74*build)*(.78+.35*throw)

    # Crash sled. Side rulers compress in the bass, telescope towards the
    # audience on a kick. The snare tears their top halves back off.
    i, z, up = v["track"], v["z"], v["upper"]
    pull = np.where(up, clap, punch)
    bend = .33*pull*f.knob["recoil"]
    mark = (z-bend)*(1.6+1.25*low)+v["shift"]*np.where(up,-1,1)
    if act==2:
        mark += v["side"]*.21
    stripe = np.abs(mark-np.rint(mark)) < (.07+.042*drive)
    front = np.clip(.76+.37*z,0,1)
    active = np.where(up, .24+.78*clap, .49+.48*punch)
    paint(rgb,i,c["belt"],stripe*active*power*(.28+.72*drive)*front*(1-.8*throw))
    ripple = np.abs(z-np.where(up,1.-2.1*v["snap"],2.3*v["hit"]-1.))
    paint(rgb,i,c["test"],(ripple<.17)*power*(.32+.68*drive))
    if throw:
        # The second exposure runs off the windscreen onto the roof.
        fly = (age*1.06+z+.26*v["side"]*reverse)%2.6
        paint(rgb,i,c["ghost"],up*(fly<1.15)*throw*power)

    i, u, side = v["front"], v["u"], v["sign"]
    # The floor crushes at the centre, then creases bend up both posts.
    distance = np.abs(u-(.16+1.15*punch))
    crease = np.abs(u-(.32+.48*low)) < .12+.15*low
    paint(rgb,i,c["belt"],crease*power*(.26+.72*low))
    paint(rgb,i,c["belt"],(distance<.205)*power*(.49+.66*drive)*(.24+.76*punch**.4))
    scar = np.abs(u-(3.86-1.78*min(1.,v["snap"])))
    paint(rgb,i,c["ghost"],(scar<.24)*clap**.55*power)
    # Fainter registration marks on the film behind the dummy
    r = v["r"]
    twin = np.abs(r-(2+.77*np.sin(.42*t)+.48*clap))
    paint(rgb,v["rear"],c["ghost"],((twin<.245) | ((abs(twin-1.18)<.105) & (throw>.3)))*
          power*(.14+.31*drive+.44*throw)*f.knob["exposure"])

    # Targets are split across the inside and outside rods. Pitch picks
    # height, each fresh attack swaps which shoulder is thrown forward.
    voice = max(h.level,np.exp(-v["note"]/.44))
    goal = 1.49+1.15*v["pitch"]+.22*np.sin(t*.39)
    v["shoulder"] += (goal-v["shoulder"])*(1-np.exp(-b/.17))
    offset = (.17+.38*voice)*v["turn"]*side
    if act==1:
        offset += .42*np.sin(.75*t)*side
    elif act==2:
        offset *= -way*.42
    elif act==3:
        offset += side*.46*(1-2*low)
    shoulder = v["shoulder"]+offset+.32*punch*f.knob["recoil"]
    # The body goes down while the ghost goes up. On the second crash,
    # opposing sides converge instead. Each new bar replays the impact.
    arc = 1-(1-min(1.,(age%4)/3.7))**2
    polarity = side if reverse else 1.
    fall = (1.17*arc+.37)*throw*polarity
    body = shoulder*(1-throw)+2*throw-fall
    spirit = shoulder*(1-throw)+2*throw+fall+side*way*(.22+.53*clap)*(1-throw)
    gap = abs(u-spirit)
    ghost = max(throw, .85*clap, float(f.pad["double"].held), .28*(1-drive))
    halo = ((gap<.155+.22*throw) | (abs(gap-.64)<.058))
    paint(rgb,i,c["ghost"],halo*ghost*power*f.knob["exposure"])
    paint(rgb,i,c["glint"],(gap<.13)*ghost*power)
    d = u-body
    radius = .272+.073*drive+.075*voice
    quarters = ((d>0) ^ v["lane"] ^ (v["turn"]>0))
    target = (abs(d)<radius)*np.where(quarters,1.,0.)
    rim = abs(abs(d)-radius)<.052
    strength = s.hero_light*live*(.45+.55*build)
    paint(rgb,i,c["test"],np.maximum(target,rim)*strength*(.57+.62*voice))
    paint(rgb,i,c["glint"],(abs(d)<.064)*strength*(.32+.82*voice))

    # A short shutter exposure softens abrupt cuts when both targets
    # cross the laced corners. Keep the impact frame sharp.
    if f.discontinuity or s.drop or "film" not in v:
        v["film"] = rgb.copy()
    else:
        film = v["film"]
        film += (rgb-film)*(1-np.exp(-b/.145))
        rgb[:] = film
        rgb[rgb < .042] = 0
