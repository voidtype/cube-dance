"""Waiting for fine weather. Two paper dolls on strings under a rainy eave.
Riya raises a pearl head on each syllable, and the snare blows the pleats out.
A kick disturbs the reflection below. At the drop they haul the morning up
out of the puddle. Next time the reflections take over and it rains upwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Waiting On (feat. Riya)", "artist": "Tokyo Prose", "bpm": 172.0, "seconds": 320}
SWATCHES = {"rain": "#3451ff", "mist": "#51caff", "sun": "#ff8431",
            "paper": "#fff3dc", "bow": "#ff315e"}
KNOBS = {"wind": Knob(1, 0, 2), "hem": Knob(1, .45, 1.45)}
PADS = {"tug": Pad("fire", "paper"), "updraft": Pad("hold", "mist")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Cloth hangs in four folds, each cut to a different length.
    i = np.flatnonzero(cube.posts & (z>0))
    lane = (.52*np.sign(x[i])*(abs(x[i])-.92)*10 + (abs(z[i])-.92)*6).astype(np.float32)
    rails = np.flatnonzero(cube.rails & (z>-.05))
    u = np.where(abs(x)<abs(z), x, z)[rails]
    return dict(hero=Hero("voice", 307, 930), score=Score(), x=x, y=y, z=z, i=i,
                lane=lane, rails=rails, u=u, trim=np.flatnonzero(cube.corners & (z>0)),
                outside=(abs(x[i])+abs(z[i])>1.91),
                drop=g.lane[i].astype(np.float32), grain=g.grain,
                hand=1, lifts=np.zeros(2), wind=0., rain=0., splash=9., gust=9.,
                t=0., start=0, low=0., morning=0., turn=1, chorus=0)


def paint(rgb,i,tone,value):
    j = np.flatnonzero(value>.035)
    if len(j):
        rgb[i[j]] += value[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",307,930), splash=9., gust=9., low=0., morning=0., start=0, chorus=0)
        v["lifts"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,chorus=s.drops)
        if f.track and f.track.phrase:
            v["chorus"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    act = s.scene%4
    flood = min(1.,max(0.,(12-s.since)/3))
    go = max(flood,s.drive)
    v["t"] += b
    t = v["t"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.24))
    low = v["low"]
    v["morning"] += (float(s.storm>.55 and s.calm<5)-v["morning"])*(1-np.exp(-b/2))
    sun = max(v["morning"],flood)
    flip = -1 if (v["chorus"]>=2 and sun>.5) ^ f.pad["updraft"].held else 1
    v["rain"] += flip*b*(.33+.62*go+.3*e.air)
    v["splash"] = 0. if e.kick or s.drop else v["splash"]+b
    v["gust"] = 0. if e.snap or s.drop else v["gust"]+b
    if e.snap:
        v["turn"] *= -1
    gust = np.exp(-v["gust"]/.47)
    v["wind"] += (v["turn"]*gust-v["wind"])*(1-np.exp(-b/.085))
    v["lifts"] *= np.exp(-b/.74)
    if h.note or f.pad["tug"].pressed:
        v["hand"] ^= 1
        v["lifts"][v["hand"]] = 1.
        if n//8%2 and go>.5 or f.pad["tug"].pressed:
            v["lifts"][:] = 1.
    # Rain falls at a different pace down every wire. On the snare,
    # a gust also plucks alternate lengths of the eave like a harp.
    i = v["i"]
    y,x,z = v["y"][i]*flip,v["x"][i],v["z"][i]
    lane = v["lane"]
    d = y*flip*1.85+v["rain"]*(.88+.34*v["drop"])+v["drop"]*7
    tail = d-np.floor(d)
    paint(rgb,i,c["rain"], np.clip(1-tail/(.112+.06*go),0,1)*(.46+.42*go))
    paint(rgb,i,c["mist"], (tail<.031)*(.34+.45*e.air))
    j,u = v["rails"],v["u"]
    roof = v["y"][j]*flip>0
    depth = np.where(v["z"][j]>.7,1.,.46).astype(np.float32)
    beat = v["splash"]
    # Two ripples run away from the foot of each doll, then fold back.
    q = abs(u) if act!=2 else abs(u-.27*v["turn"])
    run = abs(1.-(beat*1.52)%2)
    rim = np.clip((.17-abs(q-run))*14,0,1)*max(0.,1-beat/1.3)
    tide = np.cos(7*u+2*t+v["z"][j]*3)
    pool = (tide > .76-.38*low)*(.45+.42*low)
    wet = c["rain"]*(1-sun)+c["sun"]*sun
    paint(rgb,j,wet, (~roof)*pool*depth*(.58+.42*go))
    paint(rgb,j,c["mist"], (~roof)*rim*(.42+.71*go))
    cut = u*v["turn"] if n//16%2 else abs(u)*2-.74
    tear = np.clip((.36-abs(cut+.68-2.65*v["gust"]))*12,0,1)
    fringe = np.sin((10+act*3)*u + 1.3*t + v["z"][j]*2)>.54
    paint(rgb,j,c["rain"], roof*fringe*depth*(.31+.42*go))
    paint(rgb,j,c["paper"], roof*tear*(.4+.65*go)*depth)
    paint(rgb,j,c["mist"], roof*fringe*min(1.,e.air*2)*depth*.62)
    # The reflection climbs through the frame, catching on the knots.
    k = v["trim"]
    high = v["y"][k]*flip>0
    near = v["z"][k]>0
    side = v["x"][k]>0
    pair = side == bool(n//2%2)
    knot = (high == pair) & ((go>.38) | high)
    knot |= (flood>.1) & f.cube.diagonals[k]
    paint(rgb,k,wet,knot*(.34+.4*low+.22*flood)*np.where(near,1.,.52))
    if flood:
        height = -1+min(2.,s.since*.93)
        arc = np.clip((.52-abs(y-height))*8,0,1)
        paint(rgb,i,c["sun"],arc*flood)
        paint(rgb,j,c["sun"],(abs(u)<.46)*np.where(roof, .82 if height>.8 else 0., .76)*flood*depth)
    rgb *= s.light*(.32+.68*min(1.,max(0.,s.togo/8)))
    # The two singing faces. A long thin string, round head, dark slit,
    # red bow and a scalloped paper skirt, with a ripples below.
    lift = v["lifts"][(x>0).astype(int)]
    sway = np.sin(.51*t+x*1.58+z*2)
    if act==1 and go>.5:
        sway = np.sin(t*1.16+x*.5)
    head = .31+.14*sway+.25*lift+.06*h.pitch
    if act==3 and sun>.5:
        head -= .38*(x*v["turn"]>0)
    if flood:
        head = head-(.88 if flip>0 else .72)*max(0.,1-s.since/1.85)
    a = head-y
    wind = v["wind"]*f.knob["wind"]
    hem = (.26+.19*low+.18*go*gust+.07*lane+.14*wind*lane)*f.knob["hem"]
    hem = np.maximum(.14,hem)
    strength = s.hero_light
    cord = (a<-.19) & v["outside"]
    face = abs(a)<.14+.055*lift
    eye = (abs(a+.018)<.022) & (z>.92)
    bow = abs(a-.236)<.048+.026*gust
    silk = (a>.32)&(a<.32+hem)
    folds = .55+.37*np.sin(5*lane+3*a+wind*2+t*.38)
    cloth = c["mist"]*(1-sun)+c["sun"]*sun
    paint(rgb,i,cloth,(silk*folds*(.68+.32*go)+cord*.46)*strength)
    paint(rgb,i,c["bow"],bow*strength)
    paint(rgb,i,c["paper"],((face&~eye)*(.57+.43*lift+.28*h.level)
          +silk*(abs(.32+hem-a)<.055)*.75)*strength)
    rgb *= min(1.,.26+f.energy*3.6)
