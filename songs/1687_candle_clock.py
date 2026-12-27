"""Time is measured in melting wax. Delilah's voice stretches a copper flame
above an ivory candle, black iron pins mark the hours and each fallen pin
rings a blue plate. At the drop every pin falls and the flame hits the plate.
The next clocks burn from both ends, then the whole clock runs backwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Time - Wilkinson Remix", "artist": "Chase & Status, Delilah, Mark Wilkinson", "bpm": 174.0, "seconds": 291}
SWATCHES = {"wax": "#ffcb85", "fire": "#ff4605", "wick": "#fff5d2",
            "iron": "#2148ef", "chime": "#6ebaff"}
KNOBS = {"burn": Knob(1., .35, 2.2), "flame": Knob(1., .35, 1.7)}
PADS = {"pin": Pad("fire","chime"), "rewind": Pad("hold","fire")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = cube.posts | cube.corners
    i = np.flatnonzero(post & (z>0))
    # Sort the plate by distance round its lip from the two front candles.
    plates = []
    for top in (False,True):
        j = np.flatnonzero(cube.rails & ((y>0)==top) & (z>-.17))
        d = np.where(abs(x[j])<abs(z[j]), np.where(z[j]>0, (x[j]+1)/2, 2.5-x[j]/2),
                     np.where(x[j]>0, 1.5-z[j]/2, 3.5+z[j]/2))
        plates.append((j,d, np.where(z[j]>.78,1.,.58).astype(np.float32)))
    rear = np.flatnonzero(cube.posts & (z<0))
    return dict(rear=rear, axis=cube.xyz01[rear,1], east=x[rear]>0, score=Score(), hero=Hero("voice",305,950), posts=i, u=cube.xyz01[i,1],
                right=x[i]>0, front=z[i]>0, outer=(abs(x[i])+abs(z[i])>1.87),
                plates=plates, clock=0.,
                hour=0., toll=9., pin=9., call=9., strike=9., snap=9., start=0,
                power=0., origin=0., drop=0, note=0, height=.8)


def paint(rgb, indices, colour, light):
    loc = np.flatnonzero(light>.008)
    if loc.size:
        j,a = indices[loc], light[loc].astype(np.float32)
        for k in range(3):
            rgb[j,k] += colour[k]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,950), hour=0., clock=0., toll=9., pin=9., call=9.,
                 strike=9., snap=9., start=0, power=0., origin=0., drop=0, note=0, height=.8)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, drop=s.drops, hour=0., toll=0., pin=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                            for m,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n = e.beats-v["start"]
    act = (s.scene+max(0,v["drop"]-1))%3
    answer, mirror = n//8%2, n//16%2
    slam = min(1.,max(0.,(11-s.since)/3))
    go = max(slam,s.drive)
    v["power"] += (go-v["power"])*(1-np.exp(-b/.72))
    heat = max(slam, v["power"])
    v["clock"] += b
    v["strike"] = 0. if e.kick or s.drop else v["strike"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["call"] += b
    if h.note:
        v["call"],v["note"] = 0.,v["note"]+1
    sing = max(h.level,np.exp(-v["call"]/.41))
    back = f.pad["rewind"].held or (v["drop"]>=3 and s.storm>.55)
    old = v["hour"]
    v["hour"] += (-1 if back else 1)*b*f.knob["burn"]*(.083+.23*heat+.034*h.shine)
    t = v["hour"]%6
    # The last fraction of an hour is spent hanging on the pin.
    melt = int(t)+min(1.,(t%1)*1.27)
    top = .84-.112*melt
    v["pin"] += b
    v["toll"] += b
    if (int(np.floor(old))!=int(np.floor(v["hour"])) or f.pad["pin"].pressed) and s.since>1:
        v["origin"] = v["height"]
        v["pin"] = 0.
    if v["pin"]-b < .73 <= v["pin"]:
        v["toll"] = 0.
    if s.since < 1.2:
        top = .86-.81*min(1.,(s.since/.84)**2)
    v["height"] += (top-v["height"])*(1-np.exp(-b/(.045 if s.since<1 else .27)))
    i,u,right,front = v["posts"],v["u"],v["right"],v["front"]
    primary = right == bool(mirror)
    # A single candle and its much weaker blue reflection. After impact the
    # reflection takes fire a half-cycle out of phase with the real wick.
    other = .97-v["height"] if act!=1 else .22+.58*abs(np.sin(t*np.pi/3))
    height = np.where(primary | (s.since<1.2), v["height"], other).astype(np.float32)
    if heat>.45 and act==2:
        u = np.where(primary,u,1-u)
    flame = (.09+.145*sing+.055*e.thump)*f.knob["flame"]
    flutter = .02*np.sin(14*v["clock"]+v["outer"]*2.4)+.037*h.pitch
    above = u-height
    groove = abs((u-.168)/.112-np.rint((u-.168)/.112))
    solid = (above<0)&(groove>.105)&(u>.045)
    body = np.where(primary,1.,(.33+.42*slam)*heat)*(primary|v['outer']|(slam>.5))
    wax = solid*body*(.35+.26*v["outer"]+.14*e.rumble)*(.93-.33*slam)
    paint(rgb,i,c["wax"],wax)
    paint(rgb,i,c["iron"], solid*front*~primary*(1-heat)*.34*v["outer"])
    # Each kick knocks the liquid wax up from the plate, leaving notches behind.
    k,a = v["strike"],v["snap"]
    if k<1.1:
        swell = np.clip(1.45-abs(u-.04-k*.98)*7.5,0,1)
        paint(rgb,i,c["fire"],swell*(1-.85*k)*go*(.68+.22*primary))
    # Pin falls under gravity, then the metal lip answers.
    if v["pin"]<.73:
        fall = (v["pin"]/.73)**2
        gap = abs(u-v["origin"]*(1-fall))
        if s.since<1:
            q = u/max(.04,1-fall)
            gap = abs(q-.145*np.rint(q/.145))+.15*(q>.96)
        paint(rgb,i,c["chime"],(gap<.026)*front*(primary| (s.since<1)))
    for roof,(j,d,weight) in enumerate(v["plates"]):
        weight = weight * ((weight>.8) | (slam>.5) | ((d<2)==bool(answer)))
        dist = abs(d-mirror)
        dist = np.minimum(dist,4-dist)
        both = np.minimum(abs(d-1),np.minimum(d,4-d))
        if roof:
            # Snare shears off the pointed flame and throws the tip across the ceiling.
            hit = abs(dist-1.82*a) if not answer else abs(both-1.27*a)
            paint(rgb,j,c["fire"],np.clip(1.5-6.6*hit,0,1)*go*weight*max(0.,1-a*.76))
            paint(rgb,j,c["wax"],(hit<.064)*go*weight*max(0.,1-a))
            smoke = abs(dist-.37-.5*h.pitch)
            paint(rgb,j,c["fire"],np.clip(1.2-5.7*smoke,0,1)*weight*(.24+.47*h.shine))
            if not slam:
                continue
        # A heavy brass lip sloshes with the sub. Two concentric blue ripples
        # leave it at each clang. On later drops the ceiling catches them too.
        radius = both if slam or answer else dist
        lip = (.12+.22*e.rumble+.12*e.thump)
        if not roof:
            paint(rgb,j,c["fire"],(both<lip)*weight*(.27+.33*go)*min(1.,v['toll']*1.55))
        q = radius-1.18*(v["toll"]-.4*roof)
        rim = np.maximum(np.clip(1.5-abs(q)*7.6,0,1),np.clip(1.4-abs(q+.51)*9.1,0,1)*.63)
        paint(rgb,j,c["chime"],rim*weight*(.61+.32*slam))
        wave = np.sin(10*radius-4*v["clock"]+np.pi*roof)
        paint(rgb,j,c["iron"], (wave>.66-.29*slam)*weight*max(slam,.78*heat)*(1 if not roof else .7))
    # Echo of the falling pins on the far side of the plate. A snare
    # dislodges three at once, the bass bends their reflection into an arc.
    if heat>.18:
        j = v["rear"]
        d = v["axis"]
        if act==2:
            d = 1-d
        sag = .21*e.rumble*np.where(v["east"]==bool(answer),1.,-1.)
        q = d-.57-sag-.23*np.cos(v["clock"]*1.57)
        echo = np.clip(1.45-abs(q)*7.3,0,1)
        paint(rgb,j,c["iron"],echo*.58*heat)
        if a<1:
            falling = d+1.17*a*a
            streak = (abs(falling-.25*np.rint(4*falling))<.043)*(falling<1.08)*(falling>.39)
            paint(rgb,j,c["chime"],streak*heat*.43)
    rgb *= s.light*(.14+.86*min(1.,max(0.,s.togo/8)))
    # A breath lengthens the tip. One side of the wick brightens on each new syllable.
    fire = np.clip((flame+flutter-above)*16,0,1)*np.clip((above+.038)*42,0,1)
    tongue = np.clip(1.35-abs(above-.038)*15,0,1)
    side = v["outer"] == bool(v["note"]%2)
    strength = np.where(primary,1.,.27+.29*heat+.44*slam)*s.hero_light
    paint(rgb,i,c["fire"],fire*strength*(.86+.32*side))
    paint(rgb,i,c["wick"],tongue*strength*(.38+.49*sing))
    if heat>.5 and act==1:
        paint(rgb,i,c["fire"],(abs(1-u-height)<.08)*front*heat*s.hero_light)
    rgb *= min(1., .19+3*f.energy)
