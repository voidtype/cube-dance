"""Reach. A sea cave takes a kick of deep green water down its throat.
Each call pushes foam a little farther through a crack in the black rock.
The tide sucks back and the blowhole fires through the roof. The jet
curls over the lip, disintegrates and falls as turquoise rain. Later
sets open twin vents, pour backwards, then collide above the crowd."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Reach - Little' 'More' Mix", "artist": "Lil' Mo' Yin Yang", "bpm": 125.93, "seconds": 472}
SWATCHES = {"deep":"#005b68", "surf":"#00dd9d", "rain":"#00dfff", "foam":"#dcfff2"}
KNOBS = {"Pressure":Knob(1.,.55,1.48), "Spray":Knob(1.,.35,1.65)}
PADS = {"Geyser":Pad("fire","foam"), "Twin vent":Pad("toggle","surf")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    floor = (y<0)&cube.rails
    roof = (y>0)&cube.rails
    down = np.flatnonzero(floor)
    lip = np.flatnonzero(roof)
    wall = np.flatnonzero(cube.posts|cube.corners)
    depth = np.abs(z)<np.abs(x)
    # Distance from the open sea via the two side channels to the
    # central floor fissure. Each strip breaks on the rock separately.
    path = np.where(depth,1+z,np.where(z>0,3-abs(x),abs(x)-1))
    lane = g.lane.astype(np.float32)
    return dict(hero=Hero("voice",343,768),score=Score(),down=down,lip=lip,wall=wall,
                path=path[down],ridge=lane[down],off=x[down],mouth=z[down]>.78,
                track=np.where(depth,2-z,x)[lip],front=z[lip]>.78,
                side=x[lip]>0,sky=lane[lip],grit=g.grain[lip],
                height=1+y[wall],near=z[wall]>0,right=x[wall]>0,
                rock=lane[wall],lace=cube.diagonals[wall],salt=g.grain[wall],
                t=0.,tide=0.,low=0.,power=0.,kick=9.,slap=9.,erupt=99.,call=0,
                start=0,act=0,spouts=[],waves=[],beat=0.)


def spray(rgb,i,tint,level):
    j = np.flatnonzero(level>.012)
    if len(j):
        rgb[i[j]] += tint*level[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",343,768),t=0.,tide=0.,low=0.,power=0.,
                 kick=9.,slap=9.,erupt=99.,call=0,start=0,act=0,
                 spouts=[],waves=[],beat=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    t = v["t"]
    if s.drop:
        v.update(start=e.beats,act=s.drops,power=1.,tide=0.,call=0,spouts=[])
        if f.track and f.track.phrase:
            q = f.track.phrases
            v["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or q[j-1].kind!="chorus")
                           for j,p in enumerate(q) if p.time <= (f.track.elapsed or 0)+.2*s.span))
    n,act = e.beats-v["start"],v["act"]
    section = (s.scene+act)%4
    right = (n//8+act)%2==1
    # The first vent always has a clear path up a front post. The
    # second waits half a beat, except when the final two collide.
    v["erupt"] = 0. if s.drop or f.pad["Geyser"].pressed else v["erupt"]+b
    v["beat"] = 0. if e.beat else v["beat"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    k,a,j = v["kick"],v["slap"],v["erupt"]
    blast = np.clip((10-j)/2,0,1)
    go = max(s.drive,blast)
    twin = ((act in (2,4) and s.storm>.58) or section==3 and n%16>=8) != f.pad["Twin vent"].active
    v["low"] += (min(1.,max(f.audio.bass,e.rumble))-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    v["tide"] += b*(.26+.35*low+.13*go)
    suck = max(0.,1-s.togo/8)
    v["power"] *= np.exp(-b/3.4)
    if e.kick or s.drop:
        v["power"] = min(1.,v["power"]+.27+.12*low)
        v["waves"] = v["waves"][-2:]+[[0.,.55+.45*low]]
    if h.note:
        v["call"] += 1
        v["power"] = min(1.,v["power"]+.16)
    # New water on each sung attack. The column has a ballistic top,
    # with a ragged tail that separates from the water below it.
    repeat = e.beat and go>.55 and (n%8==0 or n%4==0 and s.storm>.65)
    if h.note or j==0 or repeat:
        huge = j==0 or repeat
        reach = 3.6 if j==0 else 2.57 if huge else .37+.66*h.pitch+.49*v["power"]+.33*go
        reach *= f.knob["Pressure"]*(1-.77*suck)
        origin = right if huge or section!=2 else bool(v["call"]%2)
        v["spouts"] = v["spouts"][-4:]+[[0.,origin,reach,huge]]
        if twin and huge:
            v["spouts"].append([0. if act==4 else -.48,not origin,reach*.92,True])
    # Incoming sets pass through the side beams, collide on the sill
    # and radiate back out when the bass lets go.
    i,p = v["down"],v["path"]
    sea = (p+.15*np.sin(v["off"]*5+t*1.57)+.29*v["ridge"]-v["tide"])
    water = np.cos(sea*4.7)
    face = v["mouth"]
    swell = (water>.46+.4*suck)*(.38+.43*low+.19*go)
    spray(rgb,i,c["deep"],swell*(face|((v["off"]>0)==right)))
    spray(rgb,i,c["surf"],(water>.81)*face*(.52+.4*low))
    v["waves"] = [w for w in v["waves"] if w[0]<1.49]
    for w in v["waves"]:
        w[0] += b
        d = p-(3.38*w[0]-.74)+.21*v["ridge"]
        if section==3 and n%16>=8:
            d = 2.8-p-3.05*w[0]+.16*v["ridge"]
        crest = np.clip((.31+.14*low-abs(d))*8,0,1)*go*w[1]
        spray(rgb,i,c["surf"],crest)
        spray(rgb,i,c["foam"],crest*(abs(d)<.09)*.62)
    # Pressure in the fissure. Hats blow bubbles between kicks.
    vent = abs(v["off"]-.23*np.sin(.83*t))
    hat = e.air*max(0.,1-abs(f.audio.beat-.5)*5)
    spray(rgb,i,c["foam"],face*(vent<.069+.19*h.level)*(.3+.6*h.shine+.3*hat))
    # Roof lip. Snare flings the broken edge away in a fan.
    i,u = v["lip"],v["track"]
    from_left = (n//2%2==0) != right
    across = np.where(v["front"],1+u*(1 if from_left else -1),u)
    fan = abs(across-3.16*a+.37*v["sky"])
    holes = v["grit"]<.69+.28*low
    spray(rgb,i,c["rain"],(fan<.34)*holes*max(0.,1-a)*go)
    spray(rgb,i,c["foam"],(fan<.126)*go*.63*max(0.,1-a))
    spray(rgb,i,c["surf"],(np.cos(u*16+v["sky"]*9)> .67)*hat*go*.62)
    rgb *= s.light
    # Little streams break away on separate truss strips. Air in the
    # recording froths the edges, each stream accelerates as it falls.
    i,y = v["wall"],v["height"]
    near,lane = v["near"],v["rock"]
    on = v["right"]==right
    air = .21+.42*go+.37*blast
    rain = (t*(.55+.59*lane)+lane*8.1)%1.
    dist = y-2.18+rain*rain*2.8
    wet = (.105+.073*go+.1*blast)*f.knob["Spray"]
    drops = np.clip((wet-abs(dist))*14,0,1)
    spray(rgb,i,c["rain"],drops*air*np.where(near,.86,.44)*s.light)
    spray(rgb,i,c["deep"],(abs(dist-.38)<wet*.6)*near*air*s.light)
    runup = (.23+.34*low+.59*max(0.,1-k*1.8))*(1-suck)
    line = y+.18*lane+.07*v["salt"]-runup
    spray(rgb,i,c["surf"],(line<0)*(line>-.34)*near*(.26+.47*go)*s.light)
    spray(rgb,i,c["foam"],(abs(line)<.055)*near*go*s.light)
    # A small hiss even when the voice rests. The rock stays black.
    hiss = (.32+.49*v["power"]+.21*np.sin(t*1.6))*(1-.88*suck)
    spray(rgb,i,c["rain"],near*on*(y<hiss)*(lane>.49)*(.43+.24*h.level)*s.hero_light)
    jet = np.zeros_like(y)
    mist = np.zeros_like(y)
    curl = np.zeros_like(u)
    for plume in v["spouts"]:
        age,source,height,huge = plume
        plume[0] += b
        if age<0:
            continue
        speed = 1. if huge else 1.55
        q = age*speed
        head = height*max(0.,1-(q-.85)**2)+(.22 if huge else .07)
        tail = max(0.,q-.29)*1.98
        if head<tail:
            continue
        local = near & (v["right"]==source)
        cut = y+(.17*lane+.09*v["salt"])*(1-.65*blast)
        body = np.clip((head-cut)*12,0,1)*np.clip((cut-tail+.1)*13,0,1)
        if huge:
            jet = np.maximum(jet,local*body)
        else:
            mist = np.maximum(mist,local*body*(.52+.26*h.level))
        if head>1.83:
            away = np.where(v["front"],1+u*(-1 if source else 1),u)
            if act==3:
                away = np.where(v["front"],abs(u),u-.46)
            spill = away+.31*v["sky"]-2.48*(q-.22)
            foam = (spill<.45)&(spill>-.56)&(v["front"]|(v["side"]==source))
            curl = np.maximum(curl,foam*(.42+.35*holes))
    v["spouts"] = [plume for plume in v["spouts"] if plume[0]<1.86]
    spray(rgb,i,c["surf"],mist*(1-jet)*s.hero_light)
    spray(rgb,i,c["foam"],(jet+.53*mist*(lane>.59)*(1-jet))*s.hero_light)
    spray(rgb,v["lip"],c["foam"],curl*s.hero_light)
    rgb *= (.16+.84*min(1.,3.45*f.energy))*(1-.84*suck)
