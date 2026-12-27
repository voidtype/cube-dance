"""Lazerbeam. A thin lime guide climbs out of the mountain and probes a low
slate cloud. Conga taps grow crooked mauve leaders from the other end. The
lead tone sends a hot pin up the guide. On the drop the two connect, lightning
goes dead straight and the mountain splits at its feet. Next time it forks
down both posts, then comes back up from the ground."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Lazerbeam (Mendoza Remix)", "artist":"Rytter & Index", "bpm":124.0, "seconds":298}
SWATCHES = {"guide":"#acff00", "slate":"#433595", "arc":"#bd44fa", "bolt":"#f2dcff"}
KNOBS = {"voltage":Knob(1.,.45,1.5), "forks":Knob(1.,.4,1.65)}
PADS = {"strike":Pad("fire","bolt"), "twin":Pad("toggle","guide")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Sort rods into lanes so a leader has to zigzag from one rod to
    # another. The guide always takes the straight outside rod.
    far = (abs(x)>.95).astype(int)+2*(abs(z)>.95)
    u = np.where(abs(x)<abs(z),x,np.sign(x)*(2-z))
    return dict(score=Score(),hero=Hero("lead",292,760),drum=Hero("stab",146,385),
                x=x,y=y,z=z,up=(y+1)*.5,u=u,rod=far,
                post=np.flatnonzero(cube.posts),
                roof=np.flatnonzero((y>.82)&(z>-.74)&~cube.posts),
                foot=np.flatnonzero((y<-.82)&(z>-.69)&~cube.posts),
                cross=cube.diagonals,grain=cube.rng.random(cube.n).astype(np.float32),
                line=abs(y)>.95, time=0., hit=99., kick=9., snap=9., note=9., tap=9.,
                low=0., origin=-1, conga=0, side=1, head=0., pins=[], start=0,
                fork=1, storm=0, cloud=0.)


def draw(rgb,i,c,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",292,760),drum=Hero("stab",146,385),time=0.,hit=99.,
                 kick=9.,snap=9.,note=9.,tap=9.,pins=[],start=0,storm=0,origin=-1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    drum = v["drum"].hear(f.audio,e,f.dt,s.span)
    v["time"] += b
    t = v["time"]
    v["hit"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["tap"] += b
    v["note"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    low = v["low"]
    if s.drop or f.pad["strike"].pressed:
        v.update(hit=0.,kick=0.,start=e.beats,pins=[])
        if s.drop:
            v["storm"] = s.drops
            if f.track and f.track.phrase:
                v["storm"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.11)
    age = v["hit"]
    n = e.beats-v["start"]
    answer, flip, act = n//8%2,n//16%2,n//32%4
    blow = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,blow)
    rise = min(1.,max(0.,1-s.togo/24))
    conducting = age<11 or (s.storm>.64 and s.drops>0 and s.calm<4)
    twin = f.pad["twin"].active or (conducting and (v["storm"]==2 or act==2))
    upstroke = v["storm"]>=3 and conducting
    # Hold the side that charged, including through the dark beat.
    if rise==0 and age>1 and (not conducting or n%16==0):
        v["origin"] = 1 if (flip+v["storm"])%2 else -1
    sign = v["origin"]
    if drum.note:
        v.update(tap=0.,conga=v["conga"]+1)
        v["fork"] = 1 if drum.pitch>.34 else -1
    if e.snap:
        v["side"] *= -1
    if h.note or (h.on and abs(v["head"]-h.pitch)>.14 and v["note"]>.23):
        v.update(note=0.,head=h.pitch)
        v["pins"] = v["pins"][-2:]+[[0.,h.pitch,sign]]
    k, snap, tap = v["kick"], v["snap"],v["tap"]
    v["cloud"] += b*(.087+.26*go+.25*drum.level)*(-1 if answer else 1)
    # A broken shelf of cloud. The conga knocks out one branch at a
    # time, alternating the side it searches from with the clap.
    i = v["roof"]
    q,z = v["u"][i],v["z"][i]
    w = q*.81+v["cloud"]+.17*v["line"][i]
    mist = np.sin(4*w)+.51*np.sin(9*w-1.2*t)+.33*v["grain"][i]
    weight = np.where(z>.78,1.,.53)
    draw(rgb,i,c["slate"],(mist>-.31)*weight*(.52+.34*go))
    branch = (q*v["fork"]+1.2-1.94*min(tap,1.5))
    tines = abs(branch+.22*np.sign(np.sin(q*11+v["conga"]*3))*v["line"][i])
    draw(rgb,i,c["arc"],(tines<.44*f.knob["forks"])*max(0.,1-.76*tap)*weight)
    shear = abs(q*v["side"]-1.15+2.34*snap)
    draw(rgb,i,c["bolt"],(shear<.30)*max(0.,1-snap)*go*.54)
    hat = e.air*max(0.,1-abs(f.audio.beat-.5)*5)
    draw(rgb,i,c["arc"],v["cross"][i]*hat)
    if blow:
        draw(rgb,i,c["arc"],(abs(q-sign)<.74)*blow*.75)

    # The grounded end. Rings in the rock from the bass, a sharp fracture on
    # each kick. After the connection the fracture travels down the side rails too.
    i = v["foot"]
    q,z = v["u"][i],v["z"][i]
    dist = abs(q-sign) if not twin else abs(abs(q)-1)
    foot = dist<.26+.51*low
    front = np.where(z>.76,1.,.46)
    draw(rgb,i,c["slate"],foot*front*(.66+.34*low))
    draw(rgb,i,c["guide"],(dist<.21+.17*rise)*front*(.62+.37*low))
    radial = dist if not answer else abs(q)
    wave = abs(radial-2.55*k-.062*np.sin(19*q))
    draw(rgb,i,c["arc"],(wave<.32)*go*max(0.,1-.68*k))
    draw(rgb,i,c["bolt"],(wave<.095)*go*.55*max(0.,1-k))
    if upstroke:
        # The third strike runs backwards, from a lime fissure in the rock.
        fault = abs(q)-.88*(1-min(1.,k*1.82))
        draw(rgb,i,c["guide"],(abs(fault)<.155)*(.47+.42*low)*front)
    if conducting:
        fault = np.sin(8*dist-4.1*t+v["line"][i]*1.9)
        draw(rgb,i,c["slate" if upstroke else "arc"],(fault>.21)*(.46+.46*low)*front)
        if age<2:
            draw(rgb,i,c["bolt"],(abs(dist-1.84*(age-.31))<.35)*max(0.,1-age*.5))

    # Two stepped leaders descend. One retreats from the lime pilot until
    # they finally make contact. The rear carries only their faint branches.
    i = v["post"]
    y,x,z = v["up"][i],v["x"][i],v["z"][i]
    rod = v["rod"][i]
    hot = (z>0)&((x*sign>0)|twin)
    edge = rod==3
    level = .22+.39*low+.19*drum.level+.34*rise
    depth = 1-y
    tooth = (np.floor(y*(8+act*2)).astype(int)+v["conga"])%3
    crooked = ((rod==tooth)|(rod==(tooth+1)%3)) & (depth<level*f.knob["forks"])
    draw(rgb,i,c["arc"],crooked*np.where(z>0,.61,.28)*(.38+.62*go)*(~hot))
    draw(rgb,i,c["slate"],(depth<level)*edge*(~hot)*(.52+.45*low))
    draw(rgb,i,c["bolt"],(abs(depth-1.75*snap)<.16)*max(0.,1-snap)*(~hot)*(z>0)*go*.59)
    # Before attachment the leader feels its way down the other rods
    # of the guide post, always leaving a sliver of black.
    if not conducting:
        draw(rgb,i,c["arc"],hot*crooked*(depth<.13+.37*rise+.18*drum.level)*(.42+.31*go))
    length = min(1.,.30+.30*go+.21*h.level+.36*rise+.35*e.thump)
    draw(rgb,i,c["guide"],hot*edge*(y<length)*(.65+.34*h.shine)*f.knob["voltage"])
    # After attachment: an unbroken straight channel. The return stroke
    # moves in the opposite direction on alternating eight beat replies.
    if conducting:
        d = y if upstroke else depth
        spread = np.clip(1.2+age*3.5-d*3,0,1)
        draw(rgb,i,c["arc"],hot*spread*(.42+.27*low+.31*blow))
        band = abs((1-d if answer else d)-1.56*k)
        draw(rgb,i,c["bolt"],hot*spread*(.76*max(0.,1-age/1.5)+.45*(band<.18)))
    rgb *= s.light*(1-.74*rise**2)
    # A new packet launches with every note and carries its pitch as speed.
    for pin in v["pins"]:
        pin[0] += b
        head = pin[0]*(1.26+1.05*pin[1])
        behind = head-y
        focus = (z>0)&(x*pin[2]>0)
        draw(rgb,i,c["guide"],focus*(behind>0)*(behind<.32)*(.96-1.4*behind)*s.hero_light)
        draw(rgb,i,c["bolt"],focus*(abs(behind)<.066)*s.hero_light*.86)
    v["pins"] = [pin for pin in v["pins"] if pin[0]<1.05]
    rgb *= min(1.,.25+3.6*f.energy)
