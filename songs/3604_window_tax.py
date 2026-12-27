"""Mansion. Four storeys of blocked windows with candlelight leaking out.
A little lantern counts the bricks while the lead pushes one after another
out of line. The first drop blows them all out, the second throws shutters
wide from the centre and the third lights the house from the lawn to the roof.
Inside, gold and peacock dancers cross the windows in opposite directions.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mansion", "artist": "Gareth Emery, Ashley Wallbridge", "bpm": 128.0, "seconds": 203}
SWATCHES = {"stone":"#707990", "gold":"#ff9d06", "wick":"#fff1a4", "peacock":"#00c6c3", "blue":"#004cba"}
KNOBS = {"shutters":Knob(1.,.48,1.38), "dance":Knob(1.,.2,2.)}
PADS = {"party":Pad("hold","peacock"), "lantern":Pad("fire","wick")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Sixteen front windows, sixteen across the back, two on each return.
    post = cube.posts
    cross = cube.rails & (abs(z)>abs(x))
    depth = cube.rails & ~cross
    i = np.flatnonzero(~cube.corners)
    facade = np.where(post,(x>0)*4,np.where(cross,8+4*(y<0),0))
    start = np.where(depth,32+4*(x>0)+2*(y>0),facade+16*(z<0))
    coord = np.where(post,y,np.where(cross,x,z))
    t = np.clip(.5+.595*coord,0,.9999)*np.where(depth,2.,4.)
    win = (start+t.astype(int))[i]
    row = np.arange(40)
    front = win<16
    groups = (row%4,row//4,row%4+row//4,abs(row%4*2-3)//2)
    wings = np.array([front | ((win+a)%5==0) for a in range(5)])
    j = np.flatnonzero(cube.corners & (z>0))
    return dict(hero=Hero("lead",294,1040),score=Score(),i=i,win=win,
                u=(t[i]%1-.5).astype(np.float32), y=y[i], x=x[i], z=z[i],
                front=front, back=(win>=16)&(win<32), depth=depth[i],
                outer=(np.maximum.reduce([abs(x),abs(y),abs(z)])[i]>.96),
                groups=groups,wings=wings,rooms=np.where(front,1.,np.where(depth[i],.51,.29)).astype(np.float32),
                cross=cross[i] & front,hot=np.zeros(40,np.float32),j=j,balcony=y[j]>0,diagonal=cube.diagonals[j],
                clock=0.,dance=0., step=0, pitch=.5, latest=9., kick=9., slap=9.,
                beam=9., start=0, party=0., turn=1., floor=0, edition=0, gleam=0., brass=0.)


def light(rgb,i,colour,v):
    if not v.any():
        return
    a = np.flatnonzero(v>.014)
    rgb[i[a]] += colour*v[a,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",294,1040),latest=9.,kick=9.,slap=9.,beam=9.,
                 step=0,start=0,party=0.,edition=0, gleam=0., brass=0.)
        v["hot"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["clock"] += dt
    if s.drop:
        v.update(start=e.beats, party=1., step=0, edition=s.drops)
        v["hot"].fill(0)
        if f.track and f.track.phrase:
            v["edition"] = max(1,sum(p.kind=="chorus" and (not a or f.track.phrases[a-1].kind!="chorus")
                                     for a,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    n = e.beats-v["start"]
    q = n//8%2
    act = (s.scene+v["edition"])%4
    first = np.clip((11-s.since)/3,0,1)
    go = max(s.drive,first)
    target = max(first,float(f.pad["party"].held),s.storm*go if s.drops else 0.)
    v["party"] += (target-v["party"])*(1-np.exp(-dt/.64))
    party = v["party"]
    k = v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    sn = v["slap"] = 0. if e.snap else v["slap"]+dt
    if e.snap:
        v["turn"] *= -1
    v["beam"] = 0. if f.pad["lantern"].pressed else v["beam"]+dt
    if not f.freeze:
        v["dance"] += dt*f.knob["dance"]*(.14+.39*go+.25*e.rumble)*(-1 if f.reverse else 1)
    v["latest"] += dt
    v["hot"] *= np.exp(-dt/(.74 if party>.4 else 1.15))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["latest"]>.29):
        v.update(step=v["step"]+1, latest=0.,pitch=h.pitch)
        floor = min(3,max(0,int(h.pitch*4)))
        if floor==v["floor"] and v["step"]%2==0:
            floor = (floor+1)%4
        v["floor"] = floor
        # A call at one window is answered at the lintel or across the street.
        bank = (0,2,1,3)[(v["step"]+2*q)%4]
        v["hot"][4*bank+floor] = 1.
        v["hot"][4*(bank^1)+3-floor] = .42+.36*party
    i,w,u = v["i"],v["win"],v["u"]
    front,depth,back = v["front"],v["depth"],v["back"]
    hot = v["hot"][w]
    # Pair the rooms by floor, then by column, then checkerboard.
    grouping = v["groups"][act]
    gold = ((grouping+n//(2 if n//16%2 else 4))%2==0)[w]
    swing = np.sin(6.283*v["dance"]+grouping*1.55+q*np.pi).astype(np.float32)[w]
    bass = e.rumble
    # Brick shifts back and forth on the snare. Low notes lift the sashes.
    shift = v["turn"]*.12*e.crack*(2*gold.astype(np.float32)-1)
    d = abs(u-shift-.12*hot)
    open_by = (.175+.089*bass+.047*go)*f.knob["shutters"]
    if s.since<2:
        if v["edition"]%3==2:
            open_by *= min(1.,.36+s.since*1.4)
        elif v["edition"]%3==0:
            open_by = open_by*np.clip(1.4+2.6*s.since-1.25*(1+v["y"]),.08,1.)
    opening = np.clip((open_by-d)*23,0,1)
    # Before the party only the short ends of the bricks let any light out.
    leak = (abs(d-.29)<.038+.056*hot)
    stone = (d<.175)&v["outer"]
    quiet = max(0.,1-1.5*party)*front
    light(rgb,i,c["stone"],stone*quiet*(.36+.22*go))
    light(rgb,i,c["gold"],leak*quiet*(.44+.41*e.thump+.31*hot))

    # Shoulder silhouettes pass in front of the lamps, then in unison at the drop.
    shadow = abs(u-.36*swing)<(.068+.048*bass)
    rooms = v["rooms"]
    occupied = v["wings"][(q+n//4)%5] | ((first>.5)&depth)
    flame = opening*rooms*occupied*party*(~shadow)*(.80+.12*e.thump)
    light(rgb,i,c["gold"],flame*gold)
    light(rgb,i,c["peacock"],flame*~gold)
    # Peacock shutters slam out across the horizontal beams on a clap.
    shutter = np.clip((.165-abs(abs(v["x"])-sn*1.65))*22,0,1)
    light(rgb,i,c["peacock"],shutter*v["cross"]*(.12+.46*go))
    # Kick sends bricks along the returns. At the drop a second volley follows.
    throw = abs(v["z"]+1.-k*3.15)
    if s.since<2.:
        throw = np.minimum(throw,abs(v["z"]+1.-(s.since-.32)*2.4))
    light(rgb,i,c["gold"],(throw<.29)*depth*(.24+.52*go))
    light(rgb,i,c["wick"],(throw<.095)*depth*go*.8)
    light(rgb,i,c["blue"],depth*(abs(u)<.17*bass)*go*(v["y"]<0))
    j = v["j"]
    lintel = (v["balcony"]==bool(q))^v["diagonal"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["clock"]%1
    hat = max(0.,1-abs(.5-phase)*3.2)*min(1.,3.5*e.air)
    # Lamps lose heat slowly between the snare and the offbeat hats.
    v["gleam"] = max(.6*first,.54*e.crack*go,v["gleam"]*np.exp(-dt/.6))
    v["brass"] = max(.42*hat,.68*first,v["brass"]*np.exp(-dt/.65))
    light(rgb,j,c["peacock"],lintel*v["gleam"])
    light(rgb,j,c["gold"],(~lintel)*v["brass"])
    rgb *= s.light*(.27+.73*min(1.,s.togo/8))

    # The inspector counts one window per beat, losing his place on the lawn.
    walk = v["clock"] if s.since>8 else s.since*(1+.42*s.since)
    pane = int(walk)%16 if s.since>8 else 12+int(walk)%4
    if v["beam"]<4:
        pane = int(v["beam"]*4)
    beam = (w==pane)&(abs(u)<.32)
    note = np.maximum(hot*(abs(u)<.21+.21*hot),beam*(1-.57*party))
    light(rgb,i,c["wick"],note*s.hero_light*1.25)
    rgb *= min(1.,.16+3.4*f.energy)
