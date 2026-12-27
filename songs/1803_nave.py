"""Blessed By Doves. Two indigo coats interrupt a row of votive candles.
The bass pulls the flames tall. A brass cartridge tumbles off the kick,
and snare hits lift amber dust into the rafters. Each clear tone spreads
the primaries of two white birds. On the drop the case hangs in the air
and the birds alone move, beating slowly up the posts and out through
the roof. On the return another pair comes up through their wake."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Blessed By Doves", "artist":"Mitekiss", "bpm":131.93, "seconds":127}
SWATCHES = {"wax":"#ff6213","brass":"#ffbf43","coat":"#4823ce","wing":"#fbfaff","shade":"#9c9bff"}
KNOBS = {"wingspan":Knob(1,.55,1.6),"draft":Knob(1,.35,1.85)}
PADS = {"release":Pad("fire","wing"), "suspend":Pad("hold","brass")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # From the base of each post to the lintel and across the roof.
    # Separate flight paths for the two halves of each wing.
    side = np.abs(x)>.78
    roof = y>.79
    j = np.flatnonzero((side&(np.abs(z)>.78)) | roof)
    high = np.maximum(0.,1-np.abs(x[j]))
    front = z[j]>.77
    trail = np.where(front,high, np.where(z[j]<-.77,high,1-z[j]))
    path = (1+y[j])+np.where(roof[j],trail,0)
    feather = np.clip(6.5*(np.abs(x[j])+np.abs(z[j])-1.80),-1,1)
    feather[roof[j]] = np.clip(7*(y[j][roof[j]]-.92),-1,1)
    k = np.flatnonzero(y<-.79)
    u = np.where(side[k] & (np.abs(z[k])<.78),z[k],x[k])
    q = np.flatnonzero(cube.posts)
    l = np.flatnonzero((y>.76)&(z>-.3))
    return dict(score=Score(),hero=Hero("voice",290,960),
                bird=j, path=path, feather=feather, right=x[j]>0, near=front,
                floor=k, u=u, wick=np.abs(u*3.25-np.rint(u*3.25)),
                glow=np.where(z[k]>.75,1.,.4).astype(np.float32),
                pillar=q, height=y[q]+1, aisle=x[q], window=z[q]>.75,
                loft=l, motes=cube.rng.random(len(l)).astype(np.float32), rafters=x[l],
                arch=np.flatnonzero(cube.diagonals&(z>0)),
                t=0.,flight=99.,song=0.,pitch=.4,call=9.,case=9.,dust=9.,
                slow=0.,low=0.,flip=1,first=0,wing=0.,answer=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,960),t=0.,flight=99.,song=0.,pitch=.4,call=9.,
                 case=9.,dust=9.,slow=0.,low=0.,flip=1,first=0,wing=0.,answer=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(first=e.beats,answer=s.drops)
    if s.drop or f.pad["release"].pressed:
        v.update(flight=0.,case=.37,dust=.19,wing=0.)
    else:
        v["flight"] += b
    n = e.beats-v["first"]
    rise = v["flight"]
    flying = rise<8
    go = max(s.drive, float(flying))
    hold = rise<4 or f.pad["suspend"].held
    step = 0 if hold else b
    v["t"] += step
    v["wing"] += b
    v["case"] += step
    v["dust"] += step
    v["call"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-step/.23))
    if not hold:
        v["slow"] += (go-v["slow"])*(1-np.exp(-b/.64))
        if e.kick:
            v.update(case=0.,flip=-v["flip"])
        if e.snap:
            v["dust"] = 0.
    if h.note or (h.on and v["call"]>.36 and abs(h.pitch-v["pitch"])>.17):
        v.update(call=0.,pitch=h.pitch,song=1-v["song"])
    t,bass,force = v["t"],v["low"],v["slow"]
    k,a = v["case"],v["dust"]
    # Votives on the sill. Dark coats slide across them in opposite
    # directions, then pull back from the two front pillars.
    i,u = v["floor"],v["u"]
    slide = .67*np.cos(.41*t)
    coat = np.abs(np.abs(u)-abs(slide))<.17+.10*force
    candles = (v["wick"]<.115+.12*bass)&~coat
    rgb[i[candles]] = c["wax"]*(.45+.54*bass)*v["glow"][candles,None]
    rgb[i[coat]] = c["coat"]*(.23+.44*force)*v["glow"][coat,None]
    if k<1.32:
        # Rim, dark crimp, then the brass body foreshortened as it spins.
        turn = abs(np.cos(7.4*k))
        d = v["flip"]*u-1.3*(k-.65)
        case = (d>-.12)&(d<.14+.33*turn)&(np.abs(d+.045)>.026)
        rgb[i[case]] = c["brass"]*v["glow"][case,None]*(.62+.43*force)
        rgb[i[case&(d<-.045)]] = c["wing"]*.88
    i,y = v["pillar"],v["height"]
    foot = .32+.52*bass+.19*np.sin(4*t+v["aisle"]*1.4)
    drape = (y<foot)&(y>.12)
    rgb[i[drape]] = c["coat"]*(.37+.5*force)
    lick = (np.abs(y-foot)<.068+.12*bass)&v["window"]
    rgb[i[lick]] = c["wax"]*(.69+.3*bass)
    if k<.94:
        lift = np.abs(y-(.15+1.68*k))
        rgb[i[lift<.23]] = c["brass"]*(.26+.65*force)
    # The impact spreads across the ceiling, trailing falling dust.
    i = v["loft"]
    distance = np.abs(v["rafters"]-.46*v["flip"])
    mote = v["motes"]+.06*np.sin(3*t+11*distance)
    rgb[i[mote<.092+.09*force]] = c["brass"]*(.27+.22*force)
    if a<1.38:
        hit = (np.abs(distance-1.2*a)<.3)&(mote<.76)
        rgb[i[hit]] = c["wax"]*(.39+.55*force)
    rgb[v["arch"]] = c["coat"]*(.41+.33*force)
    close = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.24+.76*close)*(.55 if flying else 1.)
    # Two silhouettes, with three flight feathers on either side of the
    # body. Each wingstroke takes a bar. The next bird answers a bar late.
    i = v["bird"]
    second = v["answer"]>=2
    phase = np.pi*.5*v["wing"]
    call = max(h.level,np.exp(-v["call"]/.58))
    mirror = n//8%2
    right = v["right"]
    near = v["near"]
    twin = flying or (s.storm>.54 and n//16%2==1)
    for m in range(1+int(twin)):
        if flying:
            # At the second release the birds cross over one another.
            delay = (1.24 if second else 2.9)*m
            center = .19+.396*(rise-delay)
            if second and m:
                center = 2.93-.37*rise
            stroke = np.sin(phase-.81*m)
            wide = .53 if m==0 else .37
        else:
            drift = .43*np.sin(.57*t+np.pi*m)+.13*np.sin(.17*t)
            center = 1.31+drift+.42*(v["pitch"]-.5)
            if m:
                center = 2.84-center
            stroke = np.sin(phase+1.35*m)
            wide = .195+.11*go+.095*call
        if m==0 and not flying and s.scene%3==2:
            center = center+.35*np.where(right,1.,-1.)
        # The outer strip leads the stroke, inner strips lag.
        spread = v["feather"]*stroke*f.knob["draft"]*.22
        if not flying and mirror:
            spread = np.where(right,spread,-spread)
        d = v["path"]-center-spread
        edge = np.abs(d)/(wide*f.knob["wingspan"])
        active = (right==bool(v["song"])) | flying
        wing = (edge<1.) & ((edge<.49)|(np.abs(edge-.72)<.11)|(edge>.92))
        white = wing & near
        shadow = wing & ~near & (go>.32)
        rgb[i[shadow]] = c["shade"]*(.23+.31*go)*s.hero_light
        rgb[i[white]] = c["wing"]*(.49+.27*go+.34*call)*s.hero_light
        # Each syllable throws one separate pinion up above the wing.
        pin = (np.abs(d-wide*(1.13+.7*call))<.09+.095*call)&near&active
        rgb[i[pin]] = c["wing"]*call*1.28*s.hero_light
    # The first downstroke sweeps the sill clear. On the second release
    # the feathers meet in the middle instead of opening from the centre.
    if rise<2.2:
        i = v["floor"]
        fanning = min(1.,rise/1.78)
        gap = np.abs(v["u"])-(1-fanning if second else fanning)
        row = np.abs(gap)<.42
        vane = row & ((v["wick"]<.23)|(np.abs(gap)<.12))
        gain = min(1.,(2.2-rise)*2.5)*s.hero_light
        rgb[i[row]] *= .09
        rgb[i[vane]] = c["shade"]*gain*v["glow"][vane,None]
        rgb[i[(np.abs(gap)<.115)&(v["glow"]>.7)]] = c["wing"]*gain
    rgb *= min(1.,.19+3.5*f.energy)
