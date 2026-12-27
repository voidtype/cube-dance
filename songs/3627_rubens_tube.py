"""Fire. A Rubens tube plays the synth in crimson flame. The little violet
jets are fixed, but a new note moves the nodes and antinodes between them.
Kicks pump the end burners and the clap bangs the lid. At the drop the pipe
bursts and its wave climbs both front posts. The return burns down from
the roof, then the two flames meet, pale pink at their point of contact."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fire", "artist": "Jacob Plant", "bpm": 128.0, "seconds": 258}
SWATCHES = {"pilot": "#6920ff", "gas": "#b00029", "fire": "#ff0816", "hot": "#ffb1a4"}
KNOBS = {"pressure": Knob(1., .35, 1.6), "resonance": Knob(1., .4, 1.7)}
PADS = {"burst": Pad("fire","fire"), "invert": Pad("toggle","pilot")}


def setup(cube):
    x,y,z = cube.xyz.T
    jets = []
    for top in (False,True):
        i = np.flatnonzero(cube.rails & ((y>0)==top))
        u = np.where(abs(x[i])<abs(z[i]),x[i],z[i])
        port = np.clip(np.floor((u+1)*6.5),0,12).astype(int)
        jets.append((i,port,abs((u+1)*6.5-port-.5),abs(y[i])>1.16,
                     z[i]>.98, (z[i]>-.98)&(z[i]<.98)))
    j = np.flatnonzero(cube.posts)
    k = np.flatnonzero(cube.corners)
    return dict(hero=Hero("lead",330,780), score=Score(), jets=jets, port=np.arange(13)/12,
                post=j, side=np.sign(x[j]), y=y[j], near=z[j]>0, lane=(abs(x[j])>1.16),
                wick=(3*(abs(z[j])>1.16)+1.4*np.sign(x[j])+abs(x[j])*6).astype(np.float32),
                collar=k, top=y[k]>0, outer=z[k]>.98, ribs=cube.diagonals[k],
                temp=np.zeros(13), peak=1.e-4, mode=2, pitch=.4, note=9., spark=6,
                kick=9., lid=9., blast=99., count=0, phase=0., t=0., order=0,
                start=0, low=0., swap=1, previous=0., pop=9.)


def spectrum(f,v):
    # The holes sample the actual band energies. Raise one or both
    # ends of each port according to the standing wave along the pipe.
    wave = f.audio.wave
    if wave is None or len(wave)<64:
        return np.full(13, f.audio.mid)
    mono = np.asarray(wave).mean(axis=1)
    a = abs(np.fft.rfft(mono*np.hanning(len(mono)),512))[:260]
    level = np.sqrt((a[:247].reshape(13,19)**2).sum(axis=1))
    v["peak"] = max(float(level.max()),v["peak"]*.996,.0001)
    return np.minimum(1.,(level/v["peak"])**.55*1.6)


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",330,780), note=9., kick=9., lid=9., blast=99., peak=.0001,
                 count=0, start=0, phase=0., t=0., order=0, pop=9., low=0., previous=0.)
        v["temp"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop or f.pad["burst"].pressed:
        v.update(blast=0., start=e.beats, order=s.drops)
        if s.drop and f.track and f.track.phrase:
            v["order"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                             for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.13)
    age = v["blast"]
    v["blast"] += dt
    fan = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,fan)
    n = e.beats-v["start"]
    act, flip = (n//32+v["order"])%4, n//8%2
    down = (v["order"] in (3,5)) ^ f.pad["invert"].active
    split = v["order"] in (2,4) or (n//16%2 and act==2)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["lid"] = 0. if e.snap or s.drop else v["lid"]+dt
    if e.snap:
        v["swap"] *= -1
    v["note"] += dt
    v["pop"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.21):
        v.update(count=v["count"]+1, note=0., pitch=h.pitch, mode=2+round(4*h.pitch))
        port = max(0,min(12,round(12*h.pitch)))
        v["spark"] = 12-port if v["count"]%2 else port
        if v["spark"]==6:
            v["spark"] += v["swap"]
    # Low hits between the kicks vent through the opposite end.
    low = min(1.,max(f.audio.bass,e.rumble))
    if low-v["previous"]>.13 and v["kick"]>.26:
        v["pop"] = 0.
    v["previous"] = low
    v["low"] += (low-v["low"])*(1-np.exp(-dt/.12))
    weight = v["low"]*f.knob["pressure"]
    v["t"] += dt
    v["phase"] += dt*(.32+1.8*go+weight)*(-1 if f.reverse else 1)
    t, k, clap = v["t"], v["kick"], v["lid"]
    strike = max(h.level,np.exp(-v["note"]/.38))
    modes = v["mode"]*f.knob["resonance"]
    node = np.sin(np.pi*modes*v["port"]+.33*np.sin(v["phase"])+np.pi*(v["count"]%2)/2)**2
    overtone = spectrum(f,v)
    goal = node*(.4+.38*strike+.25*go)+overtone*.49
    v["temp"] += (goal-v["temp"])*(1-np.exp(-dt/.11))
    # The lid answers in the gaps between the jets. Downward jets swap
    # the floor and roof, including the pilot flames.
    for num,(i,port,d,outer,front,side) in enumerate(v["jets"]):
        active = num==down
        heat = v["temp"][port]
        sheet = np.zeros((len(i),3),np.float32)
        pilot = (d<.16)&outer
        power = np.where(front,1.,np.where(side,.25+.28*fan,.07))
        if active or split and fan:
            widths = np.minimum(.43,.025+.26*heat+.058*weight)
            sheet += c["pilot"]*(pilot*power*.86)[:,None]
            sheet += c["fire"]*((d<widths)*power*heat*(.5+.45*go)*(~outer))[:,None]
            sheet += c["gas"]*((d<widths)*outer*(~pilot)*power*go)[:,None]
            centre = 12-v["spark"] if not active else v["spark"]
            gap = abs(port-centre)
            flare = (gap<=1)&front
            sheet[front & (gap==2)] *= 1-.98*strike
            sheet += c["hot"]*((d<.45)*flare*strike*1.16)[:,None]
        else:
            hit = port if v["swap"]>0 else 12-port
            if flip:
                hit = abs(port-6)*2
            bar = abs(hit-13*min(1.,clap*1.54))<2.7
            sheet += c["hot"]*(bar*power*max(0.,1-clap)*go*.88)[:,None]
            sheet += c["pilot"]*((heat<.54)*(d<.29)*front*(.24+.41*go))[:,None]
        if fan:
            sheet += c["fire"]*((d<.22)*side*outer*fan*.65)[:,None]
        if fan:
            sheet[side & (~outer)] *= .15
        rgb[i] = sheet
    # The kick blows two tongues up to different heights. The inner
    # bright cones part and the torn tips keep rising after the fuel cuts.
    i, sign, y, lane = v["post"], v["side"], v["y"], v["lane"]
    u = (1-y if down else 1+y)*.5
    if split:
        u = np.where(sign<0,1-u,u)
    fav = sign==(1 if flip else -1)
    rough = .067*np.sin(v["wick"]+17*u-t*5.4)+.053*np.sin(28*u+sign*4-t*8)
    pressure = .14+.37*weight+.38*max(0.,1-k*1.32)+.28*fan
    height = pressure*np.where(fav,1.,.73)+rough
    distance = height-u
    near = v["near"]
    power = np.where(near,1.,.06+.21*fan)*(.25+.75*go)
    bands = np.cos((u+.04*lane)*modes*4.8-v["phase"]*2+sign*flip)
    flame = (distance>0)&((bands>-.37)|(distance<.14))
    gas = (u<.22+.12*weight)&lane
    posts = c["fire"]*(flame*power*(.58+.35*e.thump+.24*fan))[:,None]
    posts += c["pilot"]*(gas*power*.78)[:,None]
    tip = abs(distance)<.059
    posts += c["hot"]*(tip*power*(.53+.31*strike))[:,None]
    rebound = abs(u-1+.92*v["pop"])<.116
    posts += c["pilot"]*(rebound*(~fav)*power*max(0.,1-v["pop"]))[:,None]
    # The broken tube rings with the same mode as the horizontal pipe.
    if fan:
        # Break the wave open around a white arc. On alternate drops
        # the rip tears from the middle towards the two valve housings.
        radius = abs(2*u-1) if v["order"] in (1,4,5) else u
        rip = abs(radius-(.14+age*.73)%1.22)
        fracture = rip<.125
        posts[rip<.21] *= .13
        posts += c["hot"]*(fracture*fan*np.where(near,.74,.28))[:,None]
        posts += c["fire"]*((bands>.46)*fan*.71*near*(rip>.21))[:,None]
    rgb[i] = posts
    # Pump housings and the clap that slams the other end shut.
    j, top, face, ribs = v["collar"], v["top"], v["outer"], v["ribs"]
    piston = np.where(top==down, max(0.,1-k*1.25),max(0.,1-clap*1.5))
    shell = c["gas"]*(face*(~ribs)*piston*go)[:,None]
    shell += c["pilot"]*(face*ribs*(.24+.75*weight))[:,None]
    shell += c["fire"]*(ribs*fan*(face|(top==down)))[:,None]
    rgb[j] = shell
    build = min(1.,max(.14,s.togo/8)) if s.since>12 else 1.
    rgb *= s.light*build*min(1.,.17+3.4*f.energy)
