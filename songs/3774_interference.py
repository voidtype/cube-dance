"""A Rubens tube at the lip of the stage. Blue pilot jets resolve into
yellow peaks where two pressure waves meet. Each clear note moves a pair
of peaks. Kicks pump gas up the end tubes, claps blow the tips sideways.
On the drop the two sources slip out of tune, cancel for one beat, and
light the ceiling. Later the ceiling answers upside down and in canon."""
import numpy as np
from cube_dance.songkit import Hero,Score
from cube_dance.program import Knob,Pad

API = 1
SONG = {"title": "Interference - Live", "artist": "Simian Mobile Disco", "bpm": 122.02, "seconds": 315}
SWATCHES = {"gas":"#084aff","core":"#299aff","peak":"#ffbf06","hot":"#fff5b4"}
KNOBS = {"peaks":Knob(4,1,9),"detune":Knob(1,0,2.25)}
PADS = {"quench":Pad("hold","gas"),"ignite":Pad("fire","peak")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    front = cube.rails & (z>abs(x))
    tubes = []
    for edge in (front&(y<0),front&(y>0)):
        i = np.flatnonzero(edge)
        # On the actual truss three depths of the gas jet are visible.
        u = (x[i]+.85)/1.7
        hole = np.floor(27*u)
        aperture = np.abs(27*u-hole-.5)
        height = np.where(abs(y[i])>.94,0.,.51)+.19*(z[i]<.94)
        tubes.append((i,(hole+.5)/27,aperture,height.astype(np.float32)))
    j = np.flatnonzero(cube.posts)
    k = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    a = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(),hero=Hero("lead",325,1120),tubes=tubes,
                risers=(j,(y[j]+.87)/1.74,np.sign(x[j]),z[j]>0,(abs(x[j])>.94)),
                vents=(k,(1-z[k])*.5,y[k]>0,np.sign(x[k])),
                ends=(a,x[a]>0,y[a]>0,cube.diagonals[a]),
                time=0.,slip=0.,tune=0.,pitch=.5,call=0,age=9.,kick=9.,clap=9.,bass=0.,
                clap_side=1,start=0,burst=99.,act=0,old=False,tip=.5)


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.008)
    pos,amount = i[j],a[j].astype(np.float32)
    for ch in range(3):
        rgb[pos,ch] += amount*tone[ch]


def render(f,rgb):
    m,c = f.state,f.colour
    if f.discontinuity:
        m.update(hero=Hero("lead",325,1120),time=0.,slip=0.,tune=0.,pitch=.5,call=0,
                 age=9.,kick=9.,clap=9.,bass=0.,start=0,burst=99.,act=0,old=False,tip=.5)
    h = m["hero"]
    s = m["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    if (s.drop or (chorus and not m["old"] and f.energy>.15)) and m["burst"]>2:
        m.update(start=e.beats,act=max(1,s.drops),burst=0.,slip=0.,kick=0.)
        if chorus:
            m["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    m["old"] = chorus
    if f.pad["ignite"].pressed:
        m.update(burst=0.,kick=0.)
    m["time"] += b
    m["burst"] += b
    m["age"] += b
    m["kick"] = 0. if e.kick else m["kick"]+b
    m["clap"] = 0. if e.snap else m["clap"]+b
    if e.snap:
        m["clap_side"] *= -1
    if h.note or (h.on and abs(h.pitch-m["pitch"])>.18 and m["age"]>.26):
        m.update(age=0.,pitch=h.pitch,call=m["call"]+1)
    n = e.beats-m["start"]
    act = m["act"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else m["kick"]%1
    t,kick,clap,burst = m["time"],m["kick"],m["clap"],m["burst"]
    m["bass"] += (e.rumble-m["bass"])*(1-np.exp(-b/.095))
    bass = m["bass"]
    offbeat = max(0.,1-abs(phase-.51)*5)*min(1.,e.air*3.5)
    note = max(np.exp(-m["age"]/.45),h.level*.84)
    full = min(1.,max(0.,(12-burst)/2))
    flat = max(float(f.pad["quench"].held),min(1.,max(0.,min(burst-2.88,4.05-burst)*12)))
    blast = max(0.,1-abs(burst-4.6)/.65)
    go = max(full,s.drive)
    light = max(full,s.light)*(.23+.77*min(1.,max(0.,s.togo/8)))
    gas = go*(1-flat)
    alive = min(1.,.2+3*f.energy)
    mirror = n//8%2
    answer = n//16%2
    scene = (s.scene+act)%3
    peaks = int(round(f.knob["peaks"])) + (scene-1 if go>.55 else 0)
    peaks = max(1,peaks)
    direction = 1 if (mirror+act)%2 else -1
    # Phase difference of the two sources. At rest the standing wave is
    # fixed. The bass tugs the nodes and detuning sends them walking.
    m["slip"] += b*f.knob["detune"]*direction*(.06+.17*go+.23*s.storm+.72*full)*(1-flat)
    m["tune"] += ((m["pitch"]-.5)*1.4-m["tune"])*(1-np.exp(-b/.10))
    offset = m["slip"]+m["tune"]+.45*bass
    for top,(i,u,aperture,height) in enumerate(m["tubes"]):
        q = 1-u if top and act%2==0 else u
        if act>=4 and full:
            # Final collision, peaks travelling in from both ends.
            q = abs(q-.5)*2
        lag = -offset if top and answer else offset
        if top:
            lag += .5*(act%2)+.28*e.crack
        a = TAU*(peaks*q+lag)
        # Squared pressure envelope for two counterpropagating tones.
        ratio = .38+.56*min(1.,h.shine+bass)
        pressure = (1+ratio**2+2*ratio*np.cos(a))/(1+ratio)**2
        if act>=3 and top:
            pressure *= .61+.39*np.cos(TAU*(q*2-offset))
        opening = aperture<(.235+.135*pressure)
        if top and not full:
            # In the verse only the tallest spouts reach the roof.
            opening &= pressure > (.48 if s.storm>.5 else .78)
        pilot = np.clip((pressure+.27-height)*5,0,1)*opening
        strength = (gas*(.29+.53*s.storm+.46*full) if top else .59+.30*go)
        peak = np.clip((pressure-.57)*3.8,0,1)*opening*(1-flat)
        add(rgb,i,c["gas"],pilot*(1-.9*peak)*strength*light)
        add(rgb,i,c["peak"],peak*strength*light)
        # One fresh attack picks out a particular jet and its reflected twin.
        centre = .12+.76*m["pitch"]
        if m["call"]%2:
            centre = 1-centre
        if top:
            centre = 1-centre
        tip = np.clip((.083-abs(q-centre))*28,0,1)
        add(rgb,i,c["hot"],tip*(.15+.96*note)*s.hero_light*(1-flat)*(gas*max(full,s.storm) if top else 1.))
        if not top:
            add(rgb,i,c["core"],(height<.35)*(aperture<.3)*(.26+.65*flat)*light)
        elif blast and not flat:
            add(rgb,i,c["hot"],opening*.87*blast)

    # End tubes turn the two pressure readings into actual heights. Large
    # separate packets of gas shoot up the posts with every kick.
    j,v,side,front,outer = m["risers"]
    # The gas column takes a moment to respond when the pitch jumps.
    m["tip"] += (m["tune"]-m["tip"])*(1-np.exp(-b/.22))
    pressure_phase = m["slip"]+.45*bass+m["tip"]
    high = .5+.5*np.cos(TAU*(pressure_phase+.21*side+.18*(~front)))
    level = .09+(.22+.43*gas+.22*bass)*high+.11*note+.19*full
    level = level+(1-level)*blast
    level = level*(1-flat)
    y = v
    if full and burst<3:
        if act==2:
            y = 1-v
        elif act==3:
            y = np.where(side>0,1-v,v)
        elif act>=4:
            y = 2*abs(v-.5)
    jet = level-y+.04*np.sin(24*y-9*t+side*1.6)+.05*outer
    flame = np.clip(jet*17,0,1)
    edge = np.clip((.12-abs(jet))*16,0,1)
    front_gain = np.where(front,1.,.19*outer*gas)
    ripple = .71+.29*np.cos(17*y-8*t+side)
    add(rgb,j,c["gas"],flame*front_gain*ripple*light*(.51+.52*go))
    add(rgb,j,c["peak"],edge*front_gain*light*(1-flat)*(.7+.48*note))
    gap = 1.84*kick-y-.07*side*answer
    punch = np.clip((.34-abs(gap-.11))*12,0,1)*max(0.,1.15-kick)
    add(rgb,j,c["core"],punch*gas*light*(front|outer)*.78)
    if full:
        add(rgb,j,c["hot"],(abs(gap)<.09)*gas*light*full*front*.62)
    # The snare vents the two ends in turn. Hat on the small blue jets
    # set into the upper pipe, never on the same strip as the bass.
    k,d,up,right = m["vents"]
    wind = abs(d-1.37*clap+.08*(right==m["clap_side"]))
    add(rgb,k,c["core"],(wind<.16)*light*gas*(.94-.60*(right!=m["clap_side"])))
    add(rgb,k,c["hot"],up*(np.cos(36*d)>.23)*offbeat*gas*light)
    if full:
        add(rgb,k,c["gas"],(np.cos(13*d+TAU*offset)>.08)*full*gas)
    a,right,up,cross = m["ends"]
    valve = (right==bool(mirror))^up
    add(rgb,a,c["gas"],(~up)*cross*(.21+.68*bass)*light*(1-flat))
    add(rgb,a,c["peak"],valve*(~cross)*light*gas*(.57*e.crack+.22*full))
    # Limit stacked highlights where the blue roots meet a yellow crest.
    np.minimum(rgb,.83,out=rgb)
    rgb *= alive
