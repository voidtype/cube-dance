"""A foil sail tacks towards a white sun on the top right. The high line
picks holes in the silver. The first drop burns from the hub to four
vermilion tips, leaving the naked spars tumbling. They furl in the lull.
On the second pass the two pairs shear apart and spin against one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Icarus","artist":"1991, TW3LVE","bpm":174.0,"seconds":201}
SWATCHES = {"foil":"#a7caff","sun":"#fff2c9","spar":"#4141fd","coal":"#ff2206","heat":"#ff7941"}
KNOBS = {"tack":Knob(1.,.2,2.), "span":Knob(1.,.55,1.6)}
PADS = {"flare":Pad("fire","sun"),"shear":Pad("hold","coal")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    deep = cube.rails & (abs(z)<abs(x))
    i = np.flatnonzero(~deep)
    u,v = x[i],y[i]
    phase = np.arctan2(v,u)/TAU
    # Where the tips of four spars project on the front and rear squares.
    # Different distances within the truss separate foil from its ribs.
    edge = np.maximum(abs(u),abs(v))>.96
    front = z[i]>0
    axis = np.hypot(u,v)
    j = np.flatnonzero(deep)
    return dict(score=Score(),hero=Hero("lead",345,1120),face=i,phase=phase,
                front=front,edge=edge,radius=axis,holes=cube.rng.random(len(i)).astype(np.float32),
                rib=(abs(z[i])>.965)|cube.diagonals[i],fins=j,along=z[j],
                pair=np.sign(x[j]*y[j]),high=y[j]>0,diag=cube.diagonals[i],
                sun=np.sqrt((x-1)**2+(y-1)**2+(z-1)**2),t=0.,turn=.125,
                pivot=0.,tug=0.,low=0.,flare=9.,kick=9.,slap=9.,age=9.,
                pitch=.5,hand=1,start=0,passage=0,bare=0.,burn=9.,roll=1)


def add(rgb,i,colour,value):
    j = np.flatnonzero(value>.01)
    q,w = i[j],value[j].astype(np.float32)
    for k in range(3):
        rgb[q,k] += w*colour[k]


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",345,1120),t=0.,turn=.125,pivot=0.,tug=0.,low=0.,
                 flare=9.,kick=9.,slap=9.,age=9.,start=0,passage=0,bare=0.,burn=9.,roll=1)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        a.update(start=e.beats,passage=s.drops,turn=.125,t=0.,burn=0.,tug=0.)
        if f.track and f.track.phrase:
            a["passage"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                         for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    a["t"] += b
    n,t = e.beats-a["start"],a["t"]
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["slap"] = 0. if e.snap else a["slap"]+b
    a["flare"] = 0. if f.pad["flare"].pressed else a["flare"]+b
    a["age"] += b
    a["burn"] += b
    if h.note or (h.on and a["age"]>.26 and abs(h.pitch-a["pitch"])>.18):
        a.update(age=0.,hand=-a["hand"],pitch=h.pitch)
        a["tug"] += .013+.024*h.pitch
    if e.snap:
        a["roll"] *= -1
    blaze = max(0.,min(1.,(12-s.since)/3))
    go = max(blaze,s.drive)
    hot = max(blaze,s.storm*go if s.drops else 0.)
    a["bare"] += (hot-a["bare"])*(1-np.exp(-b/(.48 if hot>.5 else 3.)))
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-b/.13))
    low,bare = a["low"],a["bare"]
    second = a["passage"]>=2 or f.pad["shear"].held
    reverse = -1 if n//16%2 else 1
    # A slack sail changes heading every other bar. Under load the
    # pitch of a note yanks it forward, the sub winds up the roll.
    lift = max(0.,1-s.togo/32)
    step = a["tug"]*(1-np.exp(-b/.16))
    a["tug"] -= step
    rate = .012+.025*go+.046*bare+.025*low+.042*lift
    a["turn"] = (a["turn"]+reverse*(step+b*rate)*f.knob["tack"])%1
    a["pivot"] += b*(.26+.56*go)
    tilt = np.sin(a["pivot"])*(.04+.09*bare)
    turn = a["turn"]
    i = a["face"]
    front = a["front"]
    # Only the narrow outer strip catches the reflection behind the sail.
    depth = np.where(front,1.,.04+a["edge"]*(.16*bare+.16*blaze)).astype(np.float32)
    phase = a["phase"] + tilt*(a["radius"]-1)+(.08*~front).astype(np.float32)
    if second:
        phase2 = phase+turn-.25
    else:
        phase2 = phase-turn-.25
    # Shortest distance to either end of each boom, in turns.
    p = 2*(phase-turn)
    q = 2*phase2
    gap1 = abs(p-np.rint(p))*.5
    gap2 = abs(q-np.rint(q))*.5
    gap = np.minimum(gap1,gap2)
    width = (.025+.011*low+.014*blaze)*f.knob["span"]
    if n//8%2:
        width = width*np.where(gap1<gap2,1.28,.69)
    tip = np.clip((width-gap)*165,0,1)
    # Pinholes accumulate near the sun. Creases travel across the four
    # triangular panels until their centres burn away in a single beat.
    fold = np.cos(50*phase+4*np.sin(a["pivot"])-t*1.4)
    pores = a["holes"]>(.055+.36*lift+.16*h.shine)
    panel = ((gap>.064)&(gap<.104)&pores&(fold>.05))|((gap>.06)&a["rib"]&(fold>.71))
    add(rgb,i,c["foil"],panel*depth*(1-bare)*(.42+.20*go+.15*h.level))
    # Between columns of light the empty centre is the hole in the sail.
    heat = max(blaze*.78,bare)
    behind = gap-width
    tail = np.clip(1-abs(behind-.022)/.013,0,1)
    add(rgb,i,c["spar"],tail*depth*(.36+.60*go))
    add(rgb,i,c["foil"],tip*depth*(1-heat)*(.52+.29*go))
    add(rgb,i,c["coal"],tip*depth*heat*1.25)
    add(rgb,i,c["heat"],(gap<.012)*depth*heat*(.48+.42*low))
    if a["burn"]<1.5:
        fire = abs(a["radius"]-(.82+.48*a["burn"]))
        add(rgb,i,c["heat"],np.clip((.19-fire)*10,0,1)*depth*.94)
    # Drum and bass. A kick flings both lower spar ends apart. A snare
    # tears two opposite pieces of foil away into the depth of the rig.
    k,r = a["kick"],a["slap"]
    sweep = abs(abs(a["phase"]+.25)-min(.48,.53*k))
    add(rgb,i,c["coal"],np.clip((.066-sweep)*55,0,1)*depth*go*max(0.,1-k))
    j,z = a["fins"],a["along"]
    pair = a["pair"]==a["roll"]
    shred = abs(z-.85+2.38*r)
    add(rgb,j,c["foil"],np.clip((.33-shred)*8,0,1)*pair*go*.72)
    ridge = np.cos(8*z-5*a["pivot"]+a["pair"]*2)
    add(rgb,j,c["spar"],(~pair)*(ridge>.35)*(z>-.37)*(.21+.78*low)*go)
    add(rgb,j,c["coal"],(abs(z-.5+.78*low)<.19)*pair*go)
    hiss = max(0.,1-abs(f.audio.beat-.51)*5)*min(1.,e.air*3)
    add(rgb,i,c["foil"],a["diag"]*front*hiss*.48)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    # The voice draws a white, punctured glint on one pair at a time.
    # The pitch places a separate incandescent rim round the fixed sun.
    voice = max(h.level,np.exp(-a["age"]/.49))
    near = gap1 if a["hand"]>0 else gap2
    cut = (near<.012+.009*voice)&front
    add(rgb,i,c["sun"],cut*voice*s.hero_light)
    d = a["sun"]
    flare = max(0.,1-a["flare"]/1.8)
    rad = .28+.26*a["pitch"]+.35*lift+.33*voice+.72*flare
    corona = np.clip((.14-abs(d-rad))*18,0,1)
    rgb += (corona*(.38+.54*voice+.28*flare)*s.hero_light)[:,None]*c["sun"]
    core = d<.245+.08*voice
    rgb[core] += c["sun"]*(.41+.28*voice)*s.hero_light*(1-.8*bare)
    rgb *= min(.86,.21+3*f.energy)
