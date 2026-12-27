"""A two-part mould runs on the breakbeat. The kick shuts the jaws, sub
turns a blue feed screw and each funk stab shoots raspberry resin from one
gate. A snare throws the cast free. At the drop the seam bursts into fins
and a pink copy of the frame springs backwards, tethered by its sprue.
Later shots use a split gate and the mould changes its parting plane."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Funkinection - CELLARDORE Remix","artist":"Xtreme Project, Cellardore","bpm":130.0,"seconds":330}
SWATCHES = {"steel":"#2864c8","edge":"#76cfff","resin":"#ff0053","gloss":"#ffb5d1"}
KNOBS = {"stroke":Knob(1,.30,1.35), "pressure":Knob(1,.40,1.6)}
PADS = {"inject":Pad("fire","resin"),"eject":Pad("fire","gloss")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    horizontal = cube.rails & (abs(z)>abs(x))
    side = np.flatnonzero(cube.rails & ~horizontal)
    front = np.flatnonzero(cube.posts|horizontal)
    # Unroll the face from its top midpoint. Each gate can feed both
    # directions without a jump in distance where the runner turns.
    rim = np.where(cube.posts,2-np.sign(x)*y,np.where(y>0,x,4-x))
    rim = np.where(cube.posts & (x<0),6+y,rim)%8
    rim = rim[front].astype(np.float32)
    gates = []
    for source in (0,2,4,6):
        d = abs(rim-source)
        gates.append(np.minimum(d,8-d))
    return dict(hero=Hero("stab",310,760),score=Score(),gates=gates,
                face=front,rim=rim,depth=z[front],upright=cube.posts[front],
                tool=np.where(cube.posts[front],y[front],x[front]),
                lane=np.where(cube.posts[front],np.sign(x[front]),np.sign(y[front])),
                lip=np.maximum(abs(x[front]),abs(y[front]))>.95,
                side=side,feed=z[side],bank=np.sign(x[side]*y[side]),
                corner=np.flatnonzero(cube.corners),x=x,y=y,z=z,diag=cube.diagonals,
                count=0,t=0.,kick=9.,snap=9.,shot=9.,low=0.,spin=0.,gate=0,
                split=0.,eject=9.,pitch=.5,flip=1,run=0.,pressure=0.)


def add(rgb,i,c,v):
    j = np.flatnonzero(v>.008)
    q,w = i[j],v[j].astype(np.float32)
    for k in range(3):
        rgb[q,k] += w*c[k]


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("stab",310,760),count=0,t=0.,kick=9.,snap=9.,shot=9.,
                 low=0.,spin=0.,gate=0,split=0.,eject=9.,run=0.,pressure=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        a.update(count=0,t=0.,run=0.)
    elif e.beat:
        a["count"] += 1
    a["t"] += b
    n,t = a["count"],a["t"]
    act = (s.scene+max(0,s.drops-1))%4
    alt = 1 if n//8%2 else -1
    burst = max(0.,min(1.,(12-s.since)/3))
    go = max(burst,s.drive)
    a["low"] += (max(e.rumble,f.audio.bass)-a["low"])*(1-np.exp(-b/.105))
    low = min(1.,a["low"])
    a["spin"] += b*alt*(.18+2.15*low)*(.25+.75*go)
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["snap"] = 0. if e.snap else a["snap"]+b
    if e.snap:
        a["flip"] *= -1
    a["shot"] += b
    if h.note or f.pad["inject"].pressed or s.drop:
        a.update(gate=(a["gate"]+(1 if h.pitch<.43 else -1))%4,
                 pitch=h.pitch,shot=0.,run=0.,pressure=1.)
    a["pressure"] = max(.62*h.level,a["pressure"]*np.exp(-b/.73))
    a["run"] += b*(3.8+3.7*a["pitch"])*f.knob["pressure"]
    # The clamp is very fast on the way in. The release has recoil.
    k,r = a["kick"],a["snap"]
    close = max(0.,1-k/.86)**2
    snap = max(0.,1-r/.64)
    gap = .51-.48*close+.22*snap+.06*np.sin(t*np.pi)
    a["split"] += (gap*f.knob["stroke"]-a["split"])*(1-np.exp(-b/.065))
    # First burst throws one copy; on later drops copies are ejected
    # in opposite directions on successive claps.
    a["eject"] += b
    if s.drop or f.pad["eject"].pressed or (e.snap and a["eject"]>1.55 and
                        (burst>.1 or (s.drops and go>.55 and n%8>=4))):
        a["eject"] = 0.
    age = a["eject"]
    cast = max(0.,min(1.,(1.85-age)*1.7))
    fly = 1-2*min(1.,age/1.50)**1.7+.19*np.sin(age*10)*np.exp(-age)
    i = a["face"]
    u = a["tool"]
    slide = a["split"]
    depth = np.where(a["depth"]>0,1.,.075+.31*burst).astype(np.float32)
    # Dies straddle the same seam on both front edges. After 16 beats
    # the other pair take over. In the bridge the dies rack diagonally.
    post = a["upright"]
    clamped = post if (n//16+act)%2==0 else ~post
    lean = .18*a["lane"]*np.sin(t*np.pi/2) if act in (1,3) else 0.
    dist = abs(u+lean)-slide
    width = .24+.12*low+.07*burst
    die = clamped & (dist>=0)&(dist<width)
    jaw = clamped & (abs(dist)<.065)
    power = (.38+.50*go+.18*close)*depth
    add(rgb,i,c["steel"],die*power)
    add(rgb,i,c["edge"],jaw*power)
    # Off-beat hiss escapes through a comb in each die.
    hiss = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3.)
    add(rgb,i,c["edge"],(np.cos(33*u)>.4)*clamped*(dist<0)*hiss*depth*.70)
    # A second section of screw is visible between the dies. Its pitch
    # changes with the bass and its thread reverses in eight-beat runs.
    thread = np.sin(12*u+a["lane"]*1.3+6.283*a["spin"])
    add(rgb,i,c["steel"],(~clamped)*(thread>.19)*depth*(.32+.61*low))
    add(rgb,i,c["edge"],(~clamped)*(thread>.86)*depth*(.28+.50*go))
    j = a["side"]
    z,bank = a["feed"],a["bank"]
    winding = np.sin(15*z-6.283*a["spin"]+bank*1.57)
    add(rgb,j,c["steel"],(bank==alt)*(winding>.34)*(.24+.66*low)*go)
    # The sprue stretches out of the middle of the opening tool.
    if cast:
        wobble = fly+.11*np.sin(bank*3.9+age*12)
        add(rgb,j,c["resin"],(abs(z-wobble)<.26)*cast)
        add(rgb,j,c["gloss"],(abs(z-wobble)<.064)*cast)
        add(rgb,j,c["resin"],(bank==a["flip"])*(z>wobble)*(winding<-.48)*cast*.55)
        flex = np.sin(5*a["rim"]-8*age)
        panel = np.clip(1.25-abs(a["depth"]-fly+.19*flex)*2.1,0,1)
        add(rgb,i,c["resin"],panel*cast*a["lip"])
    # Frilly fins along the parting line. Kick squeezes the hot plastic
    # out sideways, the snare breaks the runners off at the corner ties.
    fin = (np.cos(26*u+alt*t*3)>.24)&(dist<.03)
    add(rgb,i,c["resin"],fin*clamped*depth*max(burst,.72*snap*go))
    j = a["corner"]
    select = (a["x"][j]*a["y"][j]*a["flip"]>0)
    front = a["z"][j]>0
    add(rgb,j,c["steel"],front*~a["diag"][j]*(.29+.46*low)*select)
    add(rgb,j,c["gloss"],front*select*a["diag"][j]*snap*(.26+.38*go))
    add(rgb,j,c["resin"],front*~select*a["diag"][j]*(.30+.70*go))
    rgb *= (1-.24*h.shine)*s.light
    # Every stab punches a fresh gate. The hot head is short, while
    # behind it a glossy solid part cools from its centre to its ends.
    d = a["gates"][a["gate"]]
    if burst or act in (1,3):
        d = np.minimum(d,4-d)
    lag = a["run"]-d
    hard = min(1.,a["pressure"]+.27*burst)
    body = (lag>-.12)*(lag<1.32+.52*low)
    tip = np.clip((.17-abs(lag))*22,0,1)
    add(rgb,i,c["resin"],body*depth*hard*s.hero_light)
    add(rgb,i,c["gloss"],tip*depth*.74*s.hero_light)
    add(rgb,i,c["resin"],(d<.23+.24*h.level)*depth*(.34+.72*h.level)*s.hero_light)
    rgb *= (.25+.75*min(1.,max(0.,s.togo/8)))*min(.84,.24+3*f.energy)
