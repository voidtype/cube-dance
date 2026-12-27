"""Devil among the tailors. Nine notched ivory skittles line a horseshoe round the crowd.
The bass draws back a red ball on a chain. The rasp of the lead jerks it short of the pins.
At the break they stand alone. On the drop the ball sweeps them off the table in order,
flinging chips down the sides, then winds the chain around the post. On the last throw
the ball splits and the two halves take the pins from the ends inwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"The Devil's Den", "artist":"Skrillex, Wolfgang Gartner", "bpm":128.0, "seconds":292}
SWATCHES = {"oxblood":"#b10705", "ball":"#ff1000", "ivory":"#ffdc97", "steel":"#80688f", "fire":"#ff4b09"}
KNOBS = {"swing":Knob(1.,.54,1.35), "links":Knob(1.,.3,1.6)}
PADS = {"strike":Pad("fire","ball"), "split":Pad("hold","fire")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    r = np.maximum(abs(x),abs(y))
    # Distance along the board in edge lengths, with zero at the centre pin.
    u = np.where(abs(x)>abs(y), np.sign(x)*(1+.5*y/r),
                 np.where(y<0,.5*x/r,np.sign(x)*2-.5*x/r))
    face = np.flatnonzero((z>.73)&(r>.73))
    u = u[face]
    loc = np.arange(-4,5,dtype=np.float32)*.3125
    pin = np.argmin(abs(u[:,None]-loc),axis=1)
    offset = (u-loc[pin])*np.where(loc[pin]>0,-1.,1.).astype(np.float32)
    side = np.flatnonzero((abs(z)<.73)&cube.rails)
    return dict(score=Score(),hero=Hero("lead",375,1150),face=face,u=u,loc=loc,pin=pin,
                offset=offset,outer=r[face]>.9,lace=cube.diagonals[face],side=side,
                depth=(.73-z[side])/1.46,sx=x[side]>0,sy=y[side]>0,
                hit=np.full(9,99.),age=99.,snap=9.,kick=9.,time=0.,swing=0.,force=0.,
                start=0,turn=1,second=False,low=0.,jerk=0.,note=9.,pitch=.4,count=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",375,1150),age=99.,snap=9.,kick=9.,time=0.,swing=0.,
                 force=0.,start=0,second=False,low=0.,jerk=0.,note=9.)
        v["hit"].fill(99.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,second=s.drops>=3)
        if f.track and f.track.phrase:
            v["second"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12)>=3
    n = e.beats-v["start"]
    scene = s.scene%3
    smash = s.drop or f.pad["strike"].pressed
    v["age"] = 0. if smash else v["age"]+b
    v["kick"] = 0. if e.kick or smash else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["turn"] *= -1
    age,k,clap = v["age"],v["kick"],v["snap"]
    release = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,release)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    bass = v["low"]
    v["time"] += b
    v["note"] += b
    v["jerk"] *= np.exp(-b/.34)
    if h.note or (h.on and v["note"]>.25 and abs(h.pitch-v["pitch"])>.17):
        v.update(note=0.,pitch=h.pitch,jerk=1.,count=v["count"]+1)
        v["force"] += .21+.24*h.pitch
    pull = v["jerk"]
    twist = v["force"]*(1-np.exp(-b/.11))
    v["force"] -= twist
    wind = max(0.,min(1.,1-s.togo/10))
    v["swing"] += (twist+b*(.37+.98*go+.46*bass+.47*(n//8%2)))*(1-.92*wind)
    double = (v["second"] and (age<16 or scene==1)) or f.pad["split"].held
    if smash:
        v["hit"].fill(99.)
    v["hit"] += b
    # The first pass is ballistic. The chain shortens with each turn afterwards.
    if age<1.65:
        t = age/1.65
        centre = -1.46+2.92*(.45*t+.55*t*t)
        if double:
            centre = min(0.,centre*1.35+.51)
        fallen = (v["loc"]<=centre+.085)
        if double:
            fallen |= v["loc"]>=-centre-.085
        v["hit"][fallen & (v["hit"]>9)] = 0.
    elif age<8:
        t = age-1.65
        centre = 1.39*np.cos(t*(1.9+.31*t))*(1-.081*t)
        if double:
            centre *= np.sin(min(1.,t*2)*np.pi/2)
    else:
        reach = (.74+.43*go+.29*bass)*f.knob["swing"]
        centre = min(1.55,reach)*np.sin(v["swing"])
        if scene==1:
            centre = .62*centre + (.51 if n//4%2 else -.51)
        if n//16%2:
            centre *= -1
        centre = centre*(1-wind)-1.49*wind
        if e.kick and go>.53:
            v["hit"][np.argmin(abs(v["loc"]-centre))] = 0.
    # The kick resets the pins from the centre. Each pin has a foot,
    # a black waist and a pale head which flies off when knocked down.
    u,pin,off = v["u"],v["pin"],v["offset"]
    a = v["hit"][pin]
    down = np.clip((a-1.28)*2.1,0,1)
    shock = np.maximum(0.,1-abs(abs(u)-k*2.25)*3.5)
    width = .067+.014*bass+.028*shock
    foot = (off>-.089)&(off<-.003)
    cap = (off>.041)&(off<width+.025)
    standing = down*(.35+.31*go+.22*shock)
    chip = (abs(off-(.03+.18*a))<.075)*np.maximum(0.,1-a)
    bone = cap*standing + chip
    feet = foot*standing*(.58+.62*bass)*v["outer"]
    coal = np.zeros_like(u)
    if age<8:
        coal += (abs(np.sin(11*u-3*age))<.54)*.76*(1-down)
    # Suspended chain runs over the crown. Snare yanks the hook to
    # the other side. Short links alternate between truss chords.
    winch = 1.5*v["turn"]-.34*np.sin(1.6*v["time"])
    length = (u-winch+2)%4-2
    hook = abs(length)<.073+.13*np.exp(-clap/.28)
    links = (length*(6+2*(n//16%2))-.72*v["swing"]+.41*v["outer"])%1
    steel = feet+(links<.38)*(abs(u)>1.32)*(.51+.35*go)*f.knob["links"]
    steel += (abs(abs(u)-1.5)<.19)*v["lace"]*go
    red = hook*(.69+.31*pull)
    arc = abs(abs(u)-1.94+1.6*clap)<.139
    red += arc*max(0.,1-clap)*go
    # A wide crimson skid behind the ball, with a moving catchlight on each rasp.
    gap = abs(abs(u)-abs(centre)) if double else abs(u-centre)
    size = .155+.05*bass+.064*pull+.06*release
    skid = np.clip((size+.17+.09*go-gap)*12,0,1)
    red = np.maximum(red,(gap<size)*1.15)
    iron = coal*(1-skid)+np.clip((size+.07-gap)*18,0,1)
    gleam = (gap<.043+.052*h.level)*(.54+.46*pull)
    gleam += (abs(gap-size)<.028)*release*.64
    background = s.light*(1-.84*wind)
    i = v["face"]
    for ch in range(3):
        base = bone*c["ivory"][ch]+steel*c["steel"][ch]
        rgb[i,ch] += ((base*(1-skid)+iron*c["oxblood"][ch]+red*c["ball"][ch])*background
                      +gleam*c["ivory"][ch]*s.hero_light)

    # Pin fragments are thrown down the return lanes. A snare sends the
    # top pair back at the player and bass drags the lower pair away.
    j,d = v["side"],v["depth"]
    flight = np.where(v["sy"],1-1.42*clap,1.43*k)
    smash_lane = abs(d-flight)<.107+.08*release
    sparks = abs(np.sin(10*d-4*v["time"]+v["sx"]*2))<.4
    tail = (d<.12+.54*bass)*sparks
    chips = np.maximum(smash_lane*go,tail*release)
    rgb[j] += (chips*(.68+.28*release)*background)[:,None]*c["fire"]
    rgb[j] += (tail*go*.43*background)[:,None]*c["oxblood"]
    rgb *= min(1.,.15+3.1*f.energy)
