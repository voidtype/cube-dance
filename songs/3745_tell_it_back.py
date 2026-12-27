"""A lyrebird rehearses a shutter, an alarm and a chainsaw. It listens on
one front post, then repeats the call a beat later behind it. Bronze tail
feathers rise out of the fern bed with the sub. For the first chorus they
flip over its head into a trembling silver fan and it throws back all three
calls. For the second it combs the fan sideways in two opposing sweeps.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title":"Topic - Tell Something Back","artist":"Psycho Playa","bpm":122.14,"seconds":103}
SWATCHES = {"fern":"#009345","bronze":"#e67417","quill":"#ffbc45",
            "alarm":"#ff1906","silver":"#beddea","click":"#fff9dc"}
KNOBS = {"Plume":Knob(1,.65,1.3),"Echo":Knob(1,.5,2)}
PADS = {"Display":Pad("fire","silver"),"Saw":Pad("hold","quill")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    p = np.flatnonzero(z>.77)
    # The outer two plumes bend towards one another above the bird.
    u = np.where(abs(x)>abs(y),1+.5*y,np.where(y>0,2-.5*abs(x),.5*abs(x)))
    posts = np.flatnonzero(cube.posts)
    low = np.flatnonzero((y<-.78)&(z<.77))
    high = np.flatnonzero((y>.78)&(z<.77))
    return dict(score=Score(),hero=Hero("lead",260,635),p=p,u=u[p],side=np.sign(x[p]),
                lane=g.lane[p].astype(np.float32),posts=posts,
                x=x[posts],y=y[posts],z=z[posts], low=low, high=high,
                bed=np.where(abs(z[low])<abs(x[low]),1-z[low],3-abs(x[low])),
                tree=z[high]+.71*x[high],time=0.,bass=0.,kick=9.,snap=9.,fan=99.,
                start=0, calls=[], index=0, pitch=.5, singing=False, tilt=0.)


def lay(rgb,i,c,b):
    pick = np.flatnonzero(b>.018)
    if len(pick):
        ix,w = i[pick],b[pick].astype(np.float32)
        for k in range(3):
            rgb[ix,k] += c[k]*w


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(calls=[],hero=Hero("lead",260,635),kick=9.,snap=9.,fan=99.,start=0,index=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    t = v["time"]
    v["fan"] += dt
    if s.drop or f.pad["Display"].pressed:
        v["fan"],v["start"] = 0.,e.beats
    n = e.beats-v["start"]
    scene = (s.scene+n//16)%3
    mode = (n//8+s.drops)%3
    fan = v["fan"]
    show = np.clip((13-fan)/4,0,1)
    go = max(s.drive,show)
    second = s.drops>=2
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.13))
    low = v["bass"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    k,a = v["kick"],v["snap"]
    turn = 1-2*(n//8%2)
    v["tilt"] += (turn-v["tilt"])*(1-np.exp(-dt/.55))
    # Feet disturb the ferns. A kick sends a pair of fronds swinging outward.
    i,q = v["low"],v["bed"]
    fern = np.cos(q*(7+scene)+.9*np.sin(t*2+q))>.54
    lay(rgb,i,c["fern"],fern*(.41+.48*go)*(.58+.65*low))
    if k<1.15:
        d = abs(q-2.92*k)
        lay(rgb,i,c["quill"],(d<.39)*(.27+.57*go)*(1-.61*k))
    # Suspended leaves close together like shutter blades on a snare.
    i,q = v["high"],v["tree"]
    if a<1:
        blade = abs(abs(q)-max(0.,1.36-a*2.4))<.23
        lay(rgb,i,c["silver"],blade*(1-a)*(.24+.61*go))
    lay(rgb,i,c["fern"],(np.sin(12*q+turn*t)>.86)*(.37+.57*e.air)*go)
    i,u,side,lane = v["p"],v["u"],v["side"],v["lane"]
    # A small chestnut body and a pair of arched, barred feathers.
    chest = abs(u-.13-.09*np.sin(t*1.57)*side)
    lay(rgb,i,c["bronze"],(chest<.062+.04*low)*(.56+.34*e.thump))
    foot = abs(u-(.16+min(1,k*2)*.47))
    lay(rgb,i,c["quill"],(foot<.095)*max(0.,1-k)*go)
    sway = side*(.22*v["tilt"]+.13*np.sin(t*1.57))+.12*(lane-.5)
    length = min(1.97,(.61+.32*go+.58*low)*f.knob["Plume"]+.17*e.thump)
    tip = length+sway
    d = tip-u
    bars = (np.cos(20*d+lane*1.3)>.24)
    stem = (u>.48)&(d>0)
    fronds = (u>.24)&(u<.54)&(np.sin(34*u+side*1.5+2.2*t)>.03)
    lay(rgb,i,c["fern"],fronds*(.61+.52*low))
    lay(rgb,i,c["bronze"],stem*(bars*.69+.04)*(1-.63*show)*(.64+.36*go))
    lay(rgb,i,c["quill"],(abs(d)<.072)*(.66+.33*low))
    # The clap rolls a red shutter over both curled ends.
    if a<.93:
        shut = abs(u-(1.96-1.38*a))<.18
        lay(rgb,i,c["alarm"],shut*(1-.76*a)*(.38+.62*go))
    if show:
        # A silver curtain that opens along the shafts, then ripples in rows.
        swing = side*.31*np.sin(fan*2.35) if second else 0.
        row = 4.4*u+swing+.41*lane+fan*(1 if second else -1)
        gleam = np.cos(row*6.283+.32*np.sin(14*t+11*lane))
        plume = (u>.40)&(u>1.22-min(1.,fan*1.7)+swing)
        lay(rgb,i,c["silver"],plume*(.04+.69*(gleam>-.10))*show)
        lay(rgb,i,c["quill"],(u>1.46)*(gleam<-.72)*show*.76)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(1-.28*h.shine)
    # Record each phrase as an onset and a release, including repeated
    # syllables on one pitch. The back pair plays these same events late.
    calls = v["calls"]
    changed = h.on and abs(h.pitch-v["pitch"])>.16 and calls and t-calls[-1][0]>.3
    if h.note or changed or f.pad["Saw"].pressed or s.drop:
        v["index"] += 1
        v["pitch"] = h.pitch
        calls.append([t,.16,h.pitch,1 if v["index"]%2 else -1,mode])
    if calls and h.on and v["singing"]:
        calls[-1][1] = max(.16,t-calls[-1][0])
    v["singing"] = h.on
    v["calls"] = [r for r in calls if t-r[0]<r[1]+2.7][-16:]
    i,x,y,z = v["posts"],v["x"],v["y"],v["z"]
    delay = f.knob["Echo"]
    for start,duration,pitch,side,which in v["calls"]:
        for back in (False,True):
            age = t-start-(delay if back else 0)
            if age<0 or age>duration+.38:
                continue
            hit = min(1.,1-(age-duration)/.38)*(.61 if back else 1.)
            call = (z<0 if back else z>0)&(x*side>0)
            fly = y-(pitch-.5)*1.21
            if which==0 or show:
                shutter = abs(fly)<.19+.15*np.exp(-age*6)
                lay(rgb,i,c["click"],call*shutter*hit*s.hero_light)
            if which==1 or show:
                alarm = np.sin(age*10)>.0
                block = abs(fly+(.24 if alarm else -.24))<.24
                lay(rgb,i,c["alarm" if alarm else "quill"],block*call*hit*s.hero_light)
            if which==2 or show:
                teeth = np.cos(21*y-age*15)>.05
                lay(rgb,i,c["quill"],call*teeth*(abs(fly)<.64)*hit*s.hero_light)
    if f.pad["Saw"].held:
        lay(rgb,i,c["quill"],(z>0)*(np.sin(y*24-t*15)>.03)*.92)
    rgb *= min(1.,.21+f.energy*3)
