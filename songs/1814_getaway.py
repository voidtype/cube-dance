"""Wastegash. A van with two lemon headlights leaves a telltale trail of vermilion.
Bass opens the leak, kick kicks the tail out, and snare splats stick then slide.
The first handbrake turn flings paint up all four posts. The second lands the van
on the ceiling and trailing ropes of paint fall past the first set of tyre tracks."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Wastegash", "artist":"Mutated Forms", "bpm":175.0, "seconds":266}
SWATCHES = {"paint":"#ff2502","primer":"#aa041d","edge":"#ff7030","lamp":"#efff87"}
KNOBS = {"leak":Knob(1,.32,1.6), "gears":Knob(1,.4,1.8)}
PADS = {"skid":Pad("fire","lamp"), "roof":Pad("toggle","paint")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    j = np.flatnonzero(cube.posts)
    i = np.flatnonzero(~cube.posts)
    u,v = x[i],z[i]
    m = np.maximum(abs(u),abs(v))
    u,v = u/m,v/m
    road = np.where(v>=abs(u),u,np.where(u>=abs(v),2-v,np.where(v<=-abs(u),4-u,6+v)))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    grain = cube.rng.random(cube.n).astype(np.float32)
    torn = np.sin(13*road+3*lane[i])+.38*np.sin(37*road+lane[i]*4)
    return dict(torn=torn, radius=abs((road+4)%8-4), hero=Hero("bass",44,255), score=Score(), i=i,j=j, road=road, floor=y[i]<0,
                near=z[i]>.76, tread=lane[i], fleck=grain[i], outer=abs(y[i])>.93,
                height=(y[j]+.8)/1.6, right=x[j]>0, front=z[j]>0, lane=lane[j],
                drip=grain[j], t=0., car=0., dir=1, first=0, k=9., sn=9., skid=90.,
                spill=0., side=1, push=0., speed=0., imprint=np.zeros(256,np.float32),
                last=0, wet=0., launch=0., high=False)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",44,255),k=9.,sn=9.,skid=90.,first=0,wet=0.,
                  car=0.,last=0,launch=0.,push=0.,spill=0.,high=False)
        st["imprint"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["t"] += dt
    t = st["t"]
    if s.drop:
        count = s.drops
        if f.track and f.track.phrase:
            parts = f.track.phrases
            count = sum(q.kind=="chorus" and (not m or parts[m-1].kind!="chorus")
                        for m,q in enumerate(parts) if q.time <= (f.track.elapsed or 0)+.15*s.span)
        st.update(first=e.beats,high=(count or s.drops)%2==0)
    n = e.beats-st["first"]
    scene = s.scene%4
    if s.drop or f.pad["skid"].pressed:
        st.update(skid=0.,car=0.,dir=-st["dir"],last=0)
        st["imprint"][:] = .85
    else:
        st["skid"] += dt
    skid = st["skid"]
    spin = max(0.,min(1.,(10-skid)*.5))
    go = max(spin,s.drive)
    raging = max(spin,go*s.storm)
    roof = (st["high"] and s.calm<5) ^ f.pad["roof"].active
    st["k"] = 0. if e.kick or s.drop else st["k"]+dt
    if e.snap:
        st.update(sn=0.,side=-st["side"])
    else:
        st["sn"] += dt
    k,a = st["k"],st["sn"]
    if h.note:
        st.update(spill=1.,push=st["push"]+.19,launch=h.pitch)
    st["spill"] *= np.exp(-dt/.53)
    st["wet"] += (max(h.level,e.rumble)-st["wet"])*(1-np.exp(-dt/.15))
    wet = st["wet"]
    leak = f.knob["leak"]
    # Through the hairpin, then accelerate out of the turn on the next bass hit.
    lurch = st["push"]*(1-np.exp(-dt/.19))
    st["push"] -= lurch
    pace = .16+.47*go+.29*raging+.29*e.thump+.16*(n//8%2)
    if scene==2:
        pace *= .68+wet*.75
    st["speed"] += (pace-st["speed"])*(1-np.exp(-dt/.22))
    if skid<2.5:
        st["car"] = .65*np.sin(skid*TAU)*st["dir"]
    else:
        st["car"] += st["dir"]*(dt*st["speed"]+lurch)*f.knob["gears"]
    car = st["car"]
    road,i = st["road"],st["i"]
    here = int(np.floor(32*car))
    mark = st["imprint"]
    mark *= np.exp(-dt/(3.4+3*go))
    mark[np.arange(min(st["last"],here)-3,max(st["last"],here)+4)%256] = .54+.46*wet
    st["last"] = here
    # The rear wheels leave unequal, broken skid marks. One pair stays on the front
    # as the van disappears round the back. The bass squirts paint out of the slit.
    track = st["floor"] != roof
    near = st["near"]
    lane = st["tread"]
    rear = (car-road)*st["dir"]
    lag = rear-8*np.rint(rear/8)
    off = lane*(.18+.18*wet)
    tyre = mark[np.floor((road+off)*32).astype(int)%256]
    torn = st['torn']
    run = (torn > .44-.41*wet*leak) | ((lag>.19)&(lag<1.16*leak))
    stain = np.maximum(tyre,near*(.38+.20*wet))
    tracklight = (run*(near | st['outer'] | (abs(lag)<.86))*stain*track*(.47+.48*go))[:,None]*c["paint"]
    tracklight += (track*near*(~run)*st["outer"]*.34)[:,None]*c["primer"]
    # Two wedges of rubber kick out from the front axle.
    radius = st['radius']
    skidmark = abs(radius-.12-1.66*min(.93,k))<.19+.19*wet
    tracklight += (skidmark*track*max(0.,1-k)*(.35+.74*go))[:,None]*c["edge"]
    # Splash off the opposite rail, alternating the point of impact with the snare.
    wall = abs((road-.73*st["side"]+4)%8-4)
    spray = abs(wall-1.76*min(1.6,a)) < .19+.18*go+.16*lane
    spots = ((st['fleck']>.75) | (torn>.14)) & (near | st['outer'])
    tracklight += (spray*spots*~track*max(0.,1-a*.62)*(.26+.8*go))[:,None]*c["edge"]
    if raging>.1:
        smear = np.sin(4.71*road+lane*2+1.6*t*st["dir"])
        tracklight += ((smear>.62-.31*spin)*~track*near*raging*(.41+.38*wet))[:,None]*c["paint"]
        tracklight += ((smear>.78)*st['outer']*~track*~near*spin*.71)[:,None]*c["paint"]
    # Black panel van. Bright front bumper and two separate sets of lights.
    body = track & (abs(lag)<.45)
    tracklight[body] = 0
    lamp = (abs(lag+.32)<.11) | (abs(lag+.075)<.064)
    tracklight[track&lamp] = c["lamp"]*(.79+.26*e.thump)
    tracklight[track&(abs(lag-.29)<.065)] = c["paint"]
    tracklight[track&(lag>.39)&(lag<.52+.61*st["spill"]*leak)] = c["edge"]
    rgb[i] = tracklight
    # Different speeds on each strip make the ragged edge of thrown paint.
    # Hold one side at the apex while the other runs back down under gravity.
    j,lane = st["j"],st["lane"]
    right,front = st["right"],st["front"]
    up = 1-st["height"] if roof else st["height"]
    late = right ^ bool(n//8%2)
    shift = .15*late+.24*(~front)+.12*lane
    if scene==1:
        up = np.where(late,1-up,up)
    if scene==3:
        shift += .19*np.sin(t*1.57+right*3.14)
    phase = np.clip(k-shift*.53,0,1.25)
    fling = np.maximum(0.,phase*(1.25-phase)*2.45)
    if skid<1.6:
        fling = np.minimum(1.,(skid+.19)*1.5)
    height = (.14+.18*wet+.14*st["spill"]+.64*fling*(.33+.67*go)+.23*spin)
    height = height*(.89+.31*lane+.11*st["launch"])*leak
    gash = (height-up)
    cut = (gash>0)&(gash<.125+.20*wet+.29*spin)
    drip = (gash>.0)&(lane>.58)&(gash<.70)
    strength = np.where(front,1.,.51*go).astype(np.float32)
    paint = ((cut | drip)*strength*(.60+.43*go))[:,None]*c["paint"]
    paint += ((abs(gash)<.043)*strength*(.4+.67*st["spill"]))[:,None]*c["lamp"]
    fall = 1-.44*np.minimum(1.6,a+shift)**2
    splash = abs(up-fall)<.07+.05*lane+.05*spin
    paint += (splash*go*strength*max(0.,1-a*.53))[:,None]*c["edge"]
    specks = (st["drip"]>.88)&(abs(up-height)<.22)
    paint += (specks*e.air*strength)[:,None]*c["lamp"]
    paint[(~front)&(lane<-.18)] *= spin
    rgb[j] = paint
    rgb *= min(1.,4*f.energy)*s.light*(.26+.74*min(1.,max(0.,s.togo/8)))
