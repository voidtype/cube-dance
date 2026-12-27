"""What's Wrong. The front wheel has one bad spot. A brass spoke key bites on
each lead note, the wheel skips ahead with the kick and a brake shoe rubs red once
a turn. In the break the key is left hanging from the almost stationary rim.
On the drop two silver spokes spring out. The bass buckles the wheel into a saddle
and a scrape runs over all four posts. On the second drop the broken half spins
backwards and the key works both ends at once.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "What's Wrong", "artist": "Misanthrop, Phace", "bpm": 172.0, "seconds": 335}
SWATCHES = {"steel": "#4e739b", "silver": "#dbf0ff", "key": "#ff9705",
            "rust": "#ec3106", "filing": "#ff7220"}
KNOBS = {"buckle": Knob(1.,.1,1.45), "spin": Knob(1.,.2,1.85)}
PADS = {"pluck": Pad("fire","silver"), "brake": Pad("hold","rust")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(z>.74)
    j = np.flatnonzero(cube.posts | cube.corners)
    r = np.hypot(x,y)
    return dict(score=Score(),hero=Hero("lead",330,740),angle=np.arctan2(y,x)/TAU,
                front=i,post=j,x=x,y=y,z=z,r=r,
                rim=(r>.94)&(r<1.25), outer=(r>1.05),
                nick=(cube.diagonals | (z>.95)),grain=cube.rng.random(len(x)).astype(np.float32),
                spin=0.,speed=.08,kick=9.,clap=9.,jump=0.,note=9.,tool=0,side=1,
                crack=99.,round=0,begin=0,low=0.,warp=0.,pressure=0.,old=0.)


def wrap(d):
    return d-np.rint(d)


def add(rgb,idx,tone,value):
    q = np.flatnonzero(value>.008)
    if not len(q):
        return
    i = q if idx is None else idx[q]
    power = value[q]
    for k in range(3):
        rgb[i,k] += tone[k]*power


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",330,740),kick=9.,clap=9.,jump=0.,note=9.,
                 crack=99.,round=0,begin=0,low=0.,warp=0.,pressure=0.,speed=.08)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["note"] += b
    v["crack"] += b
    if s.drop:
        v.update(round=s.drops,begin=e.beats,spin=0.,warp=1.)
        if f.track and f.track.phrase:
            v["round"] = max(1,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                             for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    if f.pad["pluck"].pressed or s.drop:
        v["crack"] = 0.
    n = e.beats-v["begin"]
    stage = (n//32)%4
    pair = v["round"]>=2
    hit = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,hit)
    if h.note or (h.on and abs(h.pitch-v["old"])>.19 and v["note"]>.35):
        v.update(note=0.,old=h.pitch,tool=(v["tool"]+(3 if h.pitch>.42 else 5))%8)
    if e.kick:
        v["jump"] += .044
    if e.snap:
        v["side"] *= -1
    k,a,t = v["kick"],v["clap"],v["crack"]
    brake = f.pad["brake"].held
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.22))
    low = v["low"]
    v["warp"] += (max(hit,s.storm if v["round"] else 0.)-v["warp"])*(1-np.exp(-b/1.65))
    warp = v["warp"]*f.knob["buckle"]
    speed = (.027+(.11,.078,.14,.097)[stage]*go)*(.18 if brake else 1.)
    v["speed"] += (speed-v["speed"])*(1-np.exp(-b/.54))
    jump = v["jump"]*(1-np.exp(-b/.17))
    v["jump"] -= jump
    v["spin"] = (v["spin"]+(v["speed"]*b+jump*go)*f.knob["spin"])%1.
    spin = v["spin"]
    z,angle = v["z"],v["angle"]
    # A revolving saddle. Its two lobes cross the depth rails, leaving
    # two broad bites out of the far edge of the rim as it folds.
    rel = angle-spin
    if pair and warp>.25:
        rel = np.where(v["y"]>0,rel,angle+spin+.125)
    teeth = 8 if stage!=2 else 6
    phase = abs(wrap(teeth*rel))
    dent = np.clip(1-abs(wrap(rel)) * 8,0,1)
    bend = (.11+.16*low)*dent + warp*(.31+.43*low)*(.5+.5*np.cos(2*TAU*rel))
    if stage==3:
        bend += warp*.28*v["x"]
    sheet = abs(z-.92+bend)
    spoke = phase < .102+.054*low+.035*hit
    width = .16+.21*warp+.10*low
    spokes = spoke & (sheet<width)
    if v["round"]:
        spokes &= (abs(wrap(rel-.25))>.055) | (warp<.3)
    rim = (sheet<.114+.06*warp)&v["rim"]&v["nick"]
    # The tyre flattens at the floor as the kick drives it. Move the
    # contact patch up one side or the other each eight beats.
    side = 1 if n//8%2 else -1
    d = v["y"]+1+.29*v["x"]*side+.26*(1-z)-k*2.65
    drive = np.clip((.255-abs(d))*17,0,1)*go*(z>-.47)
    add(rgb,None,c["steel"],rim*(.36+.34*go+.18*hit)+spokes*(.62+.35*go))
    add(rgb,None,c["rust"],drive*.93)
    add(rgb,None,c["filing"],drive*(abs(d)<.083)*.69)
    # The brass shoe stays put. Every pass of the high spot takes
    # another long curl of rust off the wheel. Bent spokes reach behind.
    j = v["post"]
    x,y,deep = v["x"][j],v["y"][j],z[j]<0
    contact = abs(wrap(spin))<.078
    v["pressure"] = max(float(contact or brake),v["pressure"]*np.exp(-b/.65))
    rub = v["pressure"]
    centre = (.79*np.sin(TAU*spin+deep*1.74)*np.sign(x) if warp>.3 else .16)
    active = np.where(deep,warp*.64,np.where(x>0,1.,warp)).astype(np.float32)
    stroke = abs(y-centre)
    hot = max(rub,.6*warp,.21*go)
    scrape = (stroke<.14+.42*low+.14*rub)*active
    add(rgb,j,c["rust"],scrape*hot)
    add(rgb,j,c["filing"],(stroke<.115)*active*hot*.8)
    # The snare shakes filings from one shoe, then the other.
    away = (y-.15)*v["side"]+a*1.92
    dust = (abs(away)<.48)&(v["grain"][j]<.62)&((x*v["side"]>0)|deep)
    add(rgb,j,c["filing"],dust*max(0.,1-a)*(.46+.54*go))
    # Two successive pings and their recoil, one on either side of the hub.
    i = v["front"]
    if t<3.1:
        for delay,at in ((0.,.25),(.85,-.25)):
            dt = t-delay
            if 0<=dt<2.1:
                split = abs(wrap(angle[i]-at))-.22*dt
                add(rgb,i,c["silver"],(abs(split)<.042)*min(1.,(2.1-dt)*.84)*.87)
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))*(1-.19*h.level)
    # Open jaws and a solid handle. Every note selects a new spoke, and
    # the quarter turn moves the jaws from the inner to the outer strip.
    jolt = np.exp(-v["note"]/.45)
    wrench = wrap(angle[i]-spin-v["tool"]/8)
    if pair and warp>.28:
        wrench = wrap(wrench*2)*.5
    ad = abs(wrench)
    inner = (v["outer"][i] == (v["tool"]%2==0))
    jaws = (ad<.023)&(inner | (ad>.011))
    handle = (wrench<-.023)&(wrench>-.072)&(~inner | (wrench<-.052))
    shape = jaws | handle
    power = (.68+.39*max(h.level,jolt))*s.hero_light
    rgb[i[ad<.087]] *= .12
    add(rgb,i,c["key"],shape*power*1.07)
    add(rgb,i,c["silver"],(ad<.008)*jolt*.74*s.hero_light)
    rgb *= min(1.,.21+3*f.energy)
