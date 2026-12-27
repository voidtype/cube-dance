"""Little Oranges. The piano presses cloves into mandarin skins, one
spiralling row at a time. Every new hole catches the candlelight first.
The kick squeezes the pulp, the snare sprays the oil, the bass loosens
a ribbon of peel. At the first drop the skins burst toward the candle.
Next time there are two flames, and the zest falls back like gilded snow.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Little Oranges", "artist": "B-complex", "bpm": 174.0, "seconds": 358}
SWATCHES = {"peel": "#ff5100", "pulp": "#ff9404", "clove": "#a31600",
            "wick": "#00c2d2", "gold": "#fff19a"}
KNOBS = {"fruit": Knob(1.,.65,1.35), "zest": Knob(1.,.3,1.75)}
PADS = {"squeeze": Pad("fire","pulp"), "second wick": Pad("toggle","wick")}
ORDER = (3,5,7,1,7,3,1,5)


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Each corner has three rows of cloves, one on each branch of the
    # truss. Stagger the rows so the holes wind out from the centre.
    near = g.near
    arm = g.arm.astype(np.float32)
    branch = np.argmin(np.abs(cube.xyz),axis=1)
    spiral = arm*8.4+.333*branch+.2*g.lane
    stud = np.clip(spiral.astype(int),0,4)*3+branch
    hole = (abs(spiral%1-.45)<.215)
    r = np.flatnonzero(arm<.62)
    p = np.flatnonzero(cube.posts & (z>0))
    spray = np.flatnonzero((arm>.25)&(g.grain>.48))
    return dict(score=Score(),hero=Hero("lead",420,1030),r=r, d=arm[r], who=near[r], u=arm[spray],
                studs=stud[r],hole=hole[r],speck=g.grain[r],lane=g.lane.astype(np.float32),
                face=(z[r]>.68),x=x[spray],y=y[spray],p=p, spray=spray,grain=g.grain[spray],
                px=x[p],py=y[p],weight=np.where(z[spray]>.75,1.,.44).astype(np.float32),
                diagonal=(x[spray]*y[spray]>0), time=0.,
                fill=np.zeros(8,dtype=int),pin=np.full(8,9.,np.float32),
                last=0, pitch=.5, note=9., age=99., start=0, count=0,
                kick=9.,snap=9.,throw=1,wind=0.,low=0.,lean=0.)


def light(rgb,j,tone,amount):
    on = np.flatnonzero(amount>.01)
    rgb[j[on]] += amount[on,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",420,1030),time=0.,note=9.,age=99.,start=0,
                 count=0,kick=9.,snap=9.,wind=0.,last=0,low=0.,lean=0.)
        v["fill"][:] = 0
        v["pin"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["squeeze"].pressed:
        v.update(age=0.,start=e.beats,count=v["count"]+1,wind=0.)
        if s.drop and f.track and f.track.phrase:
            v["count"] = max(1,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                                    for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12))
        v["fill"][:] = 10
        v["pin"][:] = 0.
    age = v["age"] = v["age"]+dt
    v["time"] += dt
    t = v["time"]
    n = e.beats-v["start"]
    double = v["count"]>=2
    act = (s.scene+int(double))%3
    burst = max(0.,min(1.,(11-age)/3))
    drive = max(s.drive,burst)
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-dt/.18))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["throw"] *= -1
    v["pin"] += dt
    v["note"] += dt
    # On a fast run the last clove may still be glowing when the next lands.
    if h.note or (h.on and v["note"]>.24 and abs(h.pitch-v["pitch"])>.125):
        v.update(last=v["last"]+1,pitch=h.pitch,note=0.)
        k = ORDER[v["last"]%8]
        if h.pitch>.53:
            k |= 2
        if n//8%2:
            k ^= 4
        v["fill"][k] = 1+v["fill"][k]%14
        v["pin"][k] = 0.
        if drive>.55:
            v["fill"][k^1] = v["fill"][k]
            v["pin"][k^1] = .18
    k,snap = v["kick"],v["snap"]
    v["wind"] += dt*(.16+.34*drive+.22*low+.22*burst)
    wind = v["wind"]
    level = min(1.,.14+3.8*f.energy)
    build = min(1.,max(0.,s.togo/8))
    dim = s.light*(.28+.72*build)
    # Oranges. A kick dents the rind then leaves a detached ring of pith.
    j = v["r"]
    d = v["d"]
    who = v["who"]
    front = v["face"]
    press = np.exp(-k/.34)*drive
    ripe = .218+.05*drive+.071*low-.076*press+.03*np.sin(t*.69+2.4*np.arange(8))[who]
    ripe += .054*burst+.036*(who%2)
    ripe *= f.knob["fruit"]
    cut = v["hole"] & (v["studs"]<v["fill"][who])
    skin = (d<ripe)&~cut
    behind = np.where(front,1.,.09+.38*drive)
    if not v["count"] and s.opened<24:
        behind *= np.where(front,1.,.15)
    zest = np.clip((ripe-d)*12,0,1)
    glow = behind*(.55+.31*drive+.18*press)*(.74+.26*v["speck"])
    light(rgb,j,c["peel"],skin*glow)
    light(rgb,j,c["pulp"],skin*(1-zest)*behind*.73)
    light(rgb,j,c["clove"],cut*(d<ripe)*behind*.11)
    if k<.85:
        ripple = abs(d-ripe-.07-.53*k)<.06
        light(rgb,j,c["pulp"],ripple*behind*drive*(1.-k))
    # A strip of skin unwinds on the bass in two counter-rotating curls.
    # Leave the last third of each turn bare, as if it has snapped off.
    i = v["spray"]
    u = v["u"]
    a = v["lane"][i]
    g = v["grain"]
    x,y = v["x"],v["y"]
    weight = v["weight"]
    spin = wind if n//16%2 else -wind
    curl = u*1.41+spin*np.sign(x*y)+.32*a
    ribbon = (abs(curl-np.rint(curl))<.042+.064*low)&(u>.37)
    light(rgb,i,c["peel"],ribbon*weight*drive*(.43+.54*low))
    # Snare peels a pair of fruit on the diagonal. The second drop turns
    # the spray through ninety degrees into a shower of falling droplets.
    if snap<1.15:
        side = v["diagonal"]==(v["throw"]>0)
        dust = abs(u-.21-.96*snap+.21*(g-.5))<.14
        light(rgb,i,c["pulp"],dust*side*weight*drive*(1.-snap*.76))
    v["lean"] += ((1 if n//8%2 else -1)-v["lean"])*(1-np.exp(-dt/.42))
    twin = f.pad["second wick"].active or (double and (burst or act==1))
    if burst or (s.storm>.6 and act==2):
        flight = y*.77 if double else u
        mist = (flight-1.2*wind*(.58+.64*a)+g*2.3) if not double else (flight+wind*(.51+a)+g*1.8)
        grain = abs(mist-np.rint(mist))<.16*f.knob["zest"]
        hot = abs(x-v["lean"])<.33
        if twin:
            hot = abs(x)>.67
        hot &= (abs(y+.12-.24*np.sin(t*.47))<.59)
        force = max(burst,.53*drive)
        light(rgb,i,c["pulp"],grain*weight*force)
        light(rgb,i,c["gold"],grain*hot*weight*force*.86)
    rgb *= dim*(1-.16*h.shine)
    # The flame and the little flash of metal pushing in each stud.
    p = v["p"]
    w = v["py"]
    wick = (v["px"]*v["lean"]>0) | bool(twin)
    base = -.49+.16*np.sin(t*.47)
    flame = .19+.24*h.level+.19*burst+.17*e.air
    tongue = w-base-.095*np.sin(8*t+v["lane"][p]*4)
    rgb[p[wick & (tongue>-.05) & (tongue<flame+.08)]] *= .06
    light(rgb,p,c["wick"],wick*(tongue>0)*(tongue<flame)*(.7+.3*h.shine)*s.hero_light)
    light(rgb,p,c["gold"],wick*(abs(w-base)<.059)*s.hero_light)
    hit = v["pin"][who]
    tip = .17+.072*((v["fill"][who]//3)%5)
    mark = abs(d-tip-.13*np.minimum(1.,hit))<.087
    light(rgb,j,c["gold"],mark*np.exp(-hit/.44)*behind*1.36*s.hero_light)
    rgb *= level
