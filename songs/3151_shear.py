"""A Dark Machine. The gears are black. One starts to eat an oxblood plate,
a second bites from the other side. A white filament follows Reija's voice
through the nip, pulling taut and parting on every tooth. The teeth seize,
then shear off together and spit scarlet light back through the holes.
The next lock breaks vertically. Finally one giant flywheel takes both axles."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "A Dark Machine (feat. Reija Lee)", "artist": "ShockOne, Reija Lee", "bpm": 175.0, "seconds": 227}
SWATCHES = {"iron": "#960015", "fracture": "#ff0b02", "shard": "#ff4832", "silk": "#ffefe9"}
KNOBS = {"gearing": Knob(1,.35,2.1), "bite": Knob(1,.55,1.35)}
PADS = {"shear": Pad("fire","fracture"), "jam": Pad("hold","silk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    plate = np.flatnonzero(abs(z)>.75)
    i = plate
    x,y = x[i],y[i]
    # Angular tooth pitch about two eccentric axles, then a common axle.
    gears = []
    for across,along,axle,teeth in ((x,y,.48,9),(y,-x,.42,8),(x,y,0.,12)):
        angle = np.arctan2(along,abs(across)-axle)/(2*np.pi)
        grain = np.hypot(abs(across)-axle,along)
        gears.append(((angle*teeth).astype(np.float32), np.sign(across),
                      (grain-.9).astype(np.float32)))
    # Feed the silk along one continuous outside chord. It turns at each mitre.
    outer = (z[i]>.92)&(np.maximum(abs(x),abs(y))>.93)&~cube.diagonals[i]
    around = (np.arctan2(x,y)*4/np.pi).astype(np.float32)
    rail = np.flatnonzero(abs(z)<=.75)
    return dict(score=Score(), hero=Hero("voice",326,920), plate=i, gears=gears,
                outer=outer, around=around, front=z[i]>0,
                teeth=cube.diagonals[i], rail=rail, depth=z[rail],
                upper=cube.xyz[rail,1]>0, t=0., origin=0, act=0, fly=0.,
                turn=0., force=0., chip=9., ram=9., recoil=1., breakage=99.,
                tension=0., note=9., knot=0., direction=1)


def render(f,rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",326,920),t=0.,origin=0,act=0,fly=0.,turn=0.,
                 force=0.,chip=9.,ram=9.,breakage=99.,tension=0.,note=9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    if s.drop:
        v["origin"] = e.beats
        v["act"] = (s.drops-1)%3
        if f.track and f.track.phrase:
            episodes = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1)
            v["act"] = max(0,episodes-1)%3
    n = e.beats-v["origin"]
    v["breakage"] = 0. if s.drop or f.pad["shear"].pressed else v["breakage"]+b
    age = v["breakage"]
    burst = min(1., max(0., (10-age)/3))
    go = max(s.drive,burst)
    tension = max(float(f.pad["jam"].held), np.clip(1-s.togo/8,0.,1.))
    v["tension"] += (tension-v["tension"])*(1-np.exp(-b/.27))
    v["note"] += b
    if h.note:
        v["note"] = 0.
        v["direction"] *= -1
        v["knot"] = v["direction"]*(.36+3.12*h.pitch)
    if e.kick or s.drop:
        v["ram"] = 0.
        v["force"] += .41+.17*go
    if e.snap:
        v["chip"] = 0.
        v["recoil"] *= -1.
    k,l = v["ram"],v["chip"]
    v["ram"] += b
    v["chip"] += b
    v["fly"] += (e.rumble-v["fly"])*(1-np.exp(-b/.11))
    bass = v["fly"]
    # The gears wind against each other and stop dead. Release the stored
    # torque over half a beat. After the first bar the other axle catches.
    if age<.42:
        v["force"] = 1.35
    unlock = (1.-v["tension"])*(age>=.42)
    kick = v["force"]*(1-np.exp(-b/.18))
    v["force"] = min(1.35,v["force"]-kick*unlock)
    v["turn"] += unlock*f.knob["gearing"]*(kick+b*(.12+.46*bass+.24*go))
    pitch = v["turn"] + .05*np.sin(v["t"]*18)*v["tension"]
    stage = (v["act"]+s.scene)%3 if s.drops else (0 if v["t"]<48 else s.scene%2)
    a,side,r = v["gears"][stage]
    # A jam strips every other tooth. The large holes persist until the
    # smaller pinion engages after sixteen beats.
    if age<16 or (s.drops and n//16%2 and go>.5):
        a = a*(5/9 if stage==0 else .5)
    if stage==2:
        q = side*a + pitch
    else:
        other = -1. if n//16%2 else -.75
        q = a + np.where(side>0, pitch, other*pitch+.5).astype(np.float32)
    # The sub sets the depth of the cut. The kick punches a larger socket
    # into one half. The snare throws a burr back out of its opposite edge.
    step = (side==v["recoil"])
    depth = (.235+.055*bass+.092*np.exp(-k/.37)*step)*f.knob["bite"]
    slot = np.abs(q-np.rint(q))
    gap = slot - depth - .098*r
    if age<4.3:
        gap += .075*side*(1.-min(1.,age/4)) + .057*v["teeth"]
    cut = np.clip(.5+gap*44,0,1)
    bite = np.clip(1.-abs(gap)*19,0,1)
    if v["t"]<32 and not s.drops:
        cut *= (side<0) | (v["t"]>16)
        bite *= (side<0) | (v["t"]>16)
    # At failure light erupts through the negative of the tooth profile.
    # Stagger the torn ends by chord so the broken bar has a ragged edge.
    broken = np.clip((4.3-age)*2,0.,1.)*min(1.,max(0.,(age-.33)*6))
    tear = ((gap<0)&(gap>-.246-.15*v["teeth"])).astype(np.float32)
    metal = cut*(1-broken)+tear*broken
    visible = np.where(v["front"],1., .062+.26*go*v["teeth"]+.26*burst*(side<0)).astype(np.float32)
    iron = metal*visible
    heat = .51+.33*go+.37*bass+.31*burst
    bar = c["iron"]*(iron*heat)[:,None]
    bar += c["fracture"]*(iron*(.23*go+.61*burst+.32*broken+.33*e.thump*step))[:,None]
    burr = np.clip(1.3-abs(gap-.32*l)*11,0,1)*max(0.,1.-l)
    bar += c["shard"]*(visible*(.33*bite*go+.82*burr*(~step)+.67*burst*bite+.48*burst*metal))[:,None]
    # The voice knots the silk at a pitch-selected point on each side.
    # The loose end is dragged until the next tooth severs it.
    u = v["around"]
    knot = v["knot"]+np.clip(v["note"],0,.65)*v["direction"]*.38
    d = abs(u-knot)
    d = np.minimum(d,8-d)
    if n//8%2:
        d = np.minimum(d,abs(u+knot))
    thread = (v["outer"] & (gap>-.06))*(.14+.71*h.level)
    voice = np.exp(-v["note"]/.58)
    fibre = np.clip((.23+.33*voice-d)*17,0,1)*v["front"]*(gap>-.13)
    if age<4.3:
        thread *= .18
    bar *= (1-.55*fibre[:,None])
    bar += c["silk"]*np.maximum(thread,fibre*(.17+.64*h.level+.64*voice))[:,None]
    rgb[v["plate"]] = bar
    # Two piston rods driving the teeth from below, two ejected splinters
    # recoiling down the top rails. In the next eight they exchange places.
    z = v["depth"]
    upper = v["upper"] ^ bool(n//8%2)
    path = np.where(upper,.78-l*2.6,-.72+k*2.5).astype(np.float32)
    piston = np.clip((.38+.18*bass-abs(z-path))*18,0,1)
    rgb[v["rail"]] = (c["fracture"]*(piston*(.26+.69*go))[:,None]
                    +c["shard"]*(piston*upper*go*.54)[:,None])
    rgb *= min(1.,.27+3*f.energy)*(.83+.34*burst)*s.light*(.21+.79*np.clip(s.togo/8,0,1))
