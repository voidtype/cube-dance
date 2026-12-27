"""Unforgiven. A lead weight pulls a pearl of light down from a splinter of moon,
the voice tugging the rope taut. Its green reflection arrives late on the other post.
The kick displaces the seabed, bass bends the pools of light and a clap lets air escape.
On impact a skirt of silt lifts, exposing twelve more moored lights. They turn to face
the singer, then bow away from her in succession, leaving their chains behind."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Unforgiven", "artist":"RÜFÜS DU SOL, Makaw", "bpm":120.0, "seconds":269}
SWATCHES = {"kelp":"#005535", "glass":"#00c883", "pearl":"#f1fff0",
            "lead":"#748895", "silt":"#ffa735"}
KNOBS = {"current":Knob(1,.2,2.2), "tether":Knob(1,.5,1.4)}
PADS = {"exhale":Pad("fire","glass"), "resurface":Pad("hold","pearl")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # A separate lane for each of the three moorings on a piling.
    p = np.flatnonzero(cube.posts | (cube.corners & (z>0)))
    lane = np.where(abs(x[p])<.85,0,np.where(abs(z[p])<.85,1,2))
    foot = np.flatnonzero((y<0) & (cube.rails | cube.diagonals))
    roof = np.flatnonzero((y>0) & cube.rails)
    return dict(score=Score(), hero=Hero("voice",315,935), p=p, x=x[p], y=y[p], z=z[p],
                lane=lane, up=cube.xyz01[p,1], outer=abs(x[p])+abs(z[p])>1.83,
                roof=roof, foot=foot, grain=cube.rng.random(cube.n).astype('f'),
                u=np.where(abs(x)<abs(z),x,z).astype('f'), depth=z, across=x,
                dist=np.hypot(x+.92,z-.92).astype('f'), lace=cube.diagonals,
                time=0., kick=9., air=9., side=1, count=0, height=.68, echo=.68,
                note=9., pitch=.5, pull=0., low=0., bed=False)


def put(rgb,i,col,v):
    j = np.flatnonzero(v>.005)
    rgb[i[j]] += v[j,None]*col


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",315,935),kick=9.,air=9.,note=9.,time=0.,
                 pull=0.,height=.68,echo=.68,low=0.,bed=False,count=0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["time"] += b*f.knob["current"]
    t = a["time"]
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["air"] += b
    if e.snap or f.pad["exhale"].pressed:
        a["air"],a["side"] = 0.,-a["side"]
    a["note"] += b
    if h.note:
        a.update(note=0.,pitch=h.pitch,count=a["count"]+1)
    a["pull"] += (max(h.level,np.exp(-a["note"]/.36))-a["pull"])*(1-np.exp(-b/.11))
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-b/.15))
    low,voice = a["low"],a["pull"]
    if s.drop or (a["time"]==0 and f.track and f.track.phrase and
                  any(p.kind=="chorus" and p.end<=f.track.phrase.time for p in f.track.phrases)):
        a["bed"] = True
    landed = a["bed"]
    burst = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,burst)
    block = e.beats//8
    act = s.scene%4
    # While drifting, the block gradually falls away from the pier. For the
    # final phrase its remaining distance is paid out exactly on the downbeat.
    goal = .59-.27*(1-np.exp(-t/61))+.054*np.cos(t*.32)
    if s.togo<24:
        goal = .06+.28*(max(0.,s.togo)/24)**.65
    if landed:
        goal = .067
    if f.pad["resurface"].held:
        goal = .67
    a["height"] += (goal-a["height"])*(1-np.exp(-b/(.25 if landed else 1.6)))
    a["echo"] += (a["height"]-a["echo"])*(1-np.exp(-b/2.5))
    # Refraction. Two caustics on the floor meet and part with the bass.
    i = a["foot"]
    u,z,x = a["u"][i],a["depth"][i],a["across"][i]
    d = a["dist"][i]
    swing = .36*np.sin(t*.42+z*1.9) + (.24 if block%2 else -.24)*x
    glint = abs(abs(u+swing)-(.21+.53*low))
    pool = np.clip((.09+.10*low-glint)*19,0,1)
    weight = (.31+.43*go)*np.where(z>0,1.,.52)
    put(rgb,i,c["kelp"],pool*weight*(.55+.52*low))
    k = a["kick"]
    if k<1.4:
        r = d if act in (0,3) else abs(u+.11*z)*2.9
        if block%2:
            r = 2.7-r
        ring = np.clip(1.4-abs(r-2.6*k-.18)*4.9,0,1)
        put(rgb,i,c["silt" if landed else "glass"],ring*weight*(1-.7*burst)*min(1.,(1.4-k)*2))
    if burst:
        # Sediment has a solid leading lip and a wake that settles grain by grain.
        wake = .34+s.since*.79-d
        dust = np.clip(wake*8,0,1)*np.clip(1-wake/6,0,1)
        put(rgb,i,c["silt"],dust*(.52+.55*a["grain"][i])*burst)
    # Moonlight narrows into a slit. The snare breaks it into rafts.
    i = a["roof"]
    u,z = a["u"][i],a["depth"][i]
    gap = abs(u-.42*np.sin(.24*t+z*2)-.24*np.sign(u)*e.crack)
    moon = np.clip((.11+.4*a["height"]-gap)*18,0,1)
    split = abs(np.sin(6*u+z*3+.42*t))>.34+.28*e.crack
    put(rgb,i,c["glass"],moon*(.07+.69*split)*np.where(z>.65,1.,.45)*(.49+.44*go))
    foam = abs(abs(u)-(.67-.34*e.crack))<.11
    put(rgb,i,c["pearl"],foam*(.14+.28*go)*e.crack)
    # Travelling air, one front piling then the other, always rising.
    i,y,x,z = a["p"],a["up"],a["x"],a["z"]
    age = a["air"]
    wave = y-.58*age+.09*a["lane"]-.07*x
    if age<2.2:
        puff = np.clip(1.3-abs(wave)*8,0,1)*(abs(np.sin(wave*26))>.36)
        put(rgb,i,c["glass"],puff*np.where(a["side"]*x>0,1.,.21)*np.where(z>0,.63,.32))
    # Three lengths of rope on each post. At the landing the twelve turn
    # as one, then a pitch-selected row looks back at the next syllable.
    if landed:
        row = a["lane"]
        offset = np.sin(2.1*x+z*1.3+row*2.5)
        lean = np.sin(t*(.36+.1*act)+offset*(1-burst)*3+row*.6)
        bob = .18+.28*row+.034*offset+.078*lean+.09*low
        reach = bob-y
        chain = (reach>0)&(reach<.24)&(np.sin(reach*103)>-.13)
        turn = np.cos(t*1.1+offset*3*(1-burst)+row*1.9)
        look = np.where(z>0,1.,.52)*(.42+.45*go+.28*burst)
        put(rgb,i,c["kelp"],chain*look*.84)
        eye = np.clip((.045+.034*low+.061*burst-abs(reach))*55,0,1)
        put(rgb,i,c["glass"],eye*look*(.72+.28*turn))
        pupil = abs(reach-.035*turn)<.026
        put(rgb,i,c["pearl"],pupil*look*(.24+.64*burst+.63*voice*(row==a["count"]%3)))
        if burst:
            lip = .09+.5*np.sin(min(1.,s.since/8)*np.pi)*(1.05-.25*x)
            put(rgb,i,c["silt"],(abs(y-lip)<.11)*burst*(.64+.35*a["grain"][i]))
    else:
        # Rock strata glimpsed in the kick's pressure wave.
        ridge = abs(y-(.09+.48*low+.21*np.sin(t*.52+2*z+x)))
        put(rgb,i,c["kelp"],(ridge<.071+.071*e.thump)*go*np.where(z>0,1.,.61))
    rgb *= s.light*(.38+.62*min(1.,max(0.,s.togo/8)))*(1-.24*voice)
    front = z>0
    base = np.where(x<0,a["height"],a["echo"])
    knot = base+(.155+.059*a["pitch"]+.073*voice)*f.knob["tether"]
    power = np.where(x<0,1.,.18+.21*go)*front*s.hero_light
    weight = abs(y-base)<.056
    string = (y>base)&(y<knot)&a["outer"]
    put(rgb,i,c["lead"],weight*power*(.66+.33*e.thump))
    put(rgb,i,c["glass"],string*power*(.4+.59*voice))
    halo = abs(y-knot)
    put(rgb,i,c["glass"],(halo<.06+.056*voice)*power*.65)
    put(rgb,i,c["pearl"],(halo<.029+.024*voice)*power*(.61+.54*voice))
    rgb *= min(1.,.26+3*f.energy)*(.82+.18*burst)
