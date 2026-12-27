"""Give It Up. A chalk moon swings low over an ochre giant, deforming with each
chord. The kick heaves up the cloud belts and the snare prises fault lines apart.
When the bass returns the moon gives way. Its dust settles into a bright flat ring,
then the next collapse throws two tilted rings through each other like scissors.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "07 Give It Up", "artist": "", "bpm": 174.0, "seconds": 250}
SWATCHES = {"chalk": "#fff1df", "clay": "#c62308", "ochre": "#ffa207",
            "fault": "#fc1866", "dust": "#ffb49c"}
KNOBS = {"tide": Knob(1,.45,1.6), "tilt": Knob(1,0,2)}
PADS = {"crack": Pad("fire","fault"), "shatter": Pad("fire","chalk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    a = np.arctan2(z,x).astype(np.float32)
    return dict(score=Score(), chord=Hero("stab",310,1610), x=x,y=y,z=z,a=a,
                face=np.clip(.55+.52*z,.14,1), grain=cube.rng.random(len(x)).astype(np.float32),
                floor=(y<-.78), shafts=cube.posts, 
                t=0., fall=999., count=0, swing=0., kick=9., slap=9., note=9.,
                slip=0., lead=1, weight=0., slow=0., quick=0., peak=0., rest=0., pitch=.5)


def render(f,rgb):
    st, c = f.state,f.colour
    if f.discontinuity:
        st.update(chord=Hero("stab",310,1610),t=0., fall=999., count=0, swing=0.,
                  kick=9.,slap=9.,note=9.,slip=0.,weight=0.,slow=0.,quick=0.,peak=0.,rest=0.)
    h = st["chord"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    st["t"] += b
    st["fall"] += b
    st["kick"] = 0. if e.kick else st["kick"]+b
    crack = e.snap or f.pad["crack"].pressed
    st["slap"] = 0. if crack else st["slap"]+b
    st["note"] = 0. if h.note else st["note"]+b
    if h.note:
        st["pitch"] = h.pitch
        st["lead"] *= -1
    st["weight"] += (e.rumble-st["weight"])*(1-np.exp(-b/.19))
    # In a mix without cues a sustained step up in the sound can tear it apart too.
    level = float(np.sqrt(np.mean(np.square(f.audio.wave)))) if f.audio.wave is not None else f.energy
    for name,time in (("quick",.86),("slow",6)):
        st[name] += (level-st[name])*(1-np.exp(-b/time))
    st["peak"] = max(st["quick"],st["peak"]*np.exp(-b/94))
    swell = st["quick"]/max(.001,st["peak"])
    surge = st["t"]>20 and st["quick"]>1.23*st["slow"] and (h.note or e.kick or e.beat)
    if s.drop or f.pad["shatter"].pressed or ((surge or e.drop) and st["fall"]>32):
        st.update(fall=0.,count=st["count"]+1,kick=0.,slap=0.,rest=0.)
    t, fall, low = st["t"], st["fall"], st["weight"]
    st["rest"] = st["rest"]+b if s.drive<.32 and fall>12 else 0.
    if st["rest"]>5:
        st["fall"] = 999.
    flare = min(1.,max(0.,(11-fall)/3))
    rings = min(1.,max(0.,(52-fall)/6))
    go = float(max(s.drive,flare))
    age = int(fall if rings else t)
    mode = age//8%2
    mirror = 1-2*(age//16%2)
    act = age//32%3
    st["swing"] += b*(.13+.12*go+.075*h.level)
    st["slip"] += b*(.38+.62*low+.30*e.thump)
    phase = float(st["slip"])
    low,flare,rings = float(low),float(flare),float(rings)
    x,y,z,a = st["x"],st["y"],st["z"],st["a"]
    face,grain = st["face"],st["grain"]
    k,snap = st["kick"],st["slap"]
    hit = float(max(h.level*.78,np.exp(-st["note"]/.39)))
    def add(name,v):
        v = v.astype(np.float32,copy=False)
        for q in range(3):
            rgb[:,q] += v*c[name][q]

    # The lower limb of the planet. Two cloud bands counter-rotate.
    lat = y+.13*np.sin(a*2+phase*.6)+.09*x*mirror
    top = -.70+.41*low*f.knob["tide"]+.13*go
    belt = top-lat
    base = st["floor"]
    storm = np.sin(a*(5 if mode else 3)+phase*2.1+1.9*y)
    gas = (belt>0)&(belt<.23+.08*go)&st["shafts"]&(z>0)
    marble = (z>-.45) & base & (storm>-.13+.21*np.cos(phase-6*a))
    add("clay",(gas | marble)*(.44+.54*go)*face)
    add("ochre",(abs(belt)<.067)*face*(.6+.38*low))
    add("ochre",marble*(storm>.55)*(.42+.5*low)*face)
    # A kick pushes a new band from beneath. Snap splits it in long red rifts.
    thrust = lat+1.04-1.64*k
    add("ochre",(abs(thrust)<.17)*max(0.,1-.92*k)*(.29+.71*go)*face)
    crackline = np.sin(8*a-.95*phase+mirror*4*y)
    add("fault",base*(abs(crackline)<.35)*max(0.,1-snap)*(.35+.65*go))
    rgb *= s.light*min(1.,.2+.8*s.togo/8)

    # The apparent path of the moon follows the upper arch of the front face.
    # Pull its underside out more than the top. A snare separates three pieces.
    if rings<1 or fall<2:
        u = float(np.sin(st["swing"]))
        cy = .98-(.36+.29*min(1.,t/60)+.12*mode)*u*u
        cx = u*1.06
        strain = (.26+.40*low+.23*hit)*f.knob["tide"]
        dy = y-cy
        dy = dy/np.where(dy<0,1+strain,1-.21*strain)
        tear = max(0.,1-snap*1.34)
        dx = x-cx
        line = (.82*dy+dx*mirror+.17*(z-.9))
        fissure = abs(line-.31*np.rint(line/.31))
        radius = .46+.10*hit+.057*tear+.13*flare
        r2 = dx*dx+dy*dy+(z-.96)**2
        moon = (r2<radius**2)*max(1-rings,1-fall*.57)*s.hero_light
        hole = fissure<(.012+.083*tear)
        add("dust",moon*(~hole)*(.42+.27*h.level))
        add("chalk",moon*(~hole)*(r2<(.70*radius)**2)*(.36+.45*hit))
        add("fault",moon*(hole & (fissure>.035))*tear)
        # Fine debris gets pulled into the cloud belt, first under the nearer end.
        rain = (y<cy-.26)&(y>top)&st["shafts"]&(x*u>0)
        add("dust",rain*(grain<.24)*(.44+.53*hit)*(1-rings)*face)
    # A thinning phrase pulls the colour out of the moon before it breaks.
    rgb *= max(flare,.19+.67*min(1.,swell)**2)
    if rings:
        # One flat, granular disc, then two. Their gaps precess at different speeds.
        twin = st["count"]%2==0 or act==1
        stretch = max(0.,1-fall/2)
        axis = .31*np.sin(.37*fall)*f.knob["tilt"]
        for j in range(1+int(twin)):
            direction = mirror*(1-2*j)
            mid = .21+.28*np.sin(fall*.62)+.17*(st["pitch"]-.5)
            plane = y-(mid+axis*x+.12*z*mode)*direction-.46*stretch
            d = abs(plane)
            w = (.26 if twin else .40)+.26*stretch+.11*hit
            sand = np.sin(a*(6+j)+direction*phase*2.7+11*plane)
            slit = abs(d-.60*w)>.047
            rim = (d<w)*slit*(.22+.72*face)*rings*s.hero_light
            add("dust" if not j else "ochre",rim*(.36+.28*flare+.20*sand))
            add("chalk",rim*((d<.088) | (grain>.81-.17*e.air))*(.36+.54*hit))
        # The fragments curl back across the crown, one clump per chord.
        scatter = (y>.8)&(z>0)&(np.sin(5*a+phase*mirror+st["lead"])>.06)
        add("fault",scatter*face*rings*(.43+.42*hit))
        add("chalk",scatter*face*rings*(grain>.64)*(.28+.62*hit))
        add("ochre",base*(~marble)*(z>0)*face*flare*.75)
    rgb *= min(1.,.18+3.5*f.energy)
