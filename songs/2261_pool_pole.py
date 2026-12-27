"""Fresh. A white pool pole broken in two by refraction. The surface sloshes
to the bass and each sung note sends a coral float down to the bend. A clap
throws spray to the coping. In the break a wavering reflection takes over.
The plug comes out at the drop. The white rod snaps straight as the water
falls away, strung with dripping coral beads. Then the pool fills in surges.
The second time one side pours into the other like a tipped glass.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fresh - House of Prayers Poolside Edit", "artist": "Crazibiza, House of Prayers",
        "bpm": 123.0, "seconds": 284}
SWATCHES = {"pole": "#e6fff9", "pool": "#00d9c0", "tile": "#005bc4", "coral": "#ff3559",
            "spray": "#86fffa"}
KNOBS = {"waterline": Knob(0,-.4,.4), "slosh": Knob(1,0,1.65)}
PADS = {"pull plug": Pad("fire","coral"), "splash": Pad("fire","pool")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T.copy()
    side = abs(z)<abs(x)
    along = np.where(side,z,x)
    p = np.flatnonzero(cube.posts)
    deck = np.flatnonzero(cube.rails & (y>0))
    bed = np.flatnonzero(cube.rails & (y<0))
    joint = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(),hero=Hero("voice",320,920),post=p,deck=deck,bed=bed,
                joint=joint,diag=cube.diagonals[joint],x=x,y=y,z=z,along=along,
                outer=(abs(x[p])>.89)&(z[p]>.9),inner=(abs(x[p])<.89)&(z[p]>.9),
                near=z[p]>0,depth=np.where(z>.72,1.,np.where(z>0,.39,.09)).astype(np.float32),
                ticks=0.,start=0,empty=99.,hit=9.,clap=9.,side=1,low=0.,drops=[],
                turn=1,notes=0,flow=0.,pitch=.5)


def add(rgb,i,colour,power):
    j = np.flatnonzero(power>.009)
    rgb[i[j]] += colour*power[j,None]


def stripe(q,half):
    return np.clip(.5+28*(half-abs(q)),0,1)


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("voice",320,920),ticks=0.,start=0,empty=99.,hit=9.,clap=9.,
                 low=0.,drops=[],notes=0,flow=0.,pitch=.5)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w["ticks"] += b
    w["empty"] += b
    w["hit"] += b
    w["clap"] += b
    if e.kick:
        w["hit"] = 0.
    if e.snap or f.pad["splash"].pressed:
        w.update(clap=0.,side=-w["side"])
    if s.drop or f.pad["pull plug"].pressed:
        number = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            number = max(number,sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                         for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
        w.update(start=e.beats,empty=0.,hit=0.,clap=0.,drops=[],turn=1 if number%2 else -1)
    n = e.beats-w["start"]
    t, drain, kick, slap = w["ticks"],w["empty"],w["hit"],w["clap"]
    flip = 1 if n//8%2 else -1
    act = (s.scene+int(w["turn"]<0))%4
    early = min(1.,max(0.,(11-drain)/3))
    go = max(early,s.drive)
    calm = (1-go)*min(1.,s.calm/8)
    build = min(1.,max(0.,s.togo/8))
    w["low"] += (e.rumble-w["low"])*(1-np.exp(-b/.19))
    low = w["low"]
    w["flow"] += b*(.4+low*1.65)*flip
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else t%1
    hat = min(1.,e.air*3.5)*max(0.,1-abs(phase-.5)*4)
    if h.note or (h.on and abs(w["pitch"]-h.pitch)>.17 and
                  (not w["drops"] or w["drops"][-1][0]>.27)):
        w["pitch"] = h.pitch
        w["notes"] += 1
        w["drops"] = w["drops"][-4:]+[[0.,(-1)**w["notes"],h.pitch]]
    w["drops"] = [v for v in w["drops"] if v[0]<2.]
    for v in w["drops"]:
        v[0] += b

    # The plug opens in a little over one beat. A standing wave sets in
    # after the refill. In later phrases it climbs one step per kick.
    x,y,z = w["x"],w["y"],w["z"]
    i = w["post"]
    u,v = x[i],y[i]
    ebb = min(1.,drain*.74)**2*min(1.,max(0.,(16-drain)/6))
    slant = .19*np.sin(t*np.pi/4)+.42*(low-.48)*flip
    if act==2:
        slant += .10*(n%4-1.5)
    level = f.knob["waterline"]+.09*np.sin(.91*t)+f.knob["slosh"]*slant*u
    surface = level*(1-.67*ebb)-1.18*ebb
    tipped = w["turn"]<0 and drain<10
    if tipped:
        tilt = np.cos(np.pi*drain/2)*u
        surface = surface*(1-early)+early*(1.05*tilt-.33)
    deep = surface-v
    under = deep>0
    # Pools of refracted light ripple back up towards the surface.
    ripple = np.sin(13*deep+w["flow"]*3+u*2)+np.sin(5*v-2.3*t)
    depth = w["depth"][i]
    add(rgb,i,c["tile"],(ripple>.42)*under*depth*(.47+.28*go))
    add(rgb,i,c["pool"],stripe(deep,.083+.075*low)*depth*(.77+.21*go))
    add(rgb,i,c["spray"],stripe(deep,.024)*depth*(.42+.38*h.level))
    # A kick strikes the pool floor and throws a curling lip up the posts.
    wave = v+.74-1.95*kick
    add(rgb,i,c["pool"],stripe(wave,.13+.09*early)*max(0.,1-kick)*depth*(.48+.49*go))
    # Waves rebound off the tiles. A coral whirlpool replaces the water.
    j = w["bed"]
    a = w["along"][j]
    tile = np.sin(8*a+w["flow"])*np.cos(4*a-.8*t)
    surge = abs(a)-1.36*min(kick,1.)
    add(rgb,j,c["pool"],(tile>.12)*w["depth"][j]*(.38+.55*low)*(1-ebb))
    add(rgb,j,c["spray"],stripe(surge,.16)*max(0.,1-kick)*(.36+.55*go)*w["depth"][j])
    swirl = np.sin(9*abs(a)-drain*5+.54*np.sign(a))
    add(rgb,j,c["coral"],(swirl>.08)*early*.93*(z[j]>-.6))
    # On the snare a pair of fans crest over the coping then fall back.
    j = w["deck"]
    a = w["along"][j]
    spread = .76-1.19*np.sin(np.pi*min(1.,slap))
    if n//16%2:
        spread = -spread
    fan = stripe(a*w["side"]-spread,.28)
    add(rgb,j,c["pool"],fan*max(0.,1-slap)*(.43+.57*go)*w["depth"][j])
    add(rgb,j,c["spray"],(np.sin(19*a+2*flip)>.62)*hat*.66*(z[j]>0))
    add(rgb,j,c["coral"],stripe(abs(a)-.58+.21*np.cos(3*t),.14)*early*(z[j]>0))
    glimmer = stripe(a-.53*np.sin(t*.72),.12+.08*h.level)
    add(rgb,j,c["pool"],glimmer*(z[j]>.73)*(.31+.36*low))
    j = w["joint"]
    wet = y[j]<0
    crest = max(0.,1-slap*1.65)
    add(rgb,j,c["tile"],wet*w["diag"]*(.46+.46*low)*(x[j]*flip<0))
    add(rgb,j,c["pool"],(~wet)*w["diag"]*crest*(.55+.36*go))
    add(rgb,j,c["coral"],(~w["diag"])*(wet == (x[j]*flip>0))*early*.72)
    rgb *= s.light*(.18+.82*build)*(1-.21*h.shine)

    # Actual front chords, one truss width apart. The submerged length
    # is displaced inward, so the white line breaks at the moving surface.
    active = (u*flip>0) | (early>0) | ((act==3) & (go>.55))
    line = np.where(under,w["inner"],w["outer"]) & active
    power = np.where(under,.55+.33*low,.79+.16*h.level)
    reflected = stripe(deep-.18-.18*np.sin(3*u+t),.085)
    add(rgb,i,c["spray"],reflected*calm*w["near"]*.77)
    add(rgb,i,c["pole"],line*power*(.59+.41*build)*s.hero_light)
    # Rubber grips and the string of wet beads left by the falling level.
    grip = (v>.51)&(np.sin(36*v)>-.23)&active&w["near"]
    add(rgb,i,c["coral"],grip*.81*s.hero_light)
    beads = np.sin(17*v+6*drain+3*u)>.45
    add(rgb,i,c["coral"],beads*w["near"]*(~line)*(~under)*early*.86)
    buoy_level = np.maximum(-.77,surface)
    for age,hand,pitch in w["drops"]:
        travel = min(1.,age/(.69+.36*pitch))
        buoy = .74-(.74-buoy_level)*travel**2
        buoy += .14*np.sin(8*age)*(travel==1)
        dab = stripe(v-buoy,.115+.045*pitch)*w["near"]*(hand*u>0)
        add(rgb,i,c["coral"],dab*min(1.,2-age)*1.18*s.hero_light*(.27+.73*build))
        add(rgb,i,c["pole"],dab*max(0.,1-age*2)*s.hero_light)
    rgb *= min(1.,.28+3*f.energy)
