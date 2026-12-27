"""Una Mattina. The piano taps the knob of a moka pot, sending silver pings along
the lid. Blue gas jets kick under a sinking waterline, bass bubbles squeeze through
the waist. In the break the jets go down to pilots. At the drop the lid blows open
and eight ropes of espresso spill over it onto the flames. Next time the hot pot
bucks from side to side, then boils over from both ends in a froth of crema."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Una Mattina - Original Mix", "artist": "Teddy Killerz", "bpm": 172.0, "seconds": 268}
SWATCHES = {"gas": "#004aff", "water": "#12dfff", "tin": "#c2e4ff", "steel": "#44739a",
            "coffee": "#bc3306", "crema": "#ff9d25", "flare": "#ffe479"}
KNOBS = {"gas": Knob(1., .35, 1.55), "pour": Knob(1., .45, 1.9)}
PADS = {"spill": Pad("fire", "crema"), "lid": Pad("hold", "tin")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    flat = np.where(abs(x) < abs(z), x, z)
    outer = (abs(x) > 1.16)
    # Two sets of flutes on each upright. The outside flutes run ahead.
    flute = 4*(z < 0) + 2*(x > 0) + outer.astype(int)
    v = dict(score=Score(), hero=Hero("lead", 302, 675), x=x, y=y, z=z, u=flat,
                lid=np.flatnonzero(cube.rails & (y>0)), gas=np.flatnonzero(cube.rails & (y<0)),
                posts=np.flatnonzero(cube.posts), corners=np.flatnonzero(cube.corners),
                diag=cube.diagonals, flute=flute, front=np.where(z>.9, 1., .46).astype(np.float32),
                clock=0., kick=9., clap=9., note=9., taps=[], aim=0., hand=1, spill=99.,
                boil=0., low=0., first=0, round=0, gush=np.full(8,9.), flip=1)


    for name in ("gas", "lid", "posts", "corners"):
        i = v[name]
        v[name] = (i, np.zeros((len(i),3),np.float32),
                   *(v[key][i] for key in ("u","front","x","y","z","flute","diag")))
    return v


def paint(layer, tone, power):
    for k in range(3):
        layer[:,k] += power*tone[k]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(taps=[], clock=0., kick=9., clap=9., note=9., spill=99., low=0.,
                 first=0, round=0, boil=0., hero=Hero("lead",302,675))
        v["gush"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    if s.drop:
        v.update(first=e.beats, round=s.drops, boil=0.)
        if f.track and f.track.phrase:
            v["round"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1*s.span)
    n = e.beats-v["first"]
    act = (s.scene + max(0,v["round"]-1))%4
    hot = s.storm>.53 and s.drops>0
    if s.drop or f.pad["spill"].pressed:
        v["spill"] = 0.
    else:
        v["spill"] += b
    age = v["spill"]
    surge = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive, surge)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+b
    k, a = v["kick"], v["clap"]
    if e.snap:
        v["flip"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    low = v["low"]
    v["boil"] += b*(.08+.55*low+.12*drive)
    build = min(1.,max(0.,1-s.togo/24))
    pressure = max(surge, .72*hot, build, .54*drive)
    v["note"] += b
    if h.note or (h.on and v["note"]>.32 and abs(h.pitch-v["aim"])>.20):
        v.update(note=0., hand=-v["hand"], aim=h.pitch)
        v["taps"] = v["taps"][-2:]+[[0., v["hand"]*(.14+.65*h.pitch)]]
    # Kick pushes the row of blue jets into one fork of yellow fire.
    i, layer, u, front, x, y, z, q, cross = v["gas"]
    layer.fill(0)
    teeth = abs(np.sin(np.pi*((4 if n//16%2 else 5)*u+.08*np.sin(t*3))))
    jets = (teeth<(.30+.21*low)*f.knob["gas"])*(.51+.4*drive+.23*e.air)
    d = abs(abs(u)-min(1.3,k*1.55))
    fan = (d<.16+.11*low)*max(0.,1-k)*drive
    paint(layer,c["gas"], jets*(.45+.55*front))
    paint(layer,c["water"], fan*(.29+.46*front))
    paint(layer,c["flare"], (teeth>.87)*surge*(.46+.27*e.thump)*front)
    rgb[i] += layer*(((z>.85) | ((z>-.72) & (drive>.45))))[:,None]

    # The lid bangs open at the hinge on each snare. The bright lip
    # jumps between the two rows of the truss as it comes back down.
    i, rim, u, front, x, y, z, q, cross = v["lid"]
    rim.fill(0)
    up = max(float(f.pad["lid"].held), max(0.,1-a)**2)
    lip = (y>1.15)==(up>.33)
    strike = np.abs(u*v["flip"]+.84-2.6*a)<.42
    paint(rim,c["steel"], lip*(abs(u)<.28+.45*up+.22*surge)*(.16+.28*up+.14*surge)*front)
    paint(rim,c["crema"], strike*drive*min(1.,max(0.,1-a)*4))
    brew = (abs(u)<.08+pressure*.8)*~lip
    paint(rim,c["coffee"], brew*pressure*(.58+.52*low))
    if hot or surge:
        paint(rim,c["crema"], (abs(u)>.68-.38*low)*~lip*front*(.46+.48*surge))
    rgb[i] += rim*(((z>.96) | ((abs(u)<.64) & (z>-.8) & (drive>.48))))[:,None]

    # First the water recedes. Then staggered columns of bubbles, each
    # accelerating with the sub, rise through the little silver collar.
    i, layer, u, front, x, y, z, q, cross = v["posts"]
    layer.fill(0)
    level = -.24-.57*min(1.,s.opened/96+build)+.08*np.sin(t*.55+x)
    seam = abs(abs(y)-.105)<.045
    paint(layer,c["tin"], seam*front*(.43+.45*e.crack))
    paint(layer,c["water"], (abs(y-level)<.09)*front*(.84-.59*hot))
    gap = (y*(1.3+.55*(act==2))-v["boil"]+.21*(q%2)+.5*(q//2%2)*(n//8%2))
    foam = (abs(gap-np.rint(gap))<.048+.084*low)
    paint(layer,c["gas"], foam*(y<0)*(.22+.78*drive))
    paint(layer,c["coffee"], foam*(y>0)*(.26+.75*pressure))
    rise = (abs(y+1-2*k)<.24)*(k<.75)
    paint(layer,c["water"], rise*(.18+.55*drive)*front)

    # A pour starts fast, then breaks into droplets. Successive choruses
    # cant the pot left and right and finally reflect the streams upwards.
    v["gush"] += b*f.knob["pour"]
    if age==0.:
        v["gush"][:] = -.07*(np.arange(8)%2)
    elif (e.snap or e.kick or h.note) and (hot or surge):
        group = np.arange(8)
        hit = (group%2==int(e.snap)) if act==0 else ((group//2+n//8)%2==(v["flip"]>0))
        if act==2:
            hit = ((group+n)%3!=0)
        if act==3:
            hit = (group%4==n%4) | (group%4==(n+2)%4)
        v["gush"][hit & (v["gush"]>.53)] = 0.
    fall = v["gush"][q]
    down = np.where((act==2)&(q%2==1), 1+y, 1-y)
    dist = .16+fall*(.64+.81*fall)-down
    rope = (dist>0)&(dist<.48+.31*surge+.22*low)
    paint(layer,c["coffee"], rope*(.95+.36*surge))
    paint(layer,c["crema"], (dist>0)*(dist<.24)*(.56+.44*front))
    rgb[i] += layer*(((z>0) | ((q%2==n//8%2) & (drive>.48))))[:,None]
    i, layer, u, front, x, y, z, q, cross = v["corners"]
    layer.fill(0)
    top = y>0
    side = (x*v["flip"]>0)
    lid = top & (side | (surge>0)) & (cross | (a<.35))
    paint(layer,c["crema"], lid*front*(.19+.51*drive)*max(0.,1-a))
    paint(layer,c["coffee"], top*~cross*side*front*pressure)
    paint(layer,c["gas"], ~top*(cross | ((y<-1.24) & (k<.36)))*front*(.25+.65*low+.32*e.thump))
    paint(layer,c["flare"], (~top & ~cross & (y<-1.21))*front*surge*(.45+.2*low))
    rgb[i] += layer*(((z>0) | (cross & (surge>0))))[:,None]
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1+.09*surge)

    # Each piano attack strikes its own spot, sending twin pings along
    # the front of the lid. A held tone keeps the knob gleaming.
    i, rim, u, front, x, y, z, q, cross = v["lid"]
    rim.fill(0)
    x = u
    paint(rim,c["tin"], (abs(x)<.11+.1*h.level)*front*(.48+.52*h.level)*s.hero_light)
    v["taps"] = [p for p in v["taps"] if p[0]<1.15]
    for tap in v["taps"]:
        age, point = tap
        d = abs(x-point)
        ping = (abs(d-age*1.45)<.145)*max(0.,1-age/1.15)
        paint(rim,c["tin"], ping*front*s.hero_light*1.03)
        tap[0] += b
    rgb[i] += rim*(((z>.96) | ((abs(u)<.64) & (z>-.8) & (drive>.48))))[:,None]
    rgb *= min(1.,.27+f.energy*3)
