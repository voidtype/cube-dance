"""A stranger in the doorway. Hat and boots cut out of high noon, a glint
off the brim on each word. Two tobacco-coloured half doors twitch on brass
hinges. The drop kicks them in. Light through each slat sweeps the walls,
the springs whip back through centre, and the stranger is gone. Later shoves
are staggered, one wing sticks, then both swing right off their hinges."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cowboy - Torro Torro Remix", "artist": "Zeds Dead, Omar LinX", "bpm": 128.0, "seconds": 263}
SWATCHES = {"oak": "#b83207", "dust": "#ef892f", "brass": "#ffb629",
            "noon": "#fff1c5", "shade": "#7c1908"}
KNOBS = {"spring": Knob(1,.65,1.5), "slats": Knob(5,3,8)}
PADS = {"shove": Pad("fire","brass"), "standoff": Pad("hold","noon")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Each jamb carries a half door. Use the full lengths of the straight
    # sections and keep the crossed lacing for the spurs and upper transom.
    def bank(mask,axis,sign):
        i = np.flatnonzero(mask)
        return i, np.clip(axis[i]*1.25,-1,1), (sign[i]>0).astype(int)
    return dict(hero=Hero("voice",305,805), score=Score(),
                posts=bank(cube.posts,y,x), bars=bank(cube.rails & (abs(z)>abs(x)),x,y),
                wall=bank(cube.rails & (abs(z)<=abs(x)),z,x),
                corners=np.flatnonzero(cube.corners), diag=cube.diagonals, x=x,y=y,z=z,
                front=np.where(z>0,1.,.065).astype(np.float32),
                angle=np.zeros(2), speed=np.zeros(2), clock=0., note=9., count=0,
                kick=9., crack=9., since=99., start=0, boots=0, lean=0., bass=0., hat=0.,
                mode=0, side=0, delayed=False)


def paint(rgb,i,tone,p):
    j = np.flatnonzero(p>.008)
    rgb[i[j]] += tone*p[j,None]


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",305,805),clock=0.,note=9.,count=0,kick=9.,crack=9.,
                 since=99.,start=0,boots=0,lean=0.,bass=0.,hat=0.,mode=0,side=0,delayed=False)
        a["angle"][:],a["speed"][:] = 0.,0.
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    a["clock"] += b
    a["since"] += b
    a["note"] += b
    a["kick"] += b
    a["crack"] += b
    t = a["clock"]
    if h.note or (h.on and abs(a.get("pitch",.5)-h.pitch)>.2 and a["note"]>.32):
        a.update(note=0.,count=a["count"]+1,pitch=h.pitch)
        a["lean"] = (.14+.31*h.pitch)*(-1 if a["count"]%2 else 1)
    a["hat"] += (a["lean"]-a["hat"])*(1-np.exp(-b/.21))
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.14))
    if e.kick:
        a["kick"] = 0.
        a["boots"] ^= 1
    if e.snap:
        a["crack"] = 0.
        a["side"] ^= 1
    if s.drop or f.pad["shove"].pressed:
        a.update(since=0.,start=e.beats,kick=0.,crack=0.,mode=max(0,s.drops-1)%4)
        if s.drop and f.track and f.track.phrase:
            phrases = f.track.phrases
            total = sum(p.kind=="chorus" and (not k or phrases[k-1].kind!="chorus")
                        for k,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.08)
            a["mode"] = max(0,total-1)%4
        a["angle"][:] = 0.
        a["delayed"] = a["mode"]==1
        a["speed"][:] = (6.,0.) if a["delayed"] else (6.,-6.) if a["mode"]==2 else (6.,6.)
    age,mode,n = a["since"],a["mode"],e.beats-a["start"]
    if a["delayed"] and age>.48:
        a["speed"][1],a["delayed"] = 6.,False
    flip = n//8%2
    act = (n//32+mode)%4
    burst = min(1.,max(0.,(10-age)/2))
    open_bar = max(burst,s.storm if s.drops else 0.) if not f.pad["standoff"].held else 0.
    walk = min(1.,max(0.,(open_bar-.55)*3.5))
    drive = max(s.drive,burst)
    bass = a["bass"]
    kick,crack = np.exp(-a["kick"]/.34), np.exp(-a["crack"]/.32)
    word = max(h.level,np.exp(-a["note"]/.37))
    # Two damped torsion springs. The hinges are loaded in opposite directions
    # in the third refrain. In the fourth the snare unlocks the other leaf.
    angle,speed = a["angle"],a["speed"]
    if age>1.65:
        if e.kick:
            j = a["boots"] ^ flip
            speed[j] += (1.66+3.04*walk)*(1 if n//16%2==0 else -1)
            if act in (0,3):
                speed[1-j] += (.65+2.7*walk)*(-1 if act==3 else 1)
        if e.snap:
            speed[a["side"]] -= 1.34+2.36*walk
    freq = f.knob["spring"]*np.array([3.28,3.28 if act==0 else 3.85])
    if mode==2 and n%8<3:
        freq[1] *= 1.42
    # Substeps keep the springs stable even at a slow frame rate.
    steps = max(1,int(np.ceil(b*30)))
    dt = b/steps
    for _ in range(steps):
        speed -= angle*freq**2*dt
        speed *= np.exp(-dt*(1.18+1.28*(1-walk)))
        angle += dt*speed
        stops = abs(angle)>1.52
        speed[stops] *= -.72
        np.clip(angle,-1.52,1.52,out=angle)
    swing = np.sin(angle)
    aperture = abs(swing)
    load = .27+.73*drive
    # Slats are foreshortened as the doors turn. Hi-hats catch the nails
    # along their ends. Bass physically spreads the top and bottom hinges.
    i,y,j = a["posts"]
    depth = a["front"][i]
    hinge = .47+.21*bass+.06*open_bar
    shifted = y-.27*swing[j]-.078*np.sin(t*1.7+j*2.4)
    if act==3 and walk>.6:
        shifted = shifted-.27*np.sin(t*2.1+j*np.pi)
    height = hinge*(1-.37*aperture[j])
    board = abs(shifted)<height
    lines = .5*(shifted/height+1)*round(f.knob["slats"])
    cut = abs(lines-np.rint(lines))
    plank = board & (cut>.232)
    paint(rgb,i,c["dust"],plank*depth*(.59+.27*drive)*(1-.57*aperture[j]))
    paint(rgb,i,c["oak"],plank*depth*(cut>.34)*.5)
    nail = board & (np.floor(lines)==a["count"]%round(f.knob["slats"]))
    paint(rgb,i,c["noon"],plank*nail*depth*word*.87)
    paint(rgb,i,c["noon"],board*(cut<.067)*depth*walk*(.19+.56*aperture[j]+.16*e.air))
    pins = abs(abs(y)-hinge)
    paint(rgb,i,c["brass"],(pins<.061)*depth*(.58+.42*bass))
    if walk>.1:
        inner = abs(shifted)-height
        paint(rgb,i,c["noon"],(inner>0)*(inner<.06+.24*aperture[j])*depth*open_bar)
    # Shafts of light sweep through the dust on the side rails. The kick
    # stretches them and the snare sends a second set flying the other way.
    i,z,j = a["wall"]
    side = np.where(a["y"][i]>0,1.,-1.)
    rake = z + (.74*swing[j]+.18*side)*(.6+.4*drive)
    if act==1:
        rake *= side
    strips = rake*(1.43+.31*bass)+.17*side+.14*kick
    light = abs(strips-np.rint(strips))
    paint(rgb,i,c["oak"],(light<.106)*load*(.60+.35*bass))
    paint(rgb,i,c["dust"],(light<.061)*load*(.33+.58*walk))
    slash = abs(z-side*(.90-2.5*min(1.,a["crack"])))
    paint(rgb,i,c["noon"],(slash<.174)*load*max(0.,1-a["crack"])*.75)
    # Hat and boots are missing pieces of the front lintel and sill.
    # At the shove the silhouette splits apart and the boards fly out
    # along the rails, leaving the centre of the doorway open.
    i,x,high = a["bars"]
    top = high==1
    depth = a["front"][i]
    brim = x-a["hat"]
    sole = abs(x-.12*a["hat"])-(.27+.16*kick)
    border = np.where(top,abs(brim)-.31,abs(sole)-.14)
    lit = (border>0)&(border<.25+.12*bass)
    shade = (1-walk)*depth
    paint(rgb,i,c["dust"],lit*shade*(.51+.24*drive))
    paint(rgb,i,c["noon"],(border>0)*(border<.074)*shade*(.51+.38*word))
    boot = (x>0)==bool(a["boots"])
    paint(rgb,i,c["brass"],(~top)*boot*(abs(sole)<.22)*depth*kick)
    if walk>.01:
        j = (x>0).astype(int)
        gap = abs(x)-(.15+.69*aperture[j])
        if act in (1,3):
            gap = np.where(top,gap,abs(x)-(.84-.69*aperture[j]))
        paint(rgb,i,c["oak"],(abs(gap)<.255)*walk*depth)
        paint(rgb,i,c["noon"],(abs(gap)<.125)*depth*walk*(.60+.37*burst))
        paint(rgb,i,c["brass"],(abs(gap+.22)<.06)*depth*walk)
    # Glint jumps between tips of the hat on every syllable, then ricochets
    # down to the spurs when the hat disappears.
    tip = abs(brim-(1 if a["count"]%2 else -1)*.35)
    hero = np.where(top,tip,abs(sole))
    chosen = np.where(top, True,boot)
    glint = (hero<.064+.063*word)*chosen*depth*np.where(top,1.-walk,1.)
    rgb *= s.light*min(1.,.20+.8*s.togo/8)*(1-.17*word)
    paint(rgb,i,c["noon"],glint*word*s.hero_light)
    i = a["corners"]
    up = a["y"][i]>0
    side = (a["x"][i]>0).astype(int)
    spur = np.where(up,crack*(side==a["side"]),kick*(side==a["boots"]))
    latch = a["diag"][i] ^ bool(flip)
    paint(rgb,i,c["brass"],a["front"][i]*(spur+(.26+.43*aperture[side])*latch*walk)*s.light)
    paint(rgb,i,c["noon"],a["front"][i]*(~latch)*burst*.67)
    rgb *= min(1.,.17+3*f.energy)
