"""An egg inspector working nights. The belt indexes, then waits while each
syllable switches on a peach lamp behind a shell. The yolk rocks in silhouette.
The kick lifts a tray and the snare snaps its lid, with bass shaking loose straw
from the baskets. On the drop all four belts double their speed. On the second
one an eye looks back. The inspector lifts that egg into the warm top corner."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "All Good (Nerve Remix)", "artist": "Promenade", "bpm": 174.0, "seconds": 353}
SWATCHES = {"shell": "#fff2d8", "lamp": "#ff3306", "peach": "#ff8045",
            "straw": "#d25a0b", "wood": "#8b2815", "down": "#ffcb28"}
KNOBS = {"egg": Knob(1., .68, 1.29), "heat": Knob(1., .4, 1.55)}
PADS = {"candle": Pad("hold","peach"), "rescue": Pad("fire","down")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    side = abs(z)<.77
    u = np.where(side,z,x)
    # Split the tubes into four belts running across the booth and four returns.
    return dict(hero=Hero("voice",305,860), score=Score(), x=x, y=y, z=z, u=u,
                front=(z>.75), side=side, top=y>0, rails=cube.rails,
                outer=abs(y)>.91, posts=cube.posts, cross=cube.diagonals,
                nest=cube.corners & ~cube.diagonals, grain=(np.sin(39*u+4*y)>.18),
                index=0., start=0, note=9., light=0., pitch=.5,
                kick=9., clap=9., side_up=1, act=0, rescue=999., time=0.)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",305,860), index=0., start=0,
                  note=9., light=0., kick=9., clap=9., act=0, rescue=999., time=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    st["time"] += b
    t = st["time"]
    if s.drop:
        st.update(start=e.beats, act=s.drops, index=0.)
        if f.track and f.track.phrase:
            st["act"] = max(s.drops, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                         for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    n = e.beats-st["start"]
    change = n//8%2
    act = s.scene%4
    fan = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,fan)
    fast = s.since<48 or (go>.6 and act==2)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    if e.kick:
        st["side_up"] *= -1
    st["note"] += b
    if h.note or f.pad["candle"].pressed:
        st.update(note=0., pitch=h.pitch, light=1.)
    st["light"] = max(float(f.pad["candle"].held), st["light"]*np.exp(-b/.65),h.level*.73)
    lamp = min(1.,.26+1.12*st["light"]+.32*e.voice)
    if f.pad["rescue"].pressed or (s.drop and st["act"]>=2):
        st["rescue"] = 0.
    age = st["rescue"]
    st["rescue"] += b
    # Belt moves one cradle at a time, with a long dwell over the lamp.
    # All four start in register on the first downbeat.
    st["index"] += b*(1 if fast else .5 if go>.38 else .25)
    if e.beat and fast:
        st["index"] = round(st["index"])
    u,x,y,z = st["u"],st["x"],st["y"],st["z"]
    posts,rails,front,side,top = st["posts"],st["rails"],st["front"],st["side"],st["top"]
    shift = st["index"]%1
    p = max(0.,min(1.,(shift-.30)/.66))
    move = p*p*(3-2*p)
    if n//16%2:
        move = 1-move
    sep = .78 if fast or act==3 else 1.12 if go>.35 else 1.58
    roll = np.where(top ^ side, -move, move).astype(np.float32)
    offset = (.5*top+.25*side+.5*(z<-.76))*(1-fan)
    slot = u/sep-roll+offset
    gap = (slot-np.rint(slot))*sep
    radius = (.222+.032*e.rumble+.026*fan)*f.knob["egg"]
    oval = np.abs(gap)/radius + .19*st["outer"]
    lit = rails & (oval<1.) & (front | (go>.4) | (side & ~top))
    # Leave a dark bay behind the egg being examined.
    lit &= front | (side & (((x>0)==bool(change)) | (go>.48)) & (z>-.52)) | (fan>.1)
    if go<.35:
        lit &= ~top
    # Paint shells with rounded tips and a glint that rolls the other way.
    def add(mask, name, power):
        i = np.flatnonzero(mask)
        rgb[i] += c[name]*power
    lower = front & rails & ~top
    examine = lit & front & (abs(x-gap)<.43) & (~top | (fast and change==1))
    add(lit & ~examine, "shell", .36+.22*go+.32*fan)
    add(lit & (abs(gap+.11*np.sin(6.28*move))<.045) & ~examine, "peach", .55)
    add(rails & st["grain"] & (abs(gap)>.32) & ~top & (front | (go>.5)), "wood", .54)
    # Straw bunches pulse with bass. Force the tray to the opposite side
    # every eight beats and open a second basket when the drums are loud.
    baskets = (~top & front & ((x>0)==(st["side_up"]>0))) | (top & front & ((x>0)==bool(change)) & (go>.38))
    add(baskets & st["cross"], "straw", .45+.6*e.rumble)
    add(st["nest"] & baskets & (z>.96) & (e.rumble>.28), "wood", .72+.46*e.rumble)
    low = .14+.43*e.rumble
    add(posts & (y<-.76+low) & (front | (act%2==1)) & (np.sin(32*y+3*x+t*2)>.22), "straw", .43+.56*go)
    # A row of warm rollers keeps turning in the long drum passages.
    roller = abs(np.sin(8*y-3.14*st["index"]+x))<.40+.30*e.rumble
    add(posts & ~front & roller & (y<.45), "straw", go*.53)
    k,a = st["kick"],st["clap"]
    if k<1.25:
        rise = -.78+1.5*(1-(1-min(1.,k))**2)
        carriage = abs(y-rise)
        lift = posts & (front | (fast and (x*st["side_up"]>0)))
        add(lift & (carriage<.235), "lamp", go)
        add(lift & (carriage<.09), "peach", go)
    if a<1.:
        close = abs(abs(x)-max(0.,.76-1.42*a))
        add(rails & top & (close<.21) & ~side, "down", go)
        add(posts & front & (abs(y-.78+.85*a)<.16), "down", go*.85)
    if fan:
        # The entire bank of inspection lamps ignites at once.
        add(st["cross"] & front, "down", fan)
        add(st["nest"] & front & (z>.94), "peach", fan)
        add(side & rails & (oval<.72), "lamp", fan*.78)
    rgb *= s.light*(.24+.76*max(0.,min(1.,s.togo/8)))
    # A syllable shines straight through the shell. A little dark yolk is
    # suspended between two hot ends of the egg, swinging on its own inertia.
    yolk = abs(gap-.13*(st["pitch"]-.5)-.042*np.sin(8*st["note"]))
    power = s.hero_light*f.knob["heat"]
    add(lower & (abs(x)<.18) & (abs(x)>.085), "lamp", lamp*power*.82)
    add(examine, "shell", (.48-.47*lamp)*s.hero_light)
    add(examine & (yolk>.066), "lamp", power*lamp)
    add(examine & (yolk>.12), "peach", power*lamp*.50)
    add(lower & (abs(x)<.11) & ~st["outer"], "peach", power*(.11+.43*lamp))
    # One egg stays behind. Blink, roll right, go up in a sling, then nest.
    if age<48:
        along = .79*min(1.,max(0.,(age-3)/2))
        up = -.78+1.34*min(1.,max(0.,(age-5)/4))
        d = x-along if age<5 else y-up
        tray = lower if age<5 else (posts & front & (x>0))
        eye = abs(d-.04*np.cos(t*2.1))<(.008 if age%3<.33 else .081)
        egg = tray & (abs(d)<.29)
        rgb[tray & (abs(d)<.38)] *= .01
        add(egg & ~eye,"down",s.hero_light)
        add(egg & (abs(d)>.205),"shell",.58*s.hero_light)
        if age>8:
            add(st["nest"] & front & top & (x>0) & (z>.94),"down",(.68+.25*lamp)*s.hero_light)
    rgb *= .28+.72*min(1.,f.energy*4)
