"""Warp 1.9 on a magnetised picture tube. Green and magenta copies of the
picture slip apart. Each squeal punches a split bright bar into the front,
high or low with the pitch. The kick folds the bottom of the raster, the
snare rips the top sideways and the bass changes the separation of the guns.
Degauss! The four edges buckle between inner and outer strips, ring down and
register white. Next time the tube rolls sideways, then both axes fight."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Warp 1.9", "artist": "The Bloody Beetroots/Steve Aoki", "bpm": 130.0, "seconds": 202}
SWATCHES = {"green": "#9aff00", "pink": "#ff0088", "white": "#faffea"}
KNOBS = {"warp": Knob(1., .15, 1.8), "focus": Knob(1., .55, 1.55)}
PADS = {"degauss": Pad("fire","white"), "negative": Pad("toggle","green")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Each front chord has a coaxial partner 30 cm inwards.
    screen = cube.edges & (z>.75) & (cube.posts | (abs(x)<.77))
    u = np.where(cube.posts, y, x)
    v = np.where(cube.posts, x, y)
    front = cube.corners & (z>.95)
    return dict(score=Score(), hero=Hero("lead", 335, 1130), screen=screen,
                face=(z>.95), u=u, v=v, x=x, y=y, z=z, outer=abs(v)>.9,
                tube=cube.edges & ~screen, frame=front & ~cube.diagonals,
                cross=front & cube.diagonals, posts=cube.posts, bend=1-1.62*u*u,
                time=0., note=9., pos=0., pitch=.5, count=0, polarity=1,
                pulse=9., tear=9., ring=99., start=0, act=0, step=0., target=0.)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",335,1130), time=0., note=9., pulse=9., tear=9.,
                  ring=99., count=0, start=0, act=0, step=0., target=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    st["time"] += b
    t = st["time"]
    if s.drop:
        st.update(start=e.beats, act=s.drops, target=0., step=0.)
        if f.track and f.track.phrase:
            st["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                         for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    st["ring"] = 0. if s.drop or f.pad["degauss"].pressed else st["ring"]+b
    r = st["ring"]
    n = e.beats-st["start"]
    mode, flip, roll = (st["act"]+s.scene)%3, n//8%2, n//16%2
    hot = max(0., min(1., 10-r))
    drive = max(s.drive,hot)
    st["pulse"] = 0. if e.kick or s.drop else st["pulse"]+b
    st["tear"] = 0. if e.snap else st["tear"]+b
    if e.snap:
        st["polarity"] *= -1
    st["note"] += b
    # Hold each register for the duration of the squeal. Count a bend to a
    # different pitch as a new attack even when it has no separating silence.
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.16 and st["note"]>.18):
        st["count"] += 1
        st.update(note=0., pitch=h.pitch, pos=.19*(round(6*h.pitch)-3))
        st["target"] += (.19+.14*h.pitch)*(-1 if flip else 1)
    st["step"] += (st["target"]-st["step"])*(1-np.exp(-b/.07))
    ink,pink = (c["pink"],c["green"]) if f.pad["negative"].active else (c["green"],c["pink"])
    u,v,screen,posts = st["u"],st["v"],st["screen"],st["posts"]
    x,y,z = st["x"],st["y"],st["z"]
    front = screen & st["face"]
    width = f.knob["focus"]
    bass = e.rumble
    # The yoke rings down in three speeds. Different coils pull first each time.
    swing = np.exp(-r*.39)*np.cos(r*(4.7 if mode==1 else 6.28))
    sign = np.where(posts, 1., -1.).astype(np.float32) if mode==0 else (1 if mode==1 else -1)
    bow = st["bend"]*(.54+.24*bass)*f.knob["warp"]
    sweep = np.sin(t*.49+v*1.73+st["step"]+2.6*u)
    field = bow*(sweep*(1-hot)+2.5*swing*sign) + u*.28
    row = st["outer"] == (field>0)
    focus = np.abs(field)
    # Phosphor islands. The inner and outer rows take opposite stains.
    stain = np.sin(4.5*u+st["step"]*2.6+v*2+bow*2.3+(.7 if roll else .21)*t)
    gain = .62+.28*drive
    def add(mask,tone,power):
        i = np.flatnonzero(mask)
        rgb[i] += tone*power
    screen_ink = screen & ((drive>.4) | st["face"])
    add(screen_ink & row & (stain>.18) & (focus>.09),ink,gain)
    add(screen_ink & ~row & (stain<-.24) & (focus>.1),pink,gain)
    add(st["frame"] & ((x*y>0)==bool(flip)),pink,.54+.36*bass)
    # Flyback trails recede down the tube, the spacing follows the sub.
    band = np.where(abs(z)<.77,z,np.where(posts,y,x))
    scan = (1.4+.4*roll)*band + .22*t + .54*st["step"] + .29*bass
    fringe = abs(scan-np.rint(scan))
    add(st["tube"] & (fringe<.036+.073*bass) & (z>-.8),pink,.22+.52*drive)
    add(st["tube"] & (fringe>.469-.032*bass) & (z<.68) & ((z>-.77) | (drive>.5)),ink,.24+.43*drive)
    # Kick crushes the lower image to a point. The clap unzips the top.
    k,a = st["pulse"],st["tear"]
    if k<.87 and drive>.25:
        piston = abs(abs(x)-(.77-1.12*k))
        add(screen & (y<0) & (piston<.24),pink,drive)
        add(screen & posts & (abs(y+.78-1.46*k)<.18),pink,drive)
    if a<.94 and drive>.25:
        cut = x*st["polarity"]+.8-1.84*a if not roll else abs(x)*2-1.74*a
        add(screen & (y>0) & (abs(cut)<.34),ink,drive)
        add(st["cross"] & (y>0),c["white"],e.crack*drive)
    hat = max(0.,1-6*abs(f.audio.beat-.5))*min(1.,e.air*3)
    add(st["tube"] & (y>.74) & (abs(z)<.75) & (abs(np.sin(17*z))<.38),c["white"],hat)
    if hot:
        # A bent line switches rods where the bow crosses zero. As it settles
        # all four edges join on the outermost chord for one white rectangle.
        warp = sign*swing*st["bend"]*2.9
        if mode==0:
            warp += 1.9*swing*v*u
            add(screen & (np.abs(warp)>.85) & ~st["face"],pink,hot)
        clean = front & (st["outer"]==(warp>-.27))
        add(clean | st["frame"], c["white"], hot*(.71+.22*e.thump))
        add(st["tube"] & (z>.1) & (z<.75) & (y*float(st["polarity"])>0),ink,hot*.83)
    rgb *= s.light*(.18+.82*max(0.,min(1.,s.togo/8)))*(1-.23*h.shine)
    # A sharp white scan with two displaced colour copies. The second drop
    # throws it across horizontally and the last splits into a mirrored pair.
    side = (mode==2) ^ bool(roll)
    target = screen & (posts!=side)
    pos = st["pos"] + (.095 if st["count"]%2 else -.095)
    d = u - (np.sign(v)*pos if mode==0 or flip else pos)
    separation = (.14+.21*bass+.11*e.thump)*f.knob["warp"]
    flare = max(h.level,np.exp(-st["note"]/.31))
    add(target & (abs(d-separation)<.132*width),ink,s.hero_light*(.55+.45*bass))
    add(target & (abs(d+separation)<.132*width),pink,s.hero_light*(.55+.45*bass))
    add(target & (abs(d)<(.075+.14*flare)*width),c["white"],s.hero_light*(.4+.8*flare))
    rgb *= .24+.76*min(1.,4*f.energy)
