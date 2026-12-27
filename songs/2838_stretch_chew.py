"""Want It, remade as a tug of war over the last blackcurrant marshmallow.
Two eyes track the finger and the singer pulls a thread of mint filling up
one cheek. On the drop the sweet tears in two. Every kick slaps the halves
together and each snare bites a scallop from the stretched elastic skin.
Later the teeth close vertically and the filling escapes down the sides."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Want It - Mefjus Remix", "artist": "Pola & Bryson, IYAMAH, Mefjus", "bpm": 172.0, "seconds": 213}
SWATCHES = {"berry": "#9521ff", "jam": "#d70872", "mint": "#26ffae",
            "sugar": "#caffeb", "iris": "#430956"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    face = np.flatnonzero(z > .78)
    rest = np.flatnonzero(z <= .78)
    bites = []
    for bx, by in ((-.94, .76), (.86, -.93), (.18, .95), (-.94, -.58),
                   (.98, .21), (-.32, -.98), (.77, .98), (-.98, .27)):
        dx, dy = x[face]-bx, y[face]-by
        bites.append(np.hypot(dx, dy) + .067*np.cos(10*np.arctan2(dy, dx)))
    return dict(h=Hero("voice", 340, 960), score=Score(), face=face, rest=rest,
                x=x[face], y=y[face], back=y[rest], depth=z[rest], leg=g.post[rest],
                lane=g.lane[rest].astype(np.float32), grain=g.grain[rest],
                teeth=bites, wounds=[], age=10., snap=10., voice=0., side=1,
                pull=.5, t=0., origin=0, chew=0, bass=0., step=0., look=0.)


def render(f, rgb):
    w, c = f.state, f.colour
    h = w["h"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        w.update(wounds=[], age=10., snap=10., voice=0., side=1,
                 pull=.5, t=0., origin=0, chew=0, bass=0., step=0., look=0.)
    if s.drop:
        w.update(t=0., origin=e.beats, chew=0, wounds=[(0, 0.)])
    t = w["t"] = w["t"] + dt
    w["age"] = 0. if e.kick or s.drop else w["age"]+dt
    w["snap"] = 0. if e.snap else w["snap"]+dt
    w["bass"] += (min(1., e.rumble)-w["bass"])*(1.-np.exp(-7*dt))
    b = w["bass"]
    w["step"] += dt*(.17+.48*b)
    n = e.beats-w["origin"]
    mirror, double, act = n//8 % 2, n//16 % 2, s.scene % 4
    surge = min(1., max(0., (11-s.since)/3))
    go = max(s.drive, surge)
    wild = s.since < 16 or s.storm > .65
    if h.note:
        w["side"] *= -1
        w["voice"] = 1.
        w["pull"] = h.pitch
    w["voice"] *= np.exp(-dt/.57)
    want = max(w["voice"], h.level)
    x, y = w["x"], w["y"]
    pop = np.exp(-w["age"]*2.5)
    recoil = np.sin(w["age"]*7)*pop
    snap = np.exp(-w["snap"]*2)
    side = w["side"]
    w["look"] += (side-w["look"])*(1-np.exp(-dt*5))
    front = np.zeros((len(x), 3), np.float32)
    if not wild:
        # A pillow dented by a fingertip, with a wafer of table showing.
        w["wounds"].clear()
        crawl = t % (4 if go > .6 else 8) / (4 if go > .6 else 8)
        hand = 1 if mirror else -1
        push = np.clip(1.-abs(crawl-.75)*5, 0., 1.)
        width = .29+.23*b+.12*go+.24*pop
        tall = .32+.32*go+.35*pop
        shift = -.24*hand*(push+.42*b) + .17*np.sin(t*.78)
        edge = width-.13*push*(x*hand > 0)
        body = (np.abs(x-shift)/edge)**4+(np.abs(y+1.)/tall)**4
        front[(y < -1.02) & (body >= 1) & (abs(x) < .85)] = c["sugar"]*.21
        front[body < 1] = c["berry"]*(.55+.28*want+.17*pop)
        tip = 1.-(1.-width+.18-hand*shift)*min(1., crawl/.72, (1-crawl)*4)
        front[(x*hand > tip) & (x*hand < tip+.5) & (y < -.86)] = c["mint"]*(.45+.43*push)
        # On a snare the doorway flies open across the top and slams shut.
        door = (y > .84) & (x*hand < -.75+1.36*snap) & (x*hand > -.84)
        front[door] = c["jam"]*(.37+.47*go)
        eyes = True
    else:
        # The ripped faces curl backwards. Bass stretches them apart,
        # and a kick squashes the centre seam back to a line.
        if e.snap:
            w["chew"] += 1
            if len(w["wounds"]) == 3:
                w["wounds"].clear()
            else:
                w["wounds"].append(((3*w["chew"]+mirror+act*2) % 8, t))
        u, v = (y, x) if act in (1, 3) else (x, y)
        shear = .14*np.sin(4*v+4*w["step"]) * (1 if mirror else -1)
        seam = np.abs(u+shear)-(.21+.45*b+.13*recoil)*(1-.88*pop)
        rim = np.full_like(x, 3.)
        for k, when in w["wounds"]:
            r = min(1., .64+4*(t-when))*(.75-.15*pop)
            np.minimum(rim, w["teeth"][k]-r, out=rim)
        whole = (seam > 0) & (rim > 0)
        inside = (rim < .21) | (seam < .095)
        front[whole & (u > 0)] = c["berry"]*(.6+.27*pop+.12*surge)
        front[whole & (u <= 0)] = c["jam"]*(.63+.22*pop+.15*surge)
        front[whole & inside] = c["mint"]*(.52+.22*snap)
        eyes = act in (1, 2) or double
    # Two eyes with dark, independently moving pupils. A blink between bites.
    if eyes:
        up = (.58 if wild else .24)+.29*np.sin(1.57*w["step"])+.15*b
        lid = .32*(1.-.95*np.exp(-((t % 8-7.6)/.16)**2))
        dy = y-up
        eye = (np.abs(x) > .79) & (np.abs(dy)<lid)
        pupil = (np.abs(dy-.08*w["look"])<.125) & (np.abs(x+.05*w["look"])<1.055)
        front[eye] = c["sugar"]*.76
        front[eye & pupil] = c["iris"]
    # Each syllable plucks one strand. Held notes tug it towards the roof.
    tip = -.71+(1.55*w["pull"]+.34)*want
    strand = (x*side > .84) & (y < tip) & (y > -.82)
    if eyes:
        strand &= ~eye
    front[strand] = c["mint"]*(.37+.4*want)
    pearl = (x*side > .81) & (abs(y-tip) < .19)
    front[pearl] = c["sugar"]*(.4+.53*want)
    rgb[w["face"]] += front
    # Sideways stretch marks in the sugar. The kick drives the bottom
    # pair out, the snare snaps the top pair back, bass winds up the rest.
    z, high, post = w["depth"], w["back"], w["leg"]
    press = np.where(high > 0, .78-1.75*snap, 1.9*pop-.94)
    ripple = np.clip((.205+.105*b-abs(z-press))*10, 0, 1)*(~post)*(z > -.74)
    swirl = np.sin(7*high+6*w["step"]+w["lane"]*3)
    twist = (swirl > .87-.12*b) & post
    rest = (ripple*(.32+.56*go))[:, None]*c["jam" if mirror else "berry"]
    rest[twist] = c["berry"]*(.3+.4*b)
    if wild:
        crumb = (w["grain"]>.86) & (np.sin(10*z+6*high+4*t) > .65-.4*snap)
        rest[crumb] = c["mint"]*(.33+.34*snap)
    if surge:
        rest[(z>-.32) & (z<.47) & (high>0)] = c["mint"]*(.68*surge)
    rgb[w["rest"]] += rest
    rgb *= min(1., f.energy*3)*(.28+.72*np.clip(s.togo/8, 0., 1.))*s.light
