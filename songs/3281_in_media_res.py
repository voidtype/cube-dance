"""A water balloon suspended a moment after it burst. The bass distends the blue
sphere, kicks suck the cherry skin back together on the left, claps pull fingers
of water apart on the right. Each pitched attack throws a white pearl out of
the front of the sphere. At the chorus, time catches up on all twelve edges
and the whole ball becomes an expanding crown of spray."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "In Media Res", "artist": "Mat Zo", "bpm": 124.0, "seconds": 251}
SWATCHES = {"skin": "#ff0636", "deep": "#0051fc", "water": "#00ede4", "pearl": "#c5fff9"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    side = np.isin(g.edge, [3, 7, 9, 11])
    front = ~side & (z > 0)
    u = np.where(side, z, np.where(g.post, y, x))
    # The spherical cap on each beam, in units of a half-edge.
    r = np.sqrt(np.maximum(0, (cube.xyz ** 2).sum(1) / 1.3**2 - 1.92))
    radial = .83 * abs(u) + .17 * r
    return dict(score=Score(), hero=Hero("lead", 310, 1140), r=radial, front=front,
                side=side, left=x < 0, x=x, y=y, z=z, u=u, grain=g.grain,
                lanes=np.where(g.post, np.where(x < 0, 0, 2), np.where(y > 0, 1, 3)),
                clock=0., kick=8., snap=8., notes=[], last=-1, bass=0., turn=0, recoil=0.)


def band(d, width):
    return np.clip((width - np.abs(d))*45 + .5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(clock=0., kick=8., snap=8., notes=[], last=-1, bass=0., turn=0, recoil=0.)
    st["clock"] += dt
    st["kick"] = 0. if e.kick else st["kick"] + dt
    st["snap"] = 0. if e.snap else st["snap"] + dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt*8))
    if e.beat and s.calm > 8:
        st["recoil"] = 1.
    if st["recoil"] and s.drive > .6:
        st["turn"] += 1
        st["recoil"] = 0.
    big = max(0., min(1., (16-s.since)/4))
    intro = f.track and f.track.phrase and f.track.phrase.kind == "intro"
    go = max(s.drive*(.38 if intro else 1.), big)
    t, bass = st["clock"], st["bass"]
    act = s.scene % 4
    phrase = (e.beats // 8) % 4
    front, side, r = st["front"], st["side"], st["r"]
    x, y, z = st["x"], st["y"], st["z"]
    left = st["left"] if s.drops < 2 else ~st["left"]
    # After the long quiet bridge gravity turns through a quarter turn.
    if st["turn"] >= 2 and act % 2:
        left = y > 0
    k, a = st["kick"], st["snap"]
    tension = np.clip(s.togo/8, 0., 1.)
    active = min(1., .25+2.3*f.energy)
    # A wobble crosses the surface. The two halves shear in opposite directions.
    slow = np.sin(t*np.pi/4)
    offset = (.05+.10*go)*slow*np.sign(x*y) + .045*np.sin(t*1.3+3*z)
    radius = (.132 + .14*bass + .035*h.level + .10*big) * (.48+.52*tension)
    d = np.abs(st["u"] - offset) * .75 + r*.25
    # Water hangs on the front, then reaches into the room on alternate pairs of beams.
    echo = (side & ((x*y > 0) == (phrase % 2 == 0))) if act % 2 == 0 else (~side & ~front)
    pair = ((st["lanes"] % 2 == phrase % 2) | (go < .45) | (act == 0))
    wet = (front & pair) | (echo & (go > .55) & (act != 0)) | (big > .4)
    core = np.clip((radius-d)*32, 0, 1)*wet
    if big or act == 2 and go > .4:
        core *= np.clip((d-.145)*35, 0, 1)
    rim = band(d-radius, .031+.013*bass)*wet
    blue = core*(.42+.32*bass+.21*big)
    aqua = rim*(.58+.22*go+.24*big)
    # Pieces of latex retract against time, then snap taut. A second thinner
    # edge follows, with a clear seam of black between it and the first.
    pull = max(0., 1.-k/.86)**2
    seam = .61+.08*slow+.20*pull - .27*(1-pull)*go + .08*(y*z)
    reach = (front | (side & (go > .5)) | ((act == 3) & (go > .6))) & left
    red = band(r-seam, .041+.045*go+.028*pull)*reach*(.62+.28*pull)
    red += band(r-seam-.235, .032)*reach*(.45+.46*pull)*(phrase % 2 == 1)
    # The clap breaks the opposite surface into a fan of jets of different lengths.
    jet = (r - .15 - min(1.1,a)*(.70+.27*y+.21*z))
    spray = band(jet, .095+.035*go)*(~left)*(front | side | (act == 1))*np.clip(1.45-a*1.5,0,1)*go
    aqua += spray*(.40+.6*st["grain"])
    if phrase == 3:
        blue += band(jet+.32,.052)*(~left)*go*.55
    # The leading crown splits, then rebounds in concentric waves.
    if big > 0:
        wave = s.since % 2
        crest = .13+.66*(1-abs(wave-1)**2)
        crown = band(r-crest, .072)*big
        aqua += crown*(.48+.5*st["grain"])
        red += band(r-(.98-crest), .043)*big*left
    for i in range(3):
        rgb[:, i] += blue*c["deep"][i] + aqua*c["water"][i] + red*c["skin"][i]
    rgb *= active*s.light*(.23+.77*tension)*(1-.28*h.shine)
    # Pitch chooses the beam, repeated notes ricochet to the opposite beam.
    if h.note:
        lane = min(3, int(4*h.pitch))
        if lane == st["last"]:
            lane ^= 2
        st["last"] = lane
        st["notes"] = [(lane, 0., h.pitch)] + st["notes"][:2]
    for lane, age, pitch in st["notes"]:
        pos = .055 + (.68+.19*pitch)*(1-(1-age/1.0)**2)
        pearls = band(r-pos, .047+.073*(1-age))*(st["lanes"] == lane)*front
        rgb += pearls[:, None]*c["pearl"]*(1.38*(1-age)*s.hero_light*active)
    st["notes"] = [(l,b+dt,p) for l,b,p in st["notes"] if b+dt < 1.]
