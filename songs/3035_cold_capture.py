"""A gold fugitive skips around the front on the growling bass, dodging ruby sights.
Kicks close the distance, snares fire harpoons from behind. In the break they
search blind. The drop catches the runner in a spreading block of electric blue
ice. It shatters from the inside and next time there are two prisoners."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Bounty Hunters", "artist": "Heist", "bpm": 175.0, "seconds": 287}
SWATCHES = {"sight": "#ff1536", "jet": "#ff7100", "mark": "#ffed80",
            "frost": "#0060ff", "crack": "#6defff"}
KNOBS = {"evasion": Knob(1, .35, 1.8), "jaw span": Knob(1, .55, 1.45)}
PADS = {"capture": Pad("fire", "frost"), "decoy": Pad("toggle", "mark")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # One unit per side, starting at the top left. Keep corner lacing
    # together, including where the coordinate wraps through zero.
    a = np.maximum(abs(x), abs(y))
    u, v = x/a, y/a
    arc = np.where(v >= abs(u), .5+.5*u, np.where(u >= abs(v), 1.5-.5*v,
                   np.where(-v >= abs(u), 2.5-.5*u, 3.5+.5*v))).astype(np.float32)
    track = cube.posts | cube.corners | (abs(z) > abs(x))
    side = np.flatnonzero(~track)
    front, back = (np.flatnonzero(track & (z*sign > 0)) for sign in (1,-1))
    return dict(score=Score(), hero=Hero("bass", 48, 230), arc=arc[front], rear=arc[back], front=front, face=np.empty((len(front),3),np.float32),
                back=back, side=side, depth=(1-z[side])*.5, diag=cube.diagonals[front],
                rail=(x[side]*y[side]>0), t=0., runner=.5, aim=.5, lock=.5,
                leap=0., kick=5., shot=5., cold=99., count=0, turn=1, bass=0., start=0)


def dist(x):
    return x-4*np.rint(x*.25)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",48,230), kick=5., shot=5., cold=99., leap=0.,
                  count=0, start=0, runner=.5, aim=.5, lock=.5, bass=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        st["start"] = e.beats
        if f.track and f.track.phrase:
            st["count"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        else:
            st["count"] += 1
    n = e.beats-st["start"]
    act = (n//32 + st["count"])%3
    st["t"] += b
    st["kick"] = 0. if e.kick else st["kick"]+b
    st["shot"] = 0. if e.snap else st["shot"]+b
    st["bass"] += (max(h.level,e.rumble)-st["bass"])*(1-np.exp(-b/.14))
    st["cold"] += b
    if s.drop or f.pad["capture"].pressed:
        st.update(cold=0., lock=st["runner"], aim=st["runner"], leap=0.)
    age = st["cold"]
    ice = min(1., max(0., (10-age)/2))
    pair = f.pad["decoy"].active or (st["count"] >= 2 and (ice or n//16%2))
    low, go = st["bass"], max(ice,s.drive)
    st["leap"] *= np.exp(-b/.52)
    if h.note:
        st["leap"] = 1.
        if age > 3:
            st["turn"] = (-1 if n//8%2 else 1) * (-1 if act==1 and h.pitch<.37 else 1)
            st["aim"] += st["turn"]*(.31+.69*h.pitch)*f.knob["evasion"]
    if age > 3:
        st["aim"] += b*(.03+.17*go)*st["turn"]
        st["runner"] += (st["aim"]-st["runner"])*(1-np.exp(-b/.14))
        st["lock"] += (st["runner"]-st["lock"])*(1-np.exp(-b/(.32+.33*(act==2))))
    # The sights keep searching when the engine goes quiet. During the
    # count-in they ratchet down to the exact outline of the prisoner.
    close = min(1., max(0., (16-s.togo)/16))
    gap = (.96+.34*np.sin(st["t"]*(.44+.5*go))-.51*e.thump)*f.knob["jaw span"]
    gap = .17 + max(.04,gap)*(1-close)*(1-ice)
    i = st["front"]
    arc, face = st["arc"], st["face"]
    q = dist(arc-st["lock"])
    if pair:
        q -= 2*np.rint(q/2)
    d = abs(q)-gap
    jaws = (d>0)&(d<.205+.215*low+.105*go)
    vents = (d<.26)|(abs(d-.41)<.065)|(d>.54)
    power = .48+.32*go+.18*e.thump
    face[:] = c["sight"]*(jaws*vents*power)[:,None]
    face += c["jet"]*((abs(d)<.052)*(.46+.35*e.thump))[:,None]
    # Kick runs along both arms towards the target. A snare throws
    # two grappling bolts, then their cables reel back into the dark.
    run = 1.75-1.95*st["kick"]
    face += c["sight"]*((abs(abs(q)-run)<.17)*go*.87)[:,None]
    j, z, shot = st["side"], st["depth"], st["shot"]
    chosen = (st["rail"] == bool(n//8%2))
    tip = abs(1-1.86*min(shot,1.12))
    cable = (z>tip)&(shot<1.09)&chosen
    rgb[j[cable & (z-tip<.38)]] = c["sight"]*(.21+.39*go)
    if shot < 1.08:
        rgb[j[(abs(z-tip)<.09)&chosen]] = c["mark"]*(.2+.44*go)
        barb = abs(abs(q)-(.24+abs(shot-.53)*2.96)) < .095
        face[barb] += c["jet"]*(.26+.48*go)
    radar = abs(z-(.16+.58*low))
    rgb[j[(radar<.045+.09*low)&~chosen]] = c["frost"]*(.28+.54*go)
    # The two rear launchers follow the lock in counterpoint.
    j = st["back"]
    aim = st["lock"] if act!=2 else -st["lock"]
    u = dist(st["rear"]-aim)
    r = abs(u)-(.48+.92*low if act else 1.53-.7*e.thump)
    rgb[j[abs(r)<.07+.105*low]] = c["sight"]*(.12+.37*go)
    if n//16%2 and not pair:
        rgb[j[abs(u)<.12+.16*low]] = c["frost"]*(go*.46)
    if ice:
        # The crack starts inside the cast. The two halves come unstuck
        # and ride out on the bass, leaving a bright fluted rim.
        extent = min(1.68 if not pair else .82, .66+age*1.09)
        slit = max(0., age-2)*.14*(.6+low)
        r = abs(q)
        solid = (r<extent)&(r>slit)
        shards = np.sin(22*q+3*low+st["diag"]*1.7)
        block = solid*((shards>-.44)|(age<1.3))
        face *= 1-ice
        face += c["frost"]*(block*ice*.775)[:,None]
        face += c["crack"]*(((abs(r-extent)<.07)|(abs(r-slit)<.072)|(block&(shards>.86)))*ice*.77)[:,None]
        j = st["side"]
        rgb[j[chosen & (abs(z-(.48+.3*np.sin(2*age)))<.145)]] = c["frost"]*ice
    dim = s.light*(1-.69*min(1.,close*2))
    rgb *= dim
    face *= dim
    # Black clearance around the gold head and the two exhaust puffs.
    u = dist(arc-st["runner"])
    if pair:
        u -= 2*np.rint(u/2)
    u *= st["turn"]
    size = .106+.064*st["leap"]+.047*h.level
    plume = ((u< -size-.044)&(u> -size-.18)) | ((u< -size-.24)&(u> -size-.31))
    face[(u< size+.04)&(u> -size-.34)] = 0.
    face += c["jet"]*(plume*s.hero_light*(.46+.54*low))[:,None]
    face += c["mark"]*((abs(u)<size)*s.hero_light*(.68+.27*st["leap"]))[:,None]
    rgb[i] = face
    rgb *= min(1.,.12+3*f.energy)
