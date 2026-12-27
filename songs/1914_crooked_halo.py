"""Messy in heaven. A bent lemon-gold halo rolls on the floor, teeters on a
front post and slips back down. A white feather caught in its split jerks
loose on each syllable. The snare spills lilac up the sides. On the drop
the halo stands on its rim, spinning on the front of the cube. The second
time it breaks into two counter-rotating crescents, rattling flat again
as the beat drains away."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "messy in heaven", "artist": "venbee, goddard.", "bpm": 172.0, "seconds": 170}
SWATCHES = {"gold": "#ff9c03", "lemon": "#ffe933", "bruise": "#8234fa",
            "lilac": "#cd7bff", "down": "#fff9ea"}
KNOBS = {"wobble": Knob(1., .1, 1.65), "spin": Knob(1., .35, 1.85)}
PADS = {"toss": Pad("fire", "lemon"), "split": Pad("hold", "lilac")}
TAU = 2*np.pi


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    front = np.flatnonzero(z > .80)
    floor = np.flatnonzero(y < -.80)
    post = np.flatnonzero(cube.posts)
    # The seam lies at the foot of the front face, shared by both rings.
    def rim(i, u, v):
        a = np.arctan2(u[i], -v[i])/TAU
        return i, a.astype(np.float32), np.hypot(u[i], v[i]).astype(np.float32)
    return dict(hero=Hero("voice", 302, 875), score=Score(),
                face=rim(front, x, y), floor=rim(floor, x, -z),
                post=post, side=np.sign(x[post]), up=y[post], near=z[post]>0,
                lane=(abs(x[post])+abs(z[post])>1.83), x=x, y=y, z=z,
                t=0., spin=0., lurch=0., kick=8., spill=8., toss=10.,
                tilt=0., hand=1, feather=.15, flutter=9., pitch=.5, foot=1,
                start=0, second=False)


def arc(u):
    return u-np.rint(u)


def paint(rgb, i, tone, light):
    j = np.flatnonzero(light>.012)
    if j.size:
        rgb[i[j]] += light[j,None]*tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",302,875), kick=8., spill=8., toss=10., tilt=0.,
                 flutter=9., lurch=0., start=0, second=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, spin=0., tilt=1., second=s.drops%2==0)
        if f.track and f.track.phrase:
            v["second"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))%2==0
    n = e.beats-v["start"]
    act, lean = (n//32)%3, 1-2*((n//8)%2)
    v["t"] += db
    t = v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["spill"] = 0. if e.snap else v["spill"]+db
    v["toss"] = 0. if f.pad["toss"].pressed else v["toss"]+db
    if e.snap:
        v["hand"] *= -1
    if e.kick:
        v["foot"] *= -1
        v["lurch"] += .095
    v["flutter"] += db
    if h.note:
        v["flutter"], v["pitch"] = 0., h.pitch
        # Swap ears even on repeated notes. High notes push it over the crown.
        v["feather"] = -np.sign(v["feather"])*(.105+.34*h.pitch)
    kick, spill = v["kick"], v["spill"]
    launch = max(0., min(1., (11-s.since)/3))
    go = max(s.drive, launch)
    bass = min(1., max(e.rumble, f.audio.bass))
    lifted = max(launch, s.storm if s.drops else 0., min(1.,max(0.,4-v["toss"])))
    v["tilt"] += (lifted-v["tilt"])*(1-np.exp(-db/.65))
    tilt = v["tilt"]
    split = f.pad["split"].held or (tilt>.55 and (v["second"] or act==1))
    wobble = f.knob["wobble"]
    shove = v["lurch"]*(1-np.exp(-db/.18))
    v["lurch"] -= shove
    way = -1 if (n//16+int(v["second"]))%2 else 1
    v["spin"] += way*(db*(.035+.058*go+.106*tilt)+shove)*f.knob["spin"]
    turn = v["spin"]
    rock = np.sin(t*1.32+turn*2.1)*wobble
    # Floor ring. The low end flattens the dent and pushes the contact
    # patch outwards. Only a pair of scuff marks survive the toss.
    i, a, r = v["floor"]
    d = arc(a-turn-.056*rock)
    dent = .14*wobble*np.cos(TAU*d*2+.8)
    edge = abs(r-1.035-dent)
    band = np.clip((.145+.095*bass+.025*go-edge)*17,0,1)
    band *= (abs(d)>.058) & (abs(d-.31)>.028)
    contact = np.clip((.071+.045*bass-abs(arc(a-.155*rock)))*17,0,1)
    paint(rgb,i,c["gold"],band*(.43+.3*go)*(1-.96*tilt))
    paint(rgb,i,c["lemon"],contact*(.4+.52*bass)*(1-.83*tilt))
    paint(rgb,i,c["bruise"],(abs(arc(a+turn*.67))<.105)*(.21+.65*bass)*go*(1-.85*tilt))
    # The two ends of the split run at different speeds once it breaks.
    i, a, r = v["face"]
    centre = .22*lean+.13*rock if tilt<.25 else turn
    long = .081+.060*go+.139*tilt
    for sign in (1,-1):
        end = centre if sign==1 else (-turn+.5 if split else centre+.48+.06*rock)
        gap = arc((end-a)*way*(sign if split else 1))
        # A dark notch just behind a polished leading lip.
        arc_len = long*(1.16 if act==2 else 1.)
        body = np.clip((arc_len-gap)*18,0,1)*(gap>-.028)*(abs(gap-.048)>.014)
        lip = np.clip((.039-abs(gap))*48,0,1)
        power = .42+.24*go+.29*tilt+.16*launch
        paint(rgb,i,c["lilac" if split and sign<0 else "gold"], body*power)
        paint(rgb,i,c["lemon"],lip*power)
    # The dent catches on the top rail as the halo tips upright.
    if launch:
        j = np.flatnonzero((v["y"]>.82) & (abs(v["x"])>.8))
        glint = abs(v["z"][j]-.8*np.cos(3.14*s.since)-.16*v["x"][j])
        paint(rgb,j,c["lemon" if not split else "lilac"], (glint<.45)*launch*.92)
    # A heel hitting the rail sends the halo bouncing up and back down.
    i, y, side = v["post"], v["up"], v["side"]
    depth = np.where(v["near"],1.,.27+.28*go)
    kick_y = -1.+(1.22+.66*go)*max(0.,1-(min(2.,kick)/.89-1)**2)
    heel = abs(y-kick_y-.18*side*v["foot"])
    paint(rgb,i,c["gold"],(heel<.24+.12*bass)*max(0.,1-kick/1.85)*depth*(.55+.55*go))
    # Lilac spilled drink slides over one ear in the quiet passages.
    # With drums it spits two ragged jets, staggered across the front.
    drift = .58*np.sin(.48*t)+.22*rock
    head = -1.+min(2.3,2.22*spill) if go>.45 else drift
    lag = head-y+.26*side*v["hand"]+.105*v["lane"]
    spray = np.clip((.57+.38*go-lag)*1.7,0,1)*(lag>0)*(abs(lag-.23)>.06)
    paint(rgb,i,c["lilac"],spray*depth*max(1-go, min(1.,1.55-spill)))
    pool = abs(y-.44*np.sin(1.7*t+side*lean)-.12*rock)
    paint(rgb,i,c["bruise"],(pool<.14+.34*bass)*depth*(.34+.49*go)*(1-.65*tilt))
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.22*h.shine)
    # White feather with a broken vane and a gold quill.
    i, a, r = v["face"]
    age = v["flutter"]
    place = v["feather"]+.039*np.sin(3*t)-np.sign(v["feather"])*.095*min(1.,age/3)
    u = arc(a-place)*np.sign(v["feather"])
    rgb[i[abs(u)<.095]] *= .16
    barb = (abs(u)<.082)*((np.cos(235*u+2*r)>-.26)|(r>1.18))
    white = max(.26, h.level, np.exp(-age/.54))
    paint(rgb,i,c["down"],barb*white*s.hero_light*1.25)
    paint(rgb,i,c["lemon"],(u<-.08)*(u>-.125)*s.hero_light*.7)
    rgb *= min(1.,.2+3.3*f.energy)*(1+.24*launch)
