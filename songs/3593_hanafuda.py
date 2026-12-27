"""Hana. A stack of lacquered cards on the left. Each kick turns a card
edge-on and deals it across the doorway. A pitched smack picks a flower
and the clap takes a pair off the table. The bass plumps the red cushion.
After the lone paulownia, five cards snap open across the top. Next hand
they open from the floor up, then two hands face each other over the table.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hana - Original Mix", "artist": "Fat Sushi", "bpm": 120.0, "seconds": 377}
SWATCHES = {"plum": "#ff1025", "iris": "#9423ff", "moon": "#fff1cc", "ink": "#511396"}
KNOBS = {"spread": Knob(1., .55, 1.23), "cushion": Knob(1., .4, 1.5)}
PADS = {"deal": Pad("fire", "moon"), "fan": Pad("hold", "plum")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    face = (z > .69) | (z < -.69)
    # Signed distance from the top centre round the frame, in edge half-lengths.
    u = np.sign(x)*np.where(abs(y) > abs(x), np.where(y>0, abs(x), 4-abs(x)), 2-y)
    i = np.flatnonzero(face & (abs(u)<3.03))
    j = np.flatnonzero(face & (abs(u)>=3.03))
    k = np.flatnonzero(~face)
    return dict(h=Hero("lead", 354, 864), score=Score(), frame=i, u=u[i],
                near=z[i]>0, base=j, x=x[j], front=z[j]>0, side=k, z=z[k], top=y[k]>0,
                stack=(x[i]<0)&(y[i]>.75)&(z[i]>0), cross=cube.diagonals[i],
                clock=0., kick=8., take=8., face=0, round=0, n=0, note=8., mark=0, origin=0)


def ink(rgb, i, paint, level):
    lit = np.flatnonzero(level>.009)
    rgb[i[lit]] += paint*level[lit,None]


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(kick=8., take=8., note=8., n=0, origin=0, round=0, h=Hero("lead",354,864))
    h = a["h"]
    s = a["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    a["clock"] += b
    for key in ("kick", "take", "note"):
        a[key] += b
    if s.drop:
        a.update(origin=e.beats, n=0, round=s.drops)
        if f.track and f.track.phrase:
            a["round"] = max(s.drops, sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    n = e.beats-a["origin"]
    act, swap = (n//32+s.drops)%4, n//8%2
    if e.kick or s.drop or f.pad["deal"].pressed:
        a.update(kick=0., n=a["n"]+1)
    if e.snap:
        a.update(take=0.)
    if h.note or (h.on and abs(h.pitch-a["mark"])>.21 and a["note"]>.22):
        a.update(note=0., mark=h.pitch, face=(a["face"]+1+int(3*h.pitch))%5)
    k, clap = a["kick"], a["take"]
    slam = max(0., min(1.,(11-s.since)/3))
    fan = max(slam, float(f.pad["fan"].held), s.storm*.85 if act!=3 else 0.)
    go = max(s.drive, slam)
    lean = min(1., max(0., s.togo/9))
    power = (.26+.56*go+.25*slam)*(.24+.76*lean)
    t = a["clock"]
    # The cushion has two bolsters. Bass squeezes them together, the
    # deal throws the piping up the front legs, hats pick out the stitches.
    i, x = a["base"], abs(a["x"])
    edge = .80-.48*e.rumble*f.knob["cushion"]
    hem = x-edge
    ink(rgb,i,c["plum"], ((hem>0)&(hem<.21+.24*e.rumble))*(a["front"] | (slam>.1))*power*(.63+.47*e.rumble))
    ink(rgb,i,c["iris"], (abs(hem)<.066)*power*a["front"])
    ink(rgb,i,c["moon"], (np.cos(34*x)>.26)*e.air*max(0.,1-5*abs(f.audio.beat-.5))*a["front"])
    i, z = a["side"], a["z"]
    # Pairs swept to the far corners. The bottom pair return on a kick.
    sweep = np.where(a["top"],clap,k)
    q = abs(z*(1-2*(n//16%2))-.65+1.65*sweep)
    ink(rgb,i,c["iris"], (q<.18)*power)
    ink(rgb,i,c["moon"], (q<.07)*power*.7)
    ink(rgb,i,c["ink"], (abs(z)<.07+.16*e.rumble)*(~a["top"])*power)
    i, u, near = a["frame"], a["u"], a["near"]
    d = abs(u)
    kick = min(1., k*1.55)
    rise = 3.-.96*np.sin(np.pi*kick)
    ink(rgb,i,c["plum"], (abs(d-rise)<.29)*(1-kick**3)*power*near)
    # The deck. A hard ivory edge on every second card.
    stack = a["stack"] & (abs(u+1)<.38-.10*kick)
    ink(rgb,i,c["ink"], stack*(.52+.23*e.thump)*(1-fan)*lean)
    ink(rgb,i,c["moon"], stack*a["cross"]*(.13+.30*e.thump)*(1-fan)*lean)
    # Five different prints. Fan out from one card, with a little recoil.
    spread = min(1.,s.since*1.68) if s.drops else 1.
    reach = (.55+.16*go+.10*e.rumble+.15*fan)*f.knob["spread"]
    spacing = max(.22,reach*(.23+.77*spread))
    centre = (.56*np.sin(t*.39) if act%2 else .42*(1-2*swap))*(1-slam)
    hand = u-centre
    if a["round"]%3==2 and fan>.48:
        hand = u-np.sign(u)*max(0.,2.95-1.42*s.since)
    if a["round"]%3==0 and s.drops and fan>.48:
        hand = (d-1.46)*1.54
    if n//16%2 and not slam:
        hand = -hand
    cell = np.rint(hand/spacing)
    local = (hand-cell*spacing)/spacing
    field = (abs(cell)<=2)&(near | (go>.46))
    if go<.38 and fan<.4:
        field &= (cell==0)&near
    suit = (cell+2+a["n"]//4)%5
    picked = (cell+2==a["face"]) if go>.38 else (cell==0)
    # A clap pulls two matching cards apart, showing their bare backs.
    width = .245+.067*fan-.19*e.crack*(abs(cell)==1)+.045*e.thump
    card = field & (abs(local)<width)
    shown = near | ((abs(cell)==(1+swap)) & (fan>.45))
    weight = power*np.where(near,1.,.39)*shown
    stamp = ((abs(local)<.105)&(suit==2)) | ((abs(abs(local)-.15)<.048)&(suit==3))
    stamp |= (local>.16)&(suit==0)
    ink(rgb,i,c["plum"], card*(suit<3)*weight*(1-stamp*.65))
    ink(rgb,i,c["iris"], card*(suit>=3)*weight*(1-stamp*.65))
    ink(rgb,i,c["moon"], stamp*card*weight*.68)
    # Snap and flick the selected pair off the two uprights.
    pair = abs(d-(1.06+clap*2.75))
    ink(rgb,i,c["iris"], (pair<.15)*(clap<.74)*power*near)
    rgb *= s.light
    # One card in flight, then the bright moon on the struck flower.
    toe = (1-2*swap)*(1.17+.40*(a["n"]%4))
    if act==2:
        toe *= (-1)**a["n"]
    p = min(1.,k*1.8)
    off = abs(u-(-1.+(toe+1.)*(1-(1-p)**2)))
    flip = .052+.185*abs(np.cos(p*np.pi))
    ink(rgb,i,c["moon"], near*(off<flip)*max(0.,1-k**2)*s.hero_light)
    hit = max(h.level, np.exp(-a["note"]/.39))
    ink(rgb,i,c["moon"], near*card*picked*(.24+.84*hit)*s.hero_light)
    rgb *= min(1.,.26+3*f.energy)
