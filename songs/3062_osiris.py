"""Fourteen pieces of Osiris. Two broken halves of a lapis funerary mask, seven
inlays each. Low snarls pull the fragments into register, sharp drums knock
them back out. Each clear tone puts the life back into one pair in green.
The last bar shuts the eyes. The first drop seals the face with a gold stripe
down every joint, the second pulls the halves out into two beating wings."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Forgotten Myths", "artist": "KOAN Sound", "bpm": 172.0, "seconds": 270}
SWATCHES = {"lapis": "#2538ff", "gold": "#ff950c", "life": "#00ff96", "eye": "#efffbc"}
KNOBS = {"fracture": Knob(1., 0., 1.45), "wingspan": Knob(1., .45, 1.45)}
PADS = {"revive": Pad("fire", "life"), "unfold": Pad("hold", "gold")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Distance along each cheek, from the centre of the chin to the brow.
    front = np.flatnonzero(z > .81)
    u = np.abs(x[front])
    v = y[front]
    arc = np.where(u > abs(v), 2+v, np.where(v < 0, u, 4-u))
    side = (x[front] > 0).astype(int)
    ribs = np.flatnonzero((abs(x) > .81) & (abs(y) > .81) & (abs(z) <= .81))
    rear = np.flatnonzero(z < -.81)
    return dict(score=Score(), hero=Hero("lead", 280, 665), front=front, arc=arc,
                side=side, pieces=np.minimum(6,(arc*1.75).astype(int)), ribs=ribs, lower=y[ribs]<0, flank=np.sign(x[ribs]),
                depth=(.81-z[ribs])/1.62, rear=rear, ry=y[rear], rx=x[rear],
                column=cube.posts[rear], seam=cube.diagonals[front], tick=0.,
                strike=9., split=9., phase=0., low=0., last=0, bead=3, pitch=.45,
                pulse=np.zeros(7), life=9., start=0, flap=0., drop=0)


def ink(rgb, i, paint, level):
    j = np.flatnonzero(level > .012)
    rgb[i[j]] += paint * level[j, None]


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(strike=9., split=9., life=9., start=0, drop=0, low=0., hero=Hero("lead",280,665))
        a["pulse"].fill(0)
    h = a["hero"]
    s = a["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        a.update(start=e.beats, drop=s.drops, phase=0.)
        if f.track and f.track.phrase:
            a["drop"] = sum(p.kind == "chorus" and (i == 0 or f.track.phrases[i-1].kind != "chorus")
                            for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0) + .45*s.span)
    n = e.beats-a["start"]
    act, turn, mirror = s.scene%4, n//16%2, n//8%2
    seal = min(1., max(0., (11-s.since)/3))
    go = max(s.drive, seal)
    a["tick"] += b
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-b/.14))
    bass = a["low"]
    a["strike"] = 0. if e.kick or s.drop else a["strike"]+b
    a["split"] = 0. if e.snap else a["split"]+b
    if e.snap:
        a["last"] ^= 1
    k, r = a["strike"], a["split"]
    a["phase"] += b*(.19+go*(.44+1.9*bass))
    t = a["phase"]
    wing = (a["drop"] >= 2 and s.storm > .45) or f.pad["unfold"].held
    a["flap"] += (float(wing)-a["flap"])*(1-np.exp(-b/.34))
    spread = a["flap"] * f.knob["wingspan"]
    a["life"] = 0. if f.pad["revive"].pressed else a["life"]+b
    a["pulse"] *= np.exp(-b/.86)
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.2):
        bead = int(round(h.pitch*6))
        if bead == a["bead"]:
            bead = (bead + (1 if mirror else -1))%7
        a.update(bead=bead, pitch=h.pitch)
        a["pulse"][bead] = 1.

    # Each fragment slides independently within its mortise. In the break
    # the halves drift apart. A snare fractures one cheek from the brow down.
    i, d, side = a["front"], a["arc"], a["side"]
    q = a["pieces"]
    pos = d*1.75-q
    sign = 2*side-1
    idx = np.arange(7)
    jitter = np.sin(t*(1+.17*idx) + idx*2.45 + np.array([[0.],[1.6+turn]]))[side,q]
    split = np.maximum(0, 1-abs(6-q-6*r)*.65)*(side==a["last"])
    lock = max(seal, min(1., bass*.86 + e.thump*.35))
    shift = (.34*jitter*(1-lock)+.31*split*sign*(1-seal))*f.knob["fracture"]
    # Second life, the feathers bend away from the middle in sequence.
    bend = np.sin(1.58*s.since-.68*idx+np.array([[-mirror],[mirror]]))[side,q] if wing else 0.
    centre = .5+shift+.19*spread*bend
    width = .13+.088*go+.085*lock+.13*seal
    if act == 2:
        width = width*(.76+.24*(q%2==mirror))
    dist = abs(pos-centre)
    inset = (dist < width) & (~a["seam"] | (lock>.55))
    body = (.34+.45*go+.16*seal)*(1-.38*split)
    gold = np.where((q+act+turn)%3==0, .85, .06)
    ink(rgb,i,c["lapis"],inset*body*(1-gold))
    ink(rgb,i,c["gold"],inset*body*gold)
    ink(rgb,i,c["gold"],(abs(pos-centre+width)<.047)*(.45+.5*lock))
    # The kick drives a broad gold chin up both cheeks. The eyes open
    # together, then blink independently on the snare.
    wave = d if act != 3 else abs(d-2)*2
    hit = (abs(wave-3.9*k-.24)<.53)*(k<1.12)
    ink(rgb,i,c["gold"],hit*(.28+.64*go))
    eye = abs(d-3.36)
    iris = eye < (.08+.16*seal+.08*h.level)*(1-.9*e.crack*(side==a["last"])*(1-seal))
    ink(rgb,i,c["life"],iris*(.34+.51*go))
    ink(rgb,i,c["eye"],(eye<.061)*iris*(.44+.56*seal))
    ink(rgb,i,c["eye"],split*.8*go)

    # At the second opening the two wings lift clear of the chin.
    # Light runs out from the central crest to the free end of each pinion.
    if spread > .025:
        flight = min(1.,spread)
        arc = 4-d
        flap = .5+.5*np.cos(1.57*s.since+turn*sign)
        tip = 1.48+1.26*flap+.36*bass
        u = arc*5/np.maximum(tip, .1)
        barb = u-np.floor(u)
        rgb[i] *= (1-flight*np.where(arc<tip, .82, .94*(arc<3.58)))[:,None]
        ink(rgb,i,c["life"],(arc<tip)*(barb<.57)*flight*(.61+.31*seal))
        ink(rgb,i,c["gold"],(arc<tip)*(barb<.16)*flight)
        ink(rgb,i,c["eye"],(abs(arc-tip)<.13)*flight)
    # Four feather fans open into depth, from the lower pair on a
    # kick, the upper pair on a snare. The rear posts register their tips.
    j, z, low = a["ribs"], a["depth"], a["lower"]
    age = np.where(low,k,r)
    dart = np.clip(1.2-abs(z-age*1.24)*4,0,1)
    teeth = z*(3+turn)-.43*t+.24*a["flank"]*mirror
    vane = (abs(teeth-np.rint(teeth))<.15+.07*bass)
    reach = .31+.46*bass+.19*np.cos(t+a["flank"]*turn)+.28*spread
    ink(rgb,j,c["lapis"],vane*(z<reach)*(.29+.47*go))
    ink(rgb,j,c["gold"],dart*low*(.28+.52*go))
    ink(rgb,j,c["life"],dart*(~low)*(.26+.57*go))
    if spread > .04 or seal:
        fan = z-.44-.36*np.sin(1.57*s.since+low*2.1+a["flank"]*turn)
        ink(rgb,j,c["gold"],(abs(fan)<.19)*max(seal,min(1.,spread))*.88)
    j = a["rear"]
    off = a["ry"]-.58*np.sin(t+np.sign(a["rx"])*(1+act))
    ink(rgb,j,c["lapis"],a["column"]*(abs(off)<.16+.31*bass)*(.18+.39*go))
    ink(rgb,j,c["gold"],(abs(a["rx"])<.22+.25*seal)*(abs(a["ry"])>.81)*(.18+.62*seal+.26*e.crack*go))
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))*(1-.26*h.shine)
    # A pitch picks out a whole pair of inlays, with a white-hot core.
    flare = np.maximum(a["pulse"][q], (q==a["bead"])*h.level)
    flare = np.maximum(flare, np.clip(1-abs(q-4*a["life"])*.62,0,1))
    ink(rgb,i,c["life"],(dist<.44)*flare*s.hero_light)
    ink(rgb,i,c["eye"],(dist<.17)*flare*s.hero_light)
    rgb *= min(1., .18+3*f.energy)
