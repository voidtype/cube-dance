"""Pressure turns carbon into diamond. At first the kick drives opposed blue anvils into
four orange coals. Nadia's voice strikes a flaw, changing edge each syllable. Left
alone it burns like a filament. The build closes the jaws right down on that flaw.
At release the coals become a brilliant cut, with a glint skipping from facet to
facet on the synth. The second cut turns in steps, the third cleaves in two and
spins against itself. Each clap sends the chips flying down the depth rails."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pressure - Alesso Remix", "artist": "Nadia Ali, Starkillers, Alex Kenji, Alesso",
        "bpm": 128.0, "seconds": 367}
SWATCHES = {"carbon": "#ff4305", "steel": "#174aff", "cut": "#13ceff", "glint": "#e1ffff"}
KNOBS = {"Squeeze": Knob(1., .3, 1.35), "Carats": Knob(1., .56, 1.55)}
PADS = {"Cleave": Pad("fire", "cut"), "Twin": Pad("toggle", "glint")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Unfold each square about its centre. The four anvils are normal to
    # its edges, so the cut runs continuously through a 90 degree bend.
    wall = np.abs(x) >= np.abs(y)
    edge = np.where(wall, np.where(x > 0, 1, 3), np.where(y > 0, 0, 2))
    u = np.where(wall, -y*np.sign(x), x*np.sign(y))
    rims = np.flatnonzero((abs(z) > .76) & (np.maximum(abs(x), abs(y)) > .77))
    rods = np.flatnonzero((abs(z) <= .76) & (abs(x) > .76) & (abs(y) > .76))
    return dict(score=Score(), hero=Hero("voice", 300, 850), lead=Hero("lead", 306, 815),
                rims=rims, rods=rods, z=z[rods], pair=(x[rods]*y[rods] > 0),
                edge=edge[rims], u=u[rims], front=z[rims] > 0,
                bevel=(np.maximum(abs(x), abs(y))[rims]-.94)*1.15,
                angle=np.arctan2(x[rims], y[rims]).astype(np.float32),
                time=0., spin=0., torque=0., kick=9., clap=9., cut=99.,
                low=0., pitch=.5, strike=9., face=0, start=0, number=0, chips=0)


def paint(rgb, i, colour, light):
    pick = np.flatnonzero(light > .008)
    rgb[i[pick]] += colour * light[pick, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 300, 850), lead=Hero("lead", 306, 815),
                 cut=99., kick=9., clap=9., strike=9., low=0., torque=0., start=0, number=0)
    s = v["score"].follow(f, v["hero"])
    e, dt = s.ear, f.dt/s.span
    v["lead"].hear(f.audio, e, f.dt, s.span)
    v["time"] += dt
    v["cut"] += dt
    if s.drop or f.pad["Cleave"].pressed:
        v.update(cut=0., spin=0., torque=0., start=e.beats)
        v["number"] = max(1, s.drops)
        if s.drop and f.track and f.track.phrase:
            v["number"] = sum(p.kind == "chorus" and (j == 0 or f.track.phrases[j-1].kind != "chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.25*s.span)
    age, num = v["cut"], v["number"]
    bloom = min(1., max(0., (12-age)/3))
    hard = max(bloom, s.drive)
    cut = age < 12 or (age < 256 and s.storm > .56 and s.drive > .38)
    n = e.beats-v["start"]
    swap, turn, act = (n//8)%2, (n//16)%2, (n//32+num)%4
    twin = f.pad["Twin"].active or (cut and (num >= 3 or act == 3))
    h = v["lead"] if cut else v["hero"]
    v["strike"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"]) > .165 and v["strike"] > .24):
        v.update(strike=0., pitch=h.pitch, face=(v["face"]+(1 if h.pitch > .43 else 3))%4)
        v["torque"] += .34 if num == 2 else .21
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+dt
    if e.snap:
        v["chips"] ^= 1
    v["low"] += (min(1., e.rumble)-v["low"])*(1-np.exp(-dt/.16))
    low = v["low"]
    punch = np.exp(-v["kick"]/.35)
    kick = np.sin(np.pi*min(1., v["kick"]*1.7))**2
    spring = v["torque"]*(1-np.exp(-dt/.12))
    v["torque"] -= spring
    v["spin"] += (1-2*turn)*(spring + dt*(.03 if num == 2 else .12+.15*low))
    strike = max(np.exp(-v["strike"]/.43), .74*h.level)
    dim = .22+.78*min(1., max(0., s.togo/8))
    i, front, edge = v["rims"], v["front"], v["edge"]
    u, bevel = v["u"], v["bevel"]
    across = (edge%2 == swap)
    rear = np.where(front, 1., .32+.18*turn)
    power = rear*(.28+.51*hard+.21*bloom)
    size = f.knob["Carats"]
    if not cut:
        # Each pair has a bright bevel, a blue body and a black gap at the heel.
        # In a break the jaws hang apart with the carbon suspended between.
        pressure = min(1., (.33*low+.58*kick+.55*e.lift)*f.knob["Squeeze"])
        drift = .14*np.sin(v["time"]*.57+edge*1.57)*(1-hard)
        centre = drift + (.18*turn)*np.where(across, 1., -1.)*hard
        d = abs(u-centre)
        gap = .63-.41*pressure-.12*hard+.055*np.where(across, 1., -1.)
        jaw = d-gap+bevel*np.sign(u)
        width = (.12+.13*hard+.08*punch)*np.where(across, 1.1, .89)
        paint(rgb, i, c["steel"], (jaw > 0)*(jaw < width)*power)
        paint(rgb, i, c["cut"], (jaw > 0)*(jaw < .057)*power*(.41+.54*kick))
        coal = np.minimum(gap-.042, (.067+.18*low+.061*h.level)*size)
        paint(rgb, i, c["carbon"], (d < coal)*rear*(.42+.48*low+.19*kick))
        flaw = abs(u-centre-(v["pitch"]-.5)*.46+bevel)
    else:
        # Four faces of a cushion cut. Reflect the second half of every facet
        # after cleavage. During the first beat a split races towards each end.
        theta = v["angle"]
        phase = v["spin"] * np.where(front, 1., -.65)
        a = (np.abs(theta) if twin else theta) - phase + bevel*.74
        facets = (2 if act in (0, 1) else 3) + turn
        q = np.cos(facets*a)
        ridge = abs(q)-(.46-.25*low+.15*swap)+.26*kick*np.where(across, 1., -1.)
        if age < 1:
            travel = .86*(1-(1-age)**3)
            if twin:
                travel = np.where(across, travel, .86-travel)
            elif num == 2:
                travel = .86-travel
            ridge = abs(u)-travel
        thick = (.205+.105*low+.103*punch+.09*bloom)*size
        paint(rgb, i, c["steel"], (ridge > -.93*thick)*(ridge < 0)*power)
        paint(rgb, i, c["cut"], (ridge >= 0)*(ridge < thick)*power*(.74+.32*bloom))
        paint(rgb, i, c["glint"], (abs(ridge)<.055)*power*(.45+.46*punch))
        paint(rgb, i, c["carbon"], (abs(q)>.86)*(~across)*rear*(.48+.51*low))
        flaw = abs(u-.59*np.sin(phase*2+v["pitch"]*4.1)+bevel)
    # Diamond chips on the clap, then orange hydraulic return on the bass.
    j, z = v["rods"], v["z"]
    t = v["clap"]
    path = (.74-z) if not turn else (.76-abs(z))*2
    chip = abs(path-2.45*t+.24*(v["pair"] == v["chips"]))
    paint(rgb, j, c["cut"], (chip < .24)*max(0., 1.-t)*hard)
    paint(rgb, j, c["carbon"], (abs(z) < .11+.31*low)*(v["pair"] == bool(swap))*hard*.68)
    # Show the shear at the front before the fragments disappear into depth.
    if t < .68:
        slash = abs(abs(u) - (.96-1.28*t) + bevel)
        paint(rgb, i, c["cut"], (slash < .135)*front*(edge%2 == v["chips"])*hard*(1.-t))
    if bloom:
        paint(rgb, j, c["steel"], (abs(abs(z)-.56)<.165)*bloom)
    rgb *= s.light*dim*(1-.19*strike)
    # One facet catches the singer. Its opposite catches the lead after the split.
    face = (edge == v["face"]) | ((edge%2 == v["face"]%2) & twin)
    shine = front*face*(.32+.95*strike)*s.hero_light
    paint(rgb, i, c["glint"], (flaw < (.13+.24*strike)*size)*shine)
    rgb *= min(1., .19+3*f.energy)
