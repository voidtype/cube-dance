"""An amber block with its middle third bored away. Each surviving piece splits
in thirds again as the groove gathers. A flute note opens a sea-green window
in the cut and leaves its reflection deep inside the block. In the break just
the mouths hover. On the drop we fall through the square shaft, emerge in
a teal copy and keep finding smaller blocks inside it. A second dive comes
backwards, from the far corners straight towards the crowd."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "A Deeper Life (feat. Isaac Aesili)", "artist": "Chaos In The CBD",
        "bpm": 120.0, "seconds": 484}
SWATCHES = {"amber": "#ff6906", "lip": "#ffc252", "deep": "#008d85",
            "sea": "#00ebc1", "breath": "#cdfff0"}
KNOBS = {"bore": Knob(1, .55, 1.45), "depth": Knob(1, .45, 1.8)}
PADS = {"dive": Pad("fire", "sea"), "invert": Pad("toggle", "amber")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    side = cube.rails & (abs(z) < abs(x))
    rim = ~side & ~cube.corners
    # Facing the audience, count the windows from the lintel clockwise.
    wall = np.where(cube.posts, np.where(x > 0, 1, 3), np.where(y > 0, 0, 2))
    d = np.where(cube.posts, y, x)
    rings = []
    for face in (z > 0, z < 0):
        i = np.flatnonzero(rim & face)
        rings.append((i, d[i], wall[i]))
    j = np.flatnonzero(side)
    k = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("lead", 310, 1260), rings=rings,
                tunnel=(j, (1-z[j])/2, np.sign(x[j]*y[j])),
                joints=(k, z[k]>0, x[k]*y[k]>0, cube.diagonals[k],
                        np.maximum(abs(x[k]),abs(y[k]))>.96),
                kick=9., cut=9., hand=1, breath=9., window=0, pitch=.5,
                time=0., dive=99., anchor=0, low=0., zoom=0., ink=0.)


def paint(rgb, i, colour, power):
    j = np.flatnonzero(power>.004)
    if j.size:
        rgb[i[j]] += power[j, None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=9., cut=9., breath=9., dive=99., anchor=0, low=0., zoom=0.,
                 time=0., ink=0., hero=Hero("lead", 310, 1260))
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["dive"] += b
    if s.drop or f.pad["dive"].pressed:
        v.update(dive=0., anchor=e.beats, zoom=0.)
    n = e.beats-v["anchor"]
    act, reverse, flip = n//32 % 4, n//16 % 2, n//8 % 2
    t = v["time"]
    dive = v["dive"]
    open_ = min(1., max(0., (10-dive)/2))
    go = max(s.drive, open_)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["cut"] = 0. if e.snap else v["cut"]+b
    if e.snap:
        v["hand"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    v["breath"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["breath"]>.28):
        new = (3, 2, 1, 0)[min(3, int(4*h.pitch))]
        if new == v["window"]:
            new = (new + (1 if flip else -1)) % 4
        v.update(window=new, pitch=h.pitch, breath=0.)
    age = v["breath"]
    voice = max(np.exp(-age/.68), .84*h.level)
    # An entire tier passes through the aperture in four beats. The next
    # takes over at exactly triple scale. In the verse only one axis moves.
    v["zoom"] += b*f.knob["depth"]*(.25 if open_ else .0625 if act==2 else .03125)
    zoom = v["zoom"] % 1
    if s.drops and s.drops%2==0:
        zoom = 1-zoom
    ink = bool(open_ or (s.drops and s.storm>.6 and act in (0, 2)))
    v["ink"] += (float(ink ^ f.pad["invert"].active)-v["ink"])*(1-np.exp(-b/.23))
    blue = v["ink"]
    stone = c["amber"]*(1-blue)+c["deep"]*blue
    bevel = c["lip"]*(1-blue)+c["sea"]*blue
    approach = .23+.77*min(1., max(0.,s.togo/8))
    alive = .26+.74*min(1., f.energy*3.5)
    light = s.light*approach*alive
    kick = np.exp(-v["kick"]/.38)
    cut = np.exp(-v["cut"]/.42)
    # Four corner blocks. A clap knocks out the diagonal braces of one
    # pair and leaves the other two in gold relief.
    i, front, diag, lace, outside = v["joints"]
    pair = diag == bool((n//2+flip)%2)
    keep = front & pair & (~lace | outside)
    paint(rgb, i, stone, keep*(.31+.32*low+.29*kick)*go*light)
    strike = diag == (v["hand"]>0)
    paint(rgb, i, bevel, (strike & front & (lace | (cut>.6)))*(.07+.87*cut)*go*light)
    if open_:
        paint(rgb, i, c["amber"], (~front & ~lace)*open_*.86*light)

    # The four cut walls of the shaft. Each hat leaves a line just
    # inside an amber step, like light grazing a machined surface.
    i, depth, sign = v["tunnel"]
    recess = depth if not reverse else 1-depth
    q = recess*(3 if act!=3 else 5) - v["zoom"]*2 + sign*.18*(1-open_)
    r = q-np.floor(q)
    ribs = (r < .095+.095*low+.12*open_) & ((sign==v["hand"]) | bool(open_) | (act==2))
    paint(rgb, i, stone, ribs*(.39+.48*go)*(.42+.58*go)*light)
    hat = max(0., 1-abs(f.audio.beat-.5)*5)*min(1., 4*e.air)
    paint(rgb, i, bevel, ((r>.36)&(r<.44))*hat*light*.77)
    flight = depth if s.drops%2 else 1-depth
    beam = np.clip(1.4-abs(flight*1.65-age)*5,0,1)
    paint(rgb, i, c["sea"], beam*(sign==(1 if v["window"]%2 else -1))*light*.72)
    if open_:
        paint(rgb, i, c["lip"], (abs(flight-(dive%2)/2)<.106)*open_*light)

    for back, (i, u, wall) in enumerate(v["rings"]):
        # The negative space in a Cantor set. Bass opens the main shaft,
        # kick pushes its shoulders apart, then eight smaller gaps appear.
        across = wall%2 == flip
        shift = (.11+.13*low)*np.sin(.36*t+wall*1.57)*(1-open_)
        if act == 1:
            shift += .19*np.sin(.84*t)*np.sign(wall-1.5)*(1-open_)
        scale = 3**(zoom-1) if open_ or act==2 else 1.
        size = np.where(across | bool(open_) | bool(back), scale, 1.)
        rad = np.abs(u-shift)/size
        middle = (.245+.17*low+.15*kick*go)*f.knob["bore"]
        offset = np.abs(rad - 2/3)
        solid = (rad>middle)&(rad<1.)
        if s.opened>8 or s.drops or back:
            solid &= offset>.122
        if act==3 or open_:
            solid &= np.abs(offset-2/9)>.039
        # The next scale, visible outside a magnified inner copy.
        solid |= (rad>1.18)&(rad<2.85)&(np.abs(rad-2.)>.35)
        rim = (abs(rad-middle)<.062) | ((abs(offset-.122)<.025)&(rad>.5)&(rad<.86))
        energy = (.45+.28*low+.21*kick*across+.18*open_)*light
        if back:
            energy *= (.58+.42*open_)*go*(across | bool(open_))
            solid &= bool(open_) & across
            rim &= (abs(rad-middle)<.04) | bool(open_)
        else:
            energy *= .67+.33*go
            if not s.drops and s.opened<16:
                solid &= across | (rad<.57)
        paint(rgb, i, stone, solid*energy)
        paint(rgb, i, bevel, rim*energy)
        # Flute across the empty middle. Its opposite reflection rises
        # inside the smaller square a fraction of a beat later.
        pos = shift+.28*np.sin(t*.48)*(1-go)+(.28*v["pitch"]-.14)
        gap = abs(u-pos)
        which = wall == (v["window"]+2*back)%4
        width = .15+.115*voice+.04*np.sin(min(1.,age)*np.pi)
        tip = np.clip((width-gap)*34,0,1)*which
        power = (.47+.64*voice)*alive*s.hero_light*(.45+.55*approach)
        if back:
            power *= min(1.,age*3)*(.4+.48*go)*max(open_, 1.-age/1.8)
        if not back and open_:
            answer = (wall==(v["window"]+2)%4) & (abs(gap-width*.74)<.06)
            paint(rgb, i, c["lip"], answer*power*open_)
        paint(rgb, i, c["sea"] if blue<.5 else c["amber"], tip*power)
        paint(rgb, i, c["breath"], (gap<width*.54)*tip*power*(.42+.52*voice))
