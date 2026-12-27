"""Lush Life in three summers. An apricot sun slides across two crossed straps, leaving a caramel
print and a pale line that Zara pulls up or down with each syllable. Kicks flip the bottom corners
inside out and claps whip the shade off the shoulders. The chorus uncovers three old sets of lines
at once, first on opposite corners, then folding towards each other like a closing parasol."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Lush Life", "artist": "Zara Larsson", "bpm": 98.0, "seconds": 201}
SWATCHES = {"sun": "#ff8717", "tan": "#b43d09", "line": "#ffd5ad",
            "strap": "#ff2755", "salt": "#fff6d7"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Two diagonals projected on the truss. Tilt the straps towards the audience.
    planes = tuple((x*a+y*b+0.37*(z-1)).astype(np.float32)
                   for a, b in ((1, .61), (-.72, 1), (.47, 1), (1, -.89)))
    front = np.flatnonzero(z > .77)
    return dict(score=Score(), voice=Hero("voice", 310, 840), g=g, planes=planes,
                near=((z > -.26) * (.62+.38*(z > .65))).astype(np.float32),
                far=(z < -.26).astype(np.float32), diagonal=x*y > 0, side_mask=x > 0,
                face=front, left=x[front] < 0, height=y[front], across=x[front],
                arms=np.where(z > 0, g.arm, 9).astype(np.float32),
                sunburn=np.zeros(cube.n, np.float32), pale=np.zeros(cube.n, np.float32),
                day=0., kick=8., clap=8., side=1, pitch=.5, last=.5, notes=0)


def ink(rgb, colour, amount):
    amount = amount.astype(np.float32, copy=False)
    for k in range(3):
        rgb[:, k] += colour[k]*amount


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["voice"], st["g"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st["sunburn"].fill(0)
        st["pale"].fill(0)
        st.update(day=0., clap=8., kick=8., notes=0)
    st["day"] += dt
    st["kick"] = 0. if e.kick else st["kick"] + dt
    st["clap"] = 0. if e.snap else st["clap"] + dt
    if e.snap:
        st["side"] *= -1
    if h.note:
        st["notes"] += 1
        st["last"], st["pitch"] = st["pitch"], h.pitch
    t = st["day"]
    force = max(s.drive, .68*e.drive, .9*s.storm)
    summer = s.drops >= 2 or bool(f.track and f.track.progress and f.track.progress > .5)
    flip = (e.beats//8) % 2
    tilt = (s.scene + int(summer)*2 + e.beats//16 % 2) % 4
    blast = min(1., max(0., (12-s.since)/3))
    alive = min(1., f.energy*3.5)
    shade = min(1., .28 + max(0.,s.togo)*.085) if s.since > 12 else 1.

    # Sun through crossed straps. The skin remembers both the sun and its negative.
    a, b = st["planes"][tilt], st["planes"][(tilt+1)%4]
    centre = 1.24*np.sin(t*np.pi/8) + .13*e.rumble
    if summer:
        a = np.abs(a)*1.65-1.15
    gap = np.abs(a-centre)
    width = .12 + .11*force + .038*s.storm
    straps = np.abs(np.abs(b)-(.72+.14*np.sin(t*np.pi/4))) < .145
    lit = (gap < width)
    shadow = straps & (s.since > 1.8)
    burn, pale = st["sunburn"], st["pale"]
    burn *= np.exp(-dt/.52)
    pale *= np.exp(-dt/1.65)
    np.maximum(burn, lit & ~shadow, out=burn)
    np.maximum(pale, lit & shadow, out=pale)
    near = st["near"]
    ink(rgb,c["tan"], burn * near * (.31+.19*force) * ~shadow)
    ink(rgb,c["sun"], lit * ~shadow * near * (.43+.29*force))
    ink(rgb,c["line"], pale * ~lit * near * .74)

    # The bass rolls a red hem round the front corners, the kick sends it up the straps.
    hem = st["arms"]
    core = np.abs(hem - (.22+.57*e.rumble))
    ink(rgb,c["strap"], (core < .057+.039*force) * (st["diagonal"] == flip) * (.34+.48*e.rumble))
    if st["kick"] < .86:
        bottom = np.abs(hem-1.36*st["kick"]-.08)
        ink(rgb,c["sun"], (bottom < .22) * (g.y < 0) * force * (1.-st["kick"]))
    if st["clap"] < .84:
        sweep = g.x*st["side"] + .5*(1-g.z)
        cut = np.abs(sweep-1.14+3.18*st["clap"]) < .42
        ink(rgb,c["line"], cut * (g.y > .74) * (g.z > 0) * force * .84)

    # Prints left by the last three summers, staggered in depth behind the two front posts.
    if s.storm > .42 or blast:
        reach = (st["side_mask"] == flip) if summer else (st["diagonal"] == flip)
        r = g.arm + .12*(1-g.z)
        fold = .13*np.sin(np.pi*(s.since/2 if s.drops else t/2))
        if summer:
            r = np.where(g.y > 0, r, 1.15-r)
        print_light = (near + np.float32(.5*blast)*st["far"]) * reach * np.float32(.46*s.storm+.52*blast)
        for i, name in enumerate(("strap","sun","line")):
            stripe = np.abs(r-(.25+.31*i+fold*(1-i))) < .051+.024*blast
            ink(rgb,c[name],stripe * print_light)
    rgb *= alive*s.light*shade*(1-.21*h.level)

    # Sung pitches choose the height of the new tan line. The other post keeps the previous note.
    face, x, y = st["face"], st["across"], st["height"]
    which = st["left"] == bool((st["notes"]+flip)%2)
    pitch = np.where(which, st["pitch"], st["last"])
    age = h.since/s.span
    place = (pitch-.5)*1.47 + .18*np.sin(t*np.pi/4)
    off = y - (x * (.36 if flip else -.36) if not summer else 0) - place
    dist = np.abs(off)
    voice = .31+.64*h.level+.31*np.exp(-age/.28)
    band = (dist < .104+.087*h.level) * np.where(which,1.,.6)
    if s.storm > .5:
        band = np.maximum(band, (np.abs(y+place) < .085)*.8)
    amount = (band*voice*alive*s.hero_light*shade).astype(np.float32)
    for k in range(3):
        rgb[face,k] += c["salt"][k]*amount
