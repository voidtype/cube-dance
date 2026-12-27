"""I Gotta Feeling. A town of lit windows under a slate skyline, with a
four-sided clock over the right-hand street. The singer works a great red
brush across the eaves, a stroke per syllable. The kick shakes the wet paint
loose, the clap splashes it sideways and the bass lights the shop fronts.
The tin tips at the chorus. Red runs down from the roof, staining the clock
on the twelfth beat. The second flood comes up through the streets instead."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Gotta Feeling", "artist": "Black Eyed Peas", "bpm": 128, "seconds": 289}
SWATCHES = {"slate": "#506999", "putty": "#ffce8d", "red": "#ff0310",
            "wine": "#ac0325", "wet": "#ff7460", "clock": "#fff2c1"}


def setup(cube):
    x, y, z = cube.xyz.T
    roof = np.concatenate([cube.paths[i] for i in (3, 10, 11)])
    # One block of buildings per edge. Windows on the upper row are
    # chimneys only where the roof steps up.
    a = np.where(abs(x[roof]) < 1, x[roof], z[roof])*.5+.5
    house = np.minimum(6, (a*7).astype(int))
    tall = np.array([1, 0, 1, 1, 0, 0, 1])[house]
    ridge = ((y[roof] > 1.15) == tall) & ((a*7)%1 < .82)
    curb = np.concatenate([cube.paths[i] for i in (1, 8, 9)])
    shops = np.where(abs(x[curb]) < 1, x[curb], z[curb])*.5+.5
    posts = np.flatnonzero(cube.posts & (z > 0))
    runs = np.zeros(cube.n, np.float32)
    for r in cube.runs:
        runs[r] = cube.rng.random()
    corners = np.flatnonzero(cube.corners & (z > 0))
    clock = (x[corners] > 0) & (y[corners] > 0)
    tick = (np.arctan2(x[corners]-1.15, y[corners]-1.15)/(2*np.pi))%1
    return dict(hero=Hero("voice", 305, 920), score=Score(),
                roof=roof, a=a, house=house, ridge=ridge, front=z[roof] > .99,
                roof_gain=np.where(z[roof] > .99, 1, .52).astype('f'),
                curb=curb, shops=shops, curb_gain=np.where(z[curb] > .99, 1, .47).astype('f'),
                posts=posts, fall=(1-y[posts])*.5, right=x[posts] > 0,
                strand=runs[posts],
                corners=corners, clock=clock, tick=tick, cross=cube.diagonals[corners],
                rim=z[corners] > 1.26, left=x[corners]<0, top=y[corners]>0,
                stroke=0, roll=0., notes=9., bass=0., kick=9., clap=9.,
                stains=np.zeros(7, 'f'), drips=np.full(2, 5.))


def paint(rgb, group, colour, level):
    k = np.flatnonzero(level > .005)
    p, v = group[k], level[k]
    for j in range(3):
        rgb[p, j] += colour[j]*v


def render(f, rgb):
    t, c = f.state, f.colour
    if f.discontinuity:
        t.update(stroke=0, roll=0., notes=9., bass=0., kick=9., clap=9.,
                 hero=Hero("voice", 305, 920))
        t["stains"][:] = 0
        t["drips"][:] = 5
    h = t["hero"]
    s = t["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    t["notes"] += dt
    t["kick"] = 0. if e.kick else t["kick"]+dt
    t["clap"] = 0. if e.snap else t["clap"]+dt
    t["bass"] += (e.rumble-t["bass"])*(1-np.exp(-dt/.17))
    t["drips"] += dt
    spill = max(0., min(1., (16-s.since)/4))
    go = max(spill, s.drive)
    # A deck may cue directly into the reprise after the Down section.
    section = f.track.phrase if f.track else None
    reprise = section is not None and any(
        p.kind == "down" and p.end <= section.time for p in f.track.phrases)
    second = s.drops >= 2 or (reprise and section.kind in ("chorus", "outro"))
    beat = int(s.since) if s.drops else e.beats
    act = beat//8
    live = min(1., f.energy*3)
    chorus = max(spill, s.storm)
    sub = t["bass"]
    # Seven gables, out and back. Old paint fades to wine between vocal lines.
    stains = t["stains"]
    stains *= np.exp(-dt/(4+7*go))
    if h.note:
        t["stroke"] += 1
        t["notes"] = 0.
        k = 6-abs(t["stroke"]%12-6)
        stains[k] = 1
        if k in (0, 1, 5, 6):
            t["drips"][int(k > 3)] = 0
    pos = (6.5-abs(t["stroke"]%12-6))/7
    t["roll"] += (pos-t["roll"])*(1-np.exp(-dt/.095))
    if s.drop:
        stains[:] = 1
        t["drips"][:] = 0
    a, roof = t["a"], t["roof"]
    new = min(1., max(0., (e.beats-24)/32)) if not s.drops else 1.
    if section and section.kind != "intro":
        new = 1.
    red = np.maximum(stains[t["house"]]*new, spill)
    gain = t["roof_gain"]*(.77+.23*go)
    gain *= t["front"] | ((a > .41) & (act%2 == 1))
    if second and spill:
        gain *= .52
    # The last row of lights stays broken into chimney pots as the roof floods.
    pots = t["ridge"] | ((a*7%1 < .24) & (e.air > .32))
    paint(rgb, roof, c["slate"], pots*(1-red)*gain)
    paint(rgb, roof, c["red"], (pots | (t["front"] & (red > .75)))*gain*red)
    # Clap flings the paint off the brush in two curved fans.
    fly = abs(a-t["roll"])-.88*t["clap"]
    paint(rgb, roof, c["wet"], np.clip(1-abs(fly)*6, 0, 1)*gain*go)
    # Shop shutters bounce open from the centres. On the return the
    # alternating shop signs get the red coat first.
    u, curb = t["shops"], t["curb"]
    scale = 5 if act%4 < 2 else 3
    sign = abs((scale*u)%1-.5)
    shutter = sign < (.04+.21*sub*go+.08*spill)
    scarlet = (np.floor(scale*u)+act//2)%2 == 0
    shop = t["curb_gain"]*(.23+.71*go+.18*spill)
    shop *= (t["curb_gain"] > .9) | ((u > .28) & (act%2 == 0) & (go > .5))
    paint(rgb, curb, c["putty"], shutter*~scarlet*shop)
    paint(rgb, curb, c["red"], shutter*scarlet*shop)
    if spill and second:
        paint(rgb, curb, c["red"], (sign > .18)*spill*t["curb_gain"])
    if spill:
        wave = abs(u-.5)-.45*np.sin(.8*s.since)**2
        paint(rgb, curb, c["wet"], np.clip(1-abs(wave)*6, 0, 1)*spill*shop)
    # Lit stairwells. Different strands have different viscosities.
    p, v, right = t["posts"], t["fall"], t["right"]
    up = second and (spill > 0 or act%4 < 2)
    if up:
        v = 1-v
    length = .22+.26*go
    stagger = t["strand"]*.21
    drop = t["drips"][right.astype(int)]*(.36+stagger)-v
    stroke = np.clip(1.3-abs(drop-.05)/length*2, 0, 1)
    kick = 1.24*t["kick"]-v-stagger+.16
    if act%2:
        kick += np.where(right, -.24, .05)
    run = np.clip(1.18-abs(kick-.06)*4.2, 0, 1)
    # The first wave holds on the jambs. A scalloped edge shows the meniscus.
    flood = np.clip(1.65*s.since, 0, 1)*(.49+.2*np.sin(1.52*s.since+right*2)) + stagger
    wet = np.maximum(stroke*new, run*go*new)
    wet = np.maximum(wet, spill*np.clip((flood-v)*30, 0, 1))
    window = (v*5%1 < .4) & (t["strand"] > .26) & (wet < .1)
    wall = .44+.56*min(1., (e.beats+2)/32) if not s.drops else 1.
    paint(rgb, p, c["putty"], window*wall*(.42+.29*go))
    paint(rgb, p, c["red"], wet*wall*(.83+.3*chorus))
    paint(rgb, p, c["wet"], new*wall*((abs(drop)<.045)*.84+(abs(kick)<.052)*go*.73+
                                   spill*(abs(flood-v)<.056)))
    # Clock hand steps round its square. The clap opens the shutters on
    # diagonal pairs of houses. Midnight finally catches the clock itself.
    j, clock = t["corners"], t["clock"]
    pair = (t["left"] ^ t["top"]) == bool(act%2)
    trim = t["rim"] & ~t["cross"]
    paint(rgb, j, c["wine"], trim*~clock*(.34+.68*go)*new)
    paint(rgb, j, c["wet"], ~clock*(pair | t["cross"])*e.crack*go*.87*new)
    time = (int(s.since) if s.drops else e.beats)%12/12
    hand = abs((t["tick"]-time+.5)%1-.5) < .096
    struck = s.drops and s.since >= 12 and chorus > .48
    paint(rgb, j, c["red"] if struck else c["clock"], clock*(trim*.41+hand*.86))
    if struck:
        paint(rgb, j, c["red"], clock*t["cross"]*(.47+.53*e.thump))
    tension = min(1., max(.16, s.togo/8))
    rgb *= s.light*live*tension*(1-.22*h.shine)*(1+.25*spill)
    # The singing brush has a bright bristle edge and a wet trailing stroke.
    gap = (a-t["roll"])*(1 if t["stroke"]%12<6 else -1)
    brush = np.clip((.14+.078*h.level-abs(gap+.055))*25, 0, 1)
    power = t["front"]*max(h.level, np.exp(-t["notes"]/.46))*s.hero_light*live
    power *= .45+.55*tension
    paint(rgb, roof, c["red"] if new > .05 else c["slate"], power*brush)
    paint(rgb, roof, c["clock"], power*(abs(gap-.055)<.078)*1.35)
