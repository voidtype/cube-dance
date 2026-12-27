"""Dancing in the Moonlight. One lemon moon draws a path over violet water.
A wave leaves a single silver fish standing on its tail. Each sung syllable
sends it wriggling up the sand, trailed by a school of pale green dancers.
The kick pushes the tide ashore and the backbeat scatters fish off the crest.
First they rise together, then in contrary motion, then over the roof.
The last breaker gathers everyone up and only dimples and moonlight remain."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dancing in the Moonlight", "artist": "Toploader", "bpm": 119.47, "seconds": 232}
SWATCHES = {"moon": "#ffed92", "pearl": "#f3fff3", "scale": "#83ff8c",
            "sea": "#412596", "shallows": "#138172"}


def setup(cube):
    x, y, z = cube.xyz.T
    shore = np.concatenate([cube.paths[k] for k in (1, 8, 9, 0)])
    dune = np.flatnonzero(cube.posts & (z > 0))
    sky = np.concatenate([cube.paths[k] for k in (3, 10, 11, 2)])
    flat = abs(x[sky]) < 1
    edge = np.where(flat, x[sky], z[sky])
    # The moon is on the outer lip. Its broken reflection runs down the
    # inner lip and across the back of the water.
    lane = np.zeros(cube.n, 'f')
    for r in cube.runs:
        lane[r] = cube.rng.random()
    rocks = np.flatnonzero(cube.corners & (z > 0))
    return dict(hero=Hero("voice", 310, 1110), score=Score(),
                shore=shore, beach=np.where(abs(x[shore])<1, x[shore], z[shore]),
                depth=np.clip(.5-.5*z[shore], 0, 1), slope=abs(x[shore])*.21,
                dune=dune, rise=y[dune]*.5+.5, right=x[dune]>0, lane=lane[dune],
                sky=sky, edge=edge, front=(z[sky] > .99) & flat, outer=y[sky] > 1.22,
                back=(z[sky] < -.99) & flat, glint=lane[sky], rocks=rocks,
                lace=cube.diagonals[rocks], low=y[rocks]<0, rim=z[rocks]>1.25,
                pool=np.hypot(abs(x[rocks])-1.15,abs(y[rocks])-1.15),
                tide=0., strike=8., kick=9., pitch=.4, note=9., fish=0, sway=0.,
                year=0, swell=0., end=0., bass=0.)


def lay(rgb, idx, tint, alpha):
    select = np.flatnonzero(alpha > .005)
    k, v = idx[select], alpha[select]
    for j in range(3):
        rgb[k, j] += tint[j]*v


def render(f, rgb):
    t, c = f.state, f.colour
    if f.discontinuity:
        t.update(strike=8., kick=9., note=9., fish=0, year=0, swell=0., end=0.,
                 bass=0., hero=Hero("voice", 310, 1110))
    h = t["hero"]
    s = t["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    part = f.track.phrase if f.track else None
    if s.drop:
        # Count contiguous runs of choruses as one, even if the player
        # drops us straight into the middle of the run.
        t["year"] = s.drops
        if part:
            ps = f.track.phrases
            runs = sum(p.kind == "chorus" and (i == 0 or ps[i-1].kind != "chorus")
                       for i, p in enumerate(ps) if p.time <= part.time)
            t["year"] = max(runs, s.drops)
    year = t["year"]
    t["kick"] = 0. if e.kick or s.drop else t["kick"]+db
    t["strike"] = 0. if e.snap else t["strike"]+db
    t["bass"] += (e.rumble-t["bass"])*(1-np.exp(-db/.23))
    t["note"] += db
    if h.note:
        t["note"], t["fish"], t["pitch"] = 0., t["fish"]+1, float(h.pitch)
    if (part and part.kind == "outro") or t["end"] > 0:
        t["end"] += db
    retreat = max(0., 1-t["end"]/5)
    release = np.clip((13-s.since)/5, 0, 1)
    go = max(release, s.drive)*retreat
    sub = t["bass"]
    live = min(1., f.energy*3.5)
    # Bare sand until the first school has washed up.
    early = min(1., max(0., (e.beats-12)/16)) if not year else 1.
    count = int(s.since) if year else e.beats
    act = count//8
    t["tide"] += db*(.31+.52*sub*go)
    t["sway"] += db*(2.8+2.6*go+1.8*h.level)
    tide = t["tide"]
    # A long breaker, then successively shorter ones, strides across the
    # floor from the rear. Bass changes the depth of the submerged sand.
    d, sand, shore = t["depth"], t["beach"], t["shore"]
    roll = np.sin(4.1*sand-tide)*.11
    contour = d+t["slope"]+roll
    water = .54-.32*sub-.14*np.cos(tide)
    ripples = np.sin(13*sand+1.7*tide+7*d)
    pool = (contour > water) & (ripples > .12)
    lay(rgb, shore, c["sea"], pool*(.58+.29*go))
    breaker = (1.01-1.22*t["kick"])-contour
    crest = np.clip(1.25-abs(breaker)/(.17+.14*go), 0, 1)
    lay(rgb, shore, c["scale"], crest*(.21+.65*go)*retreat)
    lace = abs(ripples) < .28+.32*sub
    lay(rgb, shore, c["sea"] if not year or act%3 == 0 else c["shallows"],
        (d < .1)*lace*(.58+.42*sub)*retreat)
    # Moon and its broken path. On the third run the school leaps
    # between the moon and the audience, crossing it on the backbeat.
    roof, x = t["sky"], t["edge"]
    moon = .45*np.sin(.25*tide)+.1*np.sin(tide*.6)
    gap = abs(x-moon)
    path = abs(x-moon*.64-.105*np.sin(8*x+tide))
    disc = (gap < .19+.08*h.shine) & t["front"]
    lay(rgb, roof, c["moon"], disc*(.55+.38*t["outer"]))
    lay(rgb, roof, c["pearl"], (path<.41)*t["back"]*(np.cos(22*x+2*tide)>.06)*.38)
    scatter = t["strike"]
    flying = np.clip(1.25-abs(gap-1.64*scatter)/.29, 0, 1)
    lay(rgb, roof, c["scale"], flying*t["front"]*go*(.21+.68*early))
    shoal = (np.cos(15*x+3*tide+1.6*t["glint"]) > .48)
    beaching = (year in (3, 4) or act%4 == 2) and year > 0
    if beaching or release:
        lay(rgb, roof, c["scale"], shoal*~t["back"]*(t["front"] | (x>.15))*go*(.47+.36*release))
    # The crossed lacing becomes splashes, then dimples in wet sand.
    low = t["low"]
    twirl = t["rim"] & (abs(t["pool"]-.13-.061*np.sin(tide*2.3)) < .044)
    lay(rgb, t["rocks"], c["moon"], twirl*low*(.38+.47*e.air))
    lay(rgb, t["rocks"], c["pearl"], t["lace"]*t["rim"]*(low*e.thump+~low*e.crack)*go*early*.76)
    # The dancers stand on their tails. The body slides from strand to
    # strand while the tip flicks the other way a little later.
    y, right, lane = t["rise"], t["right"], t["lane"]
    side = np.where(right, 1., -1.).astype('f')
    stagger = (year%2 == 0) ^ bool(act%2)
    if stagger:
        y = np.where(right, 1-y, y)
    jump = .09*np.sin(t["sway"]*.42+side)+.24*e.thump-.13*e.crack
    body = y-jump
    number = (5, 7, 4, 6)[(act//2+year)%4]
    wave = body*number+.21*np.sin(tide+side*2)
    fidget = np.sin(wave*1.7+t["sway"]+side*1.3)
    scales = (wave+.33*(lane-.5)*fidget)%1
    shimmy = abs(lane-.5-fidget*.36) < .37+.18*release
    school = (scales < .38+.21*release) & shimmy
    if year == 1 and act%4 < 2:
        school &= y < .73
    elif year == 4:
        school |= (scales > .89) & (lane > .48)
    # First wave leaves one fish. The first answer leaves five. Keep
    # the conspicuous silver soloist clear of the green ranks.
    appear = early
    t["swell"] += (max(.25*appear, go*appear)-t["swell"])*(1-np.exp(-db/.41))
    bright = max(release, t["swell"])*retreat
    lay(rgb, t["dune"], c["scale"], school*bright*(.63+.38*release))
    lay(rgb, t["dune"], c["pearl"], (scales < .13)*bright*(.48+.35*e.crack))
    if release:
        # The high water mark climbs both posts, then slides back slowly.
        rush = .13+.75*abs(np.sin(s.since*1.05+right*(year-1)*.6))
        foam = np.clip(1.35-abs(y-rush-.07*fidget)/.21, 0, 1)
        lay(rgb, t["dune"], c["shallows"], foam*release)
    dim = min(1., max(.27, s.togo/8))
    rgb *= s.light*live*dim*(1-.23*h.shine)*(1+.25*release)
    # Voice: one larger fish, leaping to the pitch of each syllable.
    age = min(1., t["note"])
    leap = .11+.48*t["pitch"]+.27*4*age*(1-age)+.045*np.sin(tide)
    off = y-leap-.10*(lane-.5)*np.sin(t["sway"]*1.5+8*y)
    singer = right == bool(t["fish"]%2)
    head = np.clip(1.3-abs(off)/.114, 0, 1)
    tail = (off < -.13) & (off > -.235) & (lane > .46)
    vocal = live*s.hero_light*(.47+.53*dim)*retreat*(.64+.57*h.level)
    rgb[t["dune"][singer & (abs(off) < .17)]] *= .12
    lay(rgb, t["dune"], c["pearl"], head*singer*vocal*1.23)
    lay(rgb, t["dune"], c["moon"], tail*singer*vocal)
    if retreat < 1:
        # In the long fade a narrow golden reflection survives the last wave.
        glow = (1-retreat)*min(.43, 7*f.energy)
        lay(rgb, roof, c["moon"], disc*glow)
        lay(rgb, shore, c["moon"], (abs(sand-moon)<.23)*(d < .1)*glow)
