"""A tomato plant in a tin on the ninth floor. A new runner spills over the rail
with each lilt of the voice. Lights go on behind the plants, floor by floor.
Every balcony goes green together at the drop and a yellow finch flies out.
On the return the garden hangs down from the roof, thick with pink geraniums.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ghettos & Gardens (Bachelors Of Science D&B Remix)", "artist": "Justin Martin, Leroy Peppers", "bpm": 174.98, "seconds": 386}
SWATCHES = {"putty": "#a3999e", "sodium": "#ff7718", "tomato": "#ff3022",
            "vine": "#00bc47", "shoot": "#b7ff54", "finch": "#ffe36a", "pink": "#ff3688"}


def setup(cube):
    a = Place(cube)
    post = np.flatnonzero(a.post)
    # The end beams are the roof garden and the row of shops at street level.
    beam = np.flatnonzero(np.isin(a.edge,(1,5,8,10)) & ~a.corner)
    side = np.flatnonzero(~a.post & ~np.isin(a.edge,(1,5,8,10)) & ~a.corner)
    corner = np.flatnonzero(a.corner)
    y = np.clip((a.y[post]+.86)/1.72, 0., .999)*9
    level = y.astype(int)
    tower = (a.x[post]>0).astype(int) + 2*(a.z[post]<0)
    return dict(score=Score(), hero=Hero("voice", 285, 780), post=post, tower=tower,
                level=level, y=y, row=(y-level).astype(np.float32), lane=a.lane[post].astype(np.float32),
                beam=beam, x=a.x[beam], roof=a.y[beam]>0, street=a.z[beam]>0,
                side=side, depth=a.z[side], hand=a.x[side]>0, top=a.y[side]>0,
                corner=corner, near=a.z[corner]>0, cage=cube.diagonals[corner],
                perch=(a.x[corner]>0) ^ (a.y[corner]>0), b=0., kick=9., fly=9.,
                node=0, branch=0, step=0, hop=0, growth=np.zeros(4), wind=0.,
                buds=np.full((4,9), 9.), window=np.zeros((4,9),np.float32))


def render(f,rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity or s.drop:
        v.update(b=0., kick=9., fly=9., hop=0, step=0, branch=0, node=0)
        v["buds"].fill(9.)
        v["growth"].fill(0.)
        v["window"].fill(0.)
    v["b"] += dt
    b = v["b"]
    act, bar = (int(b/32) + s.drops) % 4, int(b/8) % 4
    garden = s.since < 12
    hanging = s.drops > 0 and s.drops % 2 == 0
    drive = max(s.drive, .92*s.storm)
    light = (.22+.78*min(1.,3*f.energy))
    sun = min(1.,.12+max(0., s.togo)/9)
    v["wind"] += dt*(.42+.83*drive+e.air*.65)
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["fly"] = 0. if e.snap or s.drop else v["fly"]+dt
    v["window"] *= np.exp(-dt/2.1)
    if e.kick:
        v["step"] += 1
        # Three flats in a stair up the building. The bass opens the blinds.
        lit = (v["step"]*(1+bar%2) + np.arange(3)*3) % 9
        for i in range(4):
            v["window"][i,(lit+i*(act+1))%9] = 1.
    if e.snap:
        v["hop"] += 1
    v["buds"] += dt
    if h.note:
        # Tie a runner back to the railing when it has passed three floors.
        v["branch"] += 1
        which = ((v["branch"]//3) + bar//2) % 2
        v["node"] = (8 - (v["branch"]%3) - int(5*h.pitch)) % 9
        v["buds"][which,v["node"]] = 0.
        v["growth"][which] = min(9.,v["growth"][which]+1.6)
        if s.drops:
            v["buds"][1-which,8-v["node"]] = .32
            v["growth"][2+which] = min(8.,v["growth"][2+which]+1.1)
    v["growth"] *= np.exp(-dt/26)
    # Render four towers. The rear pair are only a few orange windows at dusk.
    t, y, floor, row = v["tower"], v["y"], v["level"], v["row"]
    face = t < 2
    course = 8-floor if hanging else floor
    stagger = course + 2*t
    age = v["buds"][t,course]
    window = v["window"][t,course]
    lean = np.sin(1.7*stagger+v["wind"])*.105
    main = (t == (bar//2 if s.drops else act%2))
    inhabited = main | ((stagger+bar)%3==1) | (face & garden)
    shelf = (row < .125) & (face & inhabited)
    room = (row > .26) & (row < .49+.39*e.rumble)
    open_now = ((window > .15) | ((stagger+bar) % 5 == 1)) & (inhabited | face)
    drop = max(float(garden), min(1.,s.storm*1.15) if s.drops else 0.)
    shoot = (8-course < v["growth"][t]+.85) | ((stagger+bar) % 3 == 0)
    thick = .20+.19*e.rumble+.13*drive
    leaf = abs(row-.55-lean - .16*(v["lane"]-.5)) < thick*(.68+.30*drop)
    grown = leaf & (shoot | garden) & (face | (stagger+bar)%2 == 1)
    grown &= inhabited | (age < 1.2)
    if not s.drops and b < 16:
        grown &= (t==0) | (age < 1.2)
        open_now &= main | (window > .55)
    # A kick races up the stairs, then inverts or crosses to the opposite tower.
    climbed = 9*v["kick"]*1.28
    travel = 9-y if hanging else y
    if act % 2:
        travel = np.where(t%2==0, travel, 9-travel)
    step = (abs(travel-climbed) < 1.25) & (face | (bar>1))
    post = v["post"]
    towers = c["putty"]*(shelf*(.36+.18*drive)*(1-.48*drop))[:,None]
    towers += c["sodium"]*((room & open_now & ~grown)*(.43+.5*window))[:,None]
    towers += c["vine"]*(grown*(.48+.27*drive+.38*drop))[:,None]
    towers += (c["shoot"] if s.drops else c["sodium"])*(step*drive*.62)[:,None]
    # The voice draws one bright green line from its tin to the next balcony.
    # A clear space around the new flower makes the vocal stand out.
    flower = c["pink"] if hanging or act==3 else c["tomato"]
    stalk = (age < 1.65) & (v["lane"] < .78)
    towers += c["shoot"]*(stalk*np.exp(-age/.94))[:,None]
    tip = (8-v["node"] if hanging else v["node"]) + .68
    which = ((v["branch"]//3) + bar//2) % 2
    if v["branch"]:
        age_tip = v["buds"][which,v["node"]]
        if age_tip < 2.:
            reach = min(1.,age_tip)*2.4
            delta = (tip-y)*(1 if tip>3 else -1)
            tendril = (t==which) & (delta >= 0) & (delta <= reach)
            towers[tendril] = c["shoot"] * (.85-.23*age_tip)
            bloom = (t==which) & (abs(delta-reach) < .74+.39*h.level)
            towers[bloom] = flower * (1.26-.3*age_tip)
    rgb[post] += towers
    # Street stalls open in opposite directions on the low end. At the drop
    # they become hanging baskets, their weight tugging them into the corners.
    x, roof, street = v["x"], v["roof"], v["street"]
    sway = .08*np.sin(v["wind"]+2*x)
    pos = x + sway + .15*e.thump*np.where(roof,1,-1)
    arch = abs((pos+.24) % .50-.25)
    baskets = arch < (.056+.062*e.rumble+.044*drop)
    shops = (roof == (bar%2==0)) | garden | (street & (bar==3))
    active = shops & (street | ((drive>.48) & (pos>0)))
    green = (roof == hanging) | garden
    beams = c["vine"] * ((active & baskets & green)*(.44+.4*drive+.25*drop))[:,None]
    beams += c["sodium"] * ((active & baskets & ~green)*(.33+.37*drive))[:,None]
    fruit = (arch < .052) & (abs(pos) > (.56-.5*e.thump)) & street
    beams += flower*(fruit*(.44+.55*drive))[:,None]
    # The snare releases the finch from a crossed cage, wingbeats behind it.
    hop = v["hop"]
    d = (x if hop%2 else -x) + 1 - 2.28*v["fly"]
    bird = (roof == (hop%4<2)) & street & ((abs(d)<.19) | (abs(d+.36)<.062))
    beams += c["finch"]*(bird*(.61+.36*drive))[:,None]
    rgb[v["beam"]] += beams
    lane = (v["hand"]==(hop%2==1)) ^ v["top"]
    trail = abs(v["depth"] - (1-2.38*v["fly"])) < .34
    ripple = abs(v["depth"] + 1 - 2.5*v["kick"]) < .44
    rgb[v["side"]] += c["finch"]*((trail & lane)*drive*.53)[:,None]
    rgb[v["side"]] += c["vine"]*((ripple & ~lane)*drive*.97)[:,None]
    cage = v["near"] & (v["perch"] == (hop%2==1))
    rgb[v["corner"]] += c["finch"]*((v["cage"] & cage)*(.34+.55*e.crack))[:,None]
    if garden:
        fruiting = v["perch"] == (int(b/2)%2==0)
        rgb[v["corner"]] += flower*((~v["cage"] & fruiting & v["near"])*.89)[:,None]
    rgb *= s.light * light * (1.0 if garden else sun*(.64+.24*drive))
