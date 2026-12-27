"""Warrior. Two kendo fighters bow, then probe the centre with pale bamboo tips.
Every pitched attack changes the guard. Sub bends their lacquer plates, a kick
stamps a foot and a snap loosens a scarlet helmet tie. The first shout brings
one blade down through the other man's guard. They run through and turn.
Next comes a double cut, then a low parry that climbs back up both blades."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Warrior", "artist": "Eprom/G Jones", "bpm": 124.0, "seconds": 202}
SWATCHES = {"lacquer": "#3d24e8", "edge": "#796aff", "cane": "#ffcf64",
            "tip": "#fff5cd", "tie": "#ff1020"}
KNOBS = {"reach": Knob(1., .4, 1.45), "stance": Knob(0., -.26, .26)}
PADS = {"men": Pad("fire", "cane"), "cross": Pad("hold", "tie")}


def setup(cube):
    x, y, z = (cube.xyz.T / 1.3).astype(np.float32)
    side = np.sign(x)
    post = cube.posts | (cube.corners & (np.abs(y) < .92))
    rail = cube.rails | (cube.corners & ~post)
    front = (z > .79) & (np.abs(x) < .89)
    # Two continuous paths, from the tip crossing down to either foot.
    guard = (z > .79) & (post | (rail & (y > 0)))
    blade = np.where(post, side*(2-y), x)
    boards = np.where(front | (z<-.82), x, z)
    ribbon = np.where(z<-.82, 2.9-np.abs(x), 1-z)
    return dict(boards=boards, ribbon=ribbon, hands=np.where(y>.916,1.,-1.).astype(np.float32),
                gloss=np.where(y>.92,1.,.53).astype(np.float32), score=Score(), hero=Hero("lead", 325, 1060), x=x, y=y, z=z,
                side=side, blade=blade, guard=guard, post=post, front=front,
                board=rail & (y < 0), ties=rail & ~front & (y > 0),
                outside=(np.abs(x)+np.abs(z)>1.85),
                step=0, clock=0., foot=9., slap=9., cut=9., hit=9., target=1,
                low=0., call=0, turn=0, start=0, pitch=.4)


def add(rgb, tone, value):
    i = np.flatnonzero(value > .012)
    if i.size:
        rgb[i] += tone * value[i, None].astype(np.float32)


def render(f, rgb):
    d, c = f.state, f.colour
    if f.discontinuity:
        d.update(foot=9., slap=9., hit=9., cut=9., start=0, turn=0, low=0.,
                 hero=Hero("lead", 325, 1060))
    h = d["hero"]
    s = d["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    for key in ("clock", "foot", "slap", "hit", "cut"):
        d[key] += b
    if s.drop:
        d.update(start=e.beats, turn=s.drops)
        if f.track and f.track.phrase:
            d["turn"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08)
    n = e.beats-d["start"]
    move = (n//32 + d["turn"]) % 3
    if e.kick or s.drop:
        d.update(foot=0., step=d["step"]+1)
    if e.snap or s.drop:
        d["slap"] = 0.
    if h.note or (h.on and abs(h.pitch-d["pitch"])>.21 and d["hit"]>.25):
        d.update(hit=0., pitch=h.pitch, call=d["call"]+1)
    if s.drop or f.pad["men"].pressed or (s.opened>=8 and e.snap and s.drive>.6 and d["cut"]>5 and n%8<2):
        d.update(cut=0., target=(-1 if (d["call"]+n//8)%2 else 1))
    strong = max(0., min(1., (10-s.since)/2))
    go = max(s.drive, strong)
    d["low"] += (e.rumble-d["low"])*(1-np.exp(-b/.105))
    low = float(d["low"])
    foot, slap, cut = d["foot"], d["slap"], d["cut"]
    hit = float(max(np.exp(-d["hit"]/.36), h.level*.7))
    x,y,z,side = d["x"], d["y"], d["z"], d["side"]
    t = d["clock"]
    attack = 1 if (d["step"]//(1+n//8%2)+n//16)%2 else -1
    both = f.pad["cross"].held or (d["turn"]==2 and cut<4)
    pass_by = max(0., 1-abs(cut-1.8)/1.15)
    # A low bow, a crouch on the stamp, then the two men exchange places.
    front = z>0
    chosen = side == attack
    duck = .10*np.sin(t*1.51+side) + .28*e.thump*chosen + .16*low
    if s.calm>4:
        duck += .22*(1+np.sin(t*.46))
    v = y+duck-f.knob["stance"]-.32*pass_by*side*d["target"]
    visor = (v>.48) & (v<.92) & (np.abs(v-.68)>.046)
    band = v*4+.42*low+side*.11
    plates = (v>-.53) & (v<.35) & (band-np.floor(band)<.35+.30*low)
    facing = np.where(front, 1.-.62*pass_by, .48*go*(n//8%2==1)*chosen+.83*pass_by+.47*strong)
    armour = d["post"]*facing
    add(rgb,c["lacquer"],armour*(plates|visor)*(.52+.33*low+.31*go))
    add(rgb,c["edge"],armour*(np.abs(v-.77)<.05)*(.65+.35*hit))
    add(rgb,c["edge"],armour*plates*d["outside"]*low*.53)
    # A foot slides out. The shock splits left and right along the boards.
    u = d["boards"]
    toe = attack*(.67-.47*min(1.,foot*2)+.18*np.sin(t*.8))
    if move==2:
        toe = -toe
    dist = np.abs(u-toe)
    weight = d["board"]*np.where(d["front"], 1., (.55*go+.17*strong)*((z>-.65) & (chosen | (strong>.5))))
    add(rgb,c["lacquer"],weight*(dist<.21+.26*low)*(.43+.4*go+.36*low))
    ring = np.clip((.31-np.abs(dist-foot*2.75))*12,0,1)
    add(rgb,c["cane"],weight*ring*max(0.,1-foot)*1.25)
    add(rgb,c["tie"],weight*(np.abs(u+toe)<.13+.14*low)*go*(.48+.44*low))
    # Helmet ties whip towards the back, then curl under the helmet.
    r = d["ribbon"]
    tip = .43+.36*low+.18*np.sin(t*2+side)+2.75*min(slap,1.)
    ribbon = np.clip(1-(tip-r)/(.45+.69*go),0,1)*(r<tip)
    add(rgb,c["tie"],d["ties"]*ribbon*max(0.,1.16-slap)*(.45+.74*go))
    add(rgb,c["tie"],d["post"]*front*(np.abs(v-.45)<.07)*(chosen | both)*(.6+.4*low))
    if strong:
        fold = (r+.55*cut*side)/1.05
        add(rgb,c["tie"],d["ties"]*strong*(fold-np.floor(fold)<.455)*.88)
    rgb *= s.light*(.23+.77*np.clip(s.togo/8,0,1))*(1-.22*hit)

    # Each note extends one shinai past the other's tip. A snap sends
    # the crossing skidding. The lead keeps its own space above the armour.
    skew = (-1 if d["call"]%2 else 1)*(.12+.47*d["pitch"])*hit
    mid = skew+.12*np.sin(t*1.7)+attack*.21*e.crack
    if both:
        mid = 0.
    edge = d["blade"]
    if cut<1.4:
        swing = min(1., cut/.96)
        if d["turn"]>=3:
            swing = 1-swing
        aim = np.abs(edge) if both else edge*d["target"]
        away = aim-2.84*swing
        slash = (away<.19)&(away>-.99)
        add(rgb,c["tie"],d["guard"]*(away<-1.)*(away>-1.56)*1.1)
        add(rgb,c["cane"],d["guard"]*slash*1.08)
        add(rgb,c["tip"],d["guard"]*(np.abs(away)<.19)*1.25)
    back = max(.12,min(1.,(cut-.8)*1.7))
    length = f.knob["reach"]*(.60+.24*go+.19*hit+.34*strong)
    if move==2 and n//8%2:
        length *= .78+.44*e.thump
    # Upper and lower rods belong to opposite players. Separate their
    # points in the wait, then scissor past one another at the attack.
    hand = -d["hands"] if n//16%2 else d["hands"]
    cross = .36 if both else -.25+.49*hit+.17*strong
    gap = np.abs(edge-mid)
    half = (edge-mid)*hand + cross
    show = (half>0) & (gap<length)
    if 1.4<cut<3.4:
        show = (gap<length) & (half<.12)
    on = d["guard"]*show*back*s.hero_light
    add(rgb,c["cane"],on*(.34+.39*hit+.24*go)*d["gloss"])
    add(rgb,c["tip"],on*(np.abs(half)<.09+.16*hit+.07*strong)*1.2)
    add(rgb,c["tie"],on*(gap>length-.105)*1.05)
    rgb *= min(1., .22+3*f.energy)
