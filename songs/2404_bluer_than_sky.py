"""Colours measured on a cyanometer. OLAN clicks an ivory pointer from
one sky sample to the next. The two jaws of a sliding gauge try to match
the sample. At the drop the card comes off its pin, folds down over the
crowd and spins, revealing a single impossible apricot sky. The next
release cuts the wheel in half and sends the halves in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Colours", "artist": "Mat Zo/OLAN", "bpm": 125.04, "seconds": 346}
SWATCHES = {"milk": "#eaffff", "noon": "#00c5ff", "deep": "#0033bf",
            "ink": "#041051", "apricot": "#ff6414", "peach": "#ffbf67"}
KNOBS = {"spin": Knob(1., .25, 2.), "cards": Knob(1., .6, 1.28)}
PADS = {"unpin": Pad("fire", "apricot"), "bisect": Pad("toggle", "noon")}


def dial(a, b):
    scale = np.maximum(abs(a), abs(b))
    x, y = a/scale, b/scale
    return np.where(y >= abs(x), x, np.where(x >= abs(y), 2-y,
                    np.where(-y >= abs(x), 4-x, 6+y))).astype(np.float32)*3


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = np.abs(x) > np.abs(z)
    rail = cube.rails | cube.corners
    # Six windows to each side, with zero on the common hinge.
    roof = np.flatnonzero(rail & (y>0))
    face = np.flatnonzero((cube.posts & (z>0)) | (rail & ~side & (z>0)) |
                          (cube.corners & (z>0)))
    edge = np.flatnonzero(rail & (y<0) & (z>.1))
    posts = np.flatnonzero(cube.posts & (z>0))
    return dict(score=Score(), hero=Hero("voice", 275, 1050), x=x,y=y,z=z,
                roof=roof, face=face, edge=edge, posts=posts, lace=cube.diagonals,
                up=dial(x[roof],z[roof]), down=dial(x[face],y[face]),
                outer=abs(y)>.91, floor=np.where(side,z,x)[edge],
                clock=0., origin=0, turn=0., index=0, pitch=.45, note=9.,
                kick=9., snap=9., arm=0., fold=0., spin=99., sign=1, pair=False)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",275,1050), spin=99., note=9., kick=9.,
                 snap=9., fold=0., origin=0, turn=0., pair=False, arm=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    for a in ("kick","snap","note","spin"):
        v[a] += b
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap:
        v["snap"] = 0.
        v["sign"] *= -1
    if s.drop or f.pad["unpin"].pressed:
        v.update(spin=0., origin=e.beats, turn=0., pair=s.drops%2==0)
    n = e.beats-v["origin"]
    echo, reverse = n//8%2, n//16%2
    act = s.scene%3
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.19 and v["note"]>.32):
        # A repeated syllable still advances the escapement by one tooth.
        pick = min(2, max(-2, round((h.pitch-.45)*5)))
        if pick == v["index"]:
            pick += 1 if pick < 2 else -1
        v.update(index=pick, pitch=h.pitch, note=0.)
    v["arm"] += (v["index"]-v["arm"])*(1-np.exp(-b/.075))
    t = v["clock"] = v["clock"]+b
    age = v["spin"]
    free = min(1.,max(0.,(10-age)/2))
    live = max(free,s.drive)
    fold = max(free, min(1.,max(0.,(s.storm-.52)*2.5))*(1 if act!=2 else .36))
    v["fold"] += (fold-v["fold"])*(1-np.exp(-b/(.19 if fold>v["fold"] else 1.6)))
    fold = v["fold"]
    split = (v["pair"] ^ bool(reverse) ^ f.pad["bisect"].active)
    voice = max(h.level, np.exp(-v["note"]/.42))
    build = min(1.,max(0.,s.togo/8))
    kick, snap = v["kick"], v["snap"]
    push = np.exp(-kick/.28)
    depth = e.rumble
    pace = (9*np.exp(-age/1.8)+fold*(1.2+1.8*depth+2.6*push))
    v["turn"] += b*pace*f.knob["spin"]*(-1 if f.reverse ^ bool(echo) else 1)
    # On the reverse of the instrument the same samples fan out towards
    # both ends. Their centre is a black slot which opens on each kick.
    i = v["edge"]
    u = v["floor"]
    slot = abs(u)-(.07+.54*push)
    cuts = (slot>.0) & (slot<.13+.33*depth)
    back = np.where(v["z"][i]>.62,1.,.18)
    rgb[i] += c["deep"]*(cuts*back*(.42+.52*live)*(1-.65*fold))[:,None]
    rim = (abs(slot)<.093)*back*(1-.62*fold)*(.28+.68*live)
    rgb[i] += c["noon"]*rim[:,None]
    # Gauge jaws ride on the two front posts. The snare springs them
    # apart, the sampled pitch sets how far they close again.
    i = v["posts"]
    y, x, z = v["y"][i],v["x"][i],v["z"][i]
    gap = .13+.29*v["pitch"]+.31*np.exp(-snap/.42)
    bias = .15*np.sin(t*.52)+.15*(depth-.5)
    d = abs(y-bias*(np.sign(x) if echo else 1))-gap
    front = 1.
    weight = (.44+.48*live)*front*(1-.93*fold)
    rgb[i] += c["noon"]*((abs(d)<.10)*weight)[:,None]
    rgb[i] += c["deep"]*((d>.12)*(d<.28+.12*depth)*weight)[:,None]
    if snap < .85:
        clack = abs(y-v["sign"]*np.sign(x)*(.76-1.9*snap))<.17
        rgb[i] += c["milk"]*(clack*front*live*(1-snap)*.78)[:,None]
    # Print the colour card on the roof, then tip the far three sides
    # forward. The two surfaces share the front hinge throughout.
    scale = np.stack([c["ink"],c["deep"],c["noon"],c["milk"]])
    blue = 3-abs((np.arange(24)+15)%24-12)*.25
    lo = np.minimum(2,blue.astype(int))
    palette = scale[lo]+(scale[lo+1]-scale[lo])*(blue-lo).astype(np.float32)[:,None]
    for down in (False,True):
        level = fold if down else 1-fold
        if level < .06:
            continue
        i = v["face"] if down else v["roof"]
        u = v["down"] if down else v["up"]
        side = (u+12)%24-12
        offset = v["turn"]
        if split and down:
            offset = offset*np.sign(side)
        # In the calm the ring ticks a fraction of a window under the pointer.
        a = u-offset-.22*v["arm"]*(1-fold)
        j = np.rint(a)
        dist = abs(a-j)
        width = (.216+.048*depth+.072*free)*f.knob["cards"]
        card = np.clip((width-dist)*16+.5,0,1)
        col = palette[j.astype(int)%24]
        if down:
            # An oversize patch escapes the grid and covers two divisions.
            gap = abs((a+6)%12-6) if split else abs((a+12)%24-12)
            warm = gap < .80
            rgb[i[warm]] *= .07
            card[warm] = 1.
            col[warm] = c["apricot"]*1.32
            col[gap < .17] = c["peach"]
        else:
            level = level*np.where(abs(side)<3.1, 1., .13+.10*live)
        rgb[i] += col*(card*level*(.44+.32*live+.46*free))[:,None]
    # Offbeat glints on the corner pins, alternating diagonally.
    i = v["roof"]
    hat = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*5)
    glint = v["lace"][i] & ((v["x"][i]*v["z"][i]>0) == bool(n%2))
    rgb[i] += c["milk"]*(glint*hat*.55)[:,None]
    rgb *= s.light*(.22+.78*build)*(1-.18*voice)
    # Pointer straddles the selected sample. Its thin end touches the
    # inner chord, its broad base cuts a clean gap in the outer chord.
    i = v["roof"]
    d = abs(v["up"]-v["arm"])
    base = v["outer"][i]
    cut = d < np.where(base,.71,.55)
    rgb[i[cut]] *= .07
    pointer = d < np.where(base,.37+.13*voice,.135)
    tone = c["milk"]
    rgb[i] += c["peach"]*((d<.54)*base*.68*voice*s.hero_light)[:,None]
    rgb[i] += tone*(pointer*(.66+.59*voice)*s.hero_light)[:,None]
    rgb *= min(1., .18+3.1*f.energy)
