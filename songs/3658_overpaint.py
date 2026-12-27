"""Two paper figures in front of a cubist mural. The plucks paint a new
facet up one body and cut the other free, leaving two eyes in the paint.
The kick tears the paper at their feet, bass opens the cuts and claps split
the lintel. At the drop the wall hinges forward and the unpainted figure
steps along the floor. On the return it folds sideways between them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Somebody That I Used To Know", "artist": "Kevin McKay, James Cole, Darcey, Simon Ellis",
        "bpm": 129.0, "seconds": 232}
SWATCHES = {"clay": "#ff3917", "sage": "#1ad882", "plum": "#802169",
            "chalk": "#ffe4b3", "paper": "#ffc999"}
KNOBS = {"facets": Knob(1.,.55,1.65), "peel": Knob(1.,.25,1.6)}
PADS = {"swap": Pad("toggle","sage"), "tear": Pad("fire","chalk")}


def setup(cube):
    x,y,z = cube.xyz01.T
    # A single drawing projected onto both planes. Matching seams on
    # front and rear uprights make a painted figure disappear into it.
    wall = cube.posts | (cube.corners & (y<.87))
    i = np.flatnonzero(wall)
    front = z[i]>.5
    lean = (np.abs(x[i]-.5)-.44) * np.sign(x[i]-.5)
    head = np.flatnonzero(cube.corners & (y>.87) & (z>.5))
    eyes = cube.diagonals[head] & (z[head]>.98) & (np.abs(y[head]-.953)<.014)
    rail = cube.rails
    coords = np.where(np.abs(x-.5)<np.abs(z-.5),x,z)
    return dict(hero=Hero("lead",310,820), score=Score(), body=i,
                height=y[i], right=x[i]>.5, front=front, lean=lean,
                heads=head, eyes=eyes, outline=~cube.diagonals[head] & (z[head]>.97),
                top=np.flatnonzero(rail & (y>.5)), foot=np.flatnonzero(rail & (y<.5)),
                along=coords, cross=np.abs(x-.5)<np.abs(z-.5), z=z, x=x, hatch=cube.diagonals[head] & (z[head]>.985),
                work=0, seam=.04, age=9., pitch=.5, time=0., beat=0,
                bass=0., kick=9., snap=9., tear=99., flip=0, origin=0)


def colour_in(rgb, i, colour, value):
    j = np.flatnonzero(value>.005)
    rgb[i[j]] += colour*value[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,820), work=0, seam=.04, age=9., pitch=.5,
                 beat=0, bass=0., kick=9., snap=9., tear=99., flip=0, origin=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["beat"] = 0. if e.beat else v["beat"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.12))
    v["age"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["age"]>.32):
        v.update(age=0., work=(v["work"]+1)%16, pitch=h.pitch)
    if s.drop or f.pad["tear"].pressed:
        v.update(tear=0., flip=1-v["flip"], origin=e.beats, work=8)
    else:
        v["tear"] += dt
    n, t = e.beats-v["origin"], v["time"]
    a, b = v["tear"], v["bass"]
    side = bool(v["flip"] ^ f.pad["swap"].active ^ (n//16%2))
    act = (s.scene+v["flip"]*2)%4
    wide = min(1.,max(0.,10-a))
    drive = max(wide,s.drive)
    attack = np.exp(-v["age"]/.43)
    # Take eight cuts to fill, then give exactly those pieces away.
    target = .085+.79*(1-abs(v["work"]/8-1))
    if s.togo<8:
        target = max(target, .95-.095*s.togo)
    v["seam"] += (target-v["seam"])*(1-np.exp(-dt/.125))
    i, y, right = v["body"], v["height"], v["right"]
    actor = right==side
    front, u = v["front"], v["lean"]
    phase = .048*np.sin(t*.51) + (.08 if n//8%2 else 0.)
    slant = u*(1 if act in (0,3) else -1)
    hinge = 0.
    if a<8:
        # Accordion fold. Alternate columns turn a half-beat apart.
        turn = np.clip((a-.5*actor)/1.65,0,1)
        hinge = np.sin(turn*np.pi)*(.62 if v["flip"] else np.where(right,.72,-.72))
    stripe = (y+phase+hinge+slant*.83)*f.knob["facets"]*(4 if act<2 else 5)
    facet = np.floor(stripe).astype(int)
    fwd = stripe-facet
    offset = np.where(actor, v["seam"], 1-v["seam"])
    edge = y+slant*.62-offset
    paper = (edge>0) & front & (a>1.3)
    brush = np.abs(edge)<.049+.048*attack
    # Bass opens black grout between the pieces. A cut in the canvas
    # shows the rear drawing at exactly the same height.
    shade = (facet+right+act)%3
    gap = .33+.19*b
    panel = (fwd>gap) & (fwd<.89)
    rear = (~front) & (fwd<.18) & (facet%2==0) & (drive>.63) & actor
    amount = (panel & front & ~paper)*(.53+.32*drive+.26*wide) + rear*(.25+.27*drive)
    for j, ink in enumerate(("clay","sage","plum")):
        colour_in(rgb,i,c[ink],amount*(shade==j))
    # Cream cutouts, narrow at the neck and ankle. One detaches.
    shape = (y>.09) & (y<.86) & ((u<0) | ((y>.36)&(y<.65)) | (y<.20))
    colour_in(rgb,i,c["paper"],paper*shape*(.51+.3*h.level+.15*drive))
    colour_in(rgb,i,c["chalk"],paper*shape*(u<0)*(.27+.42*attack))
    if a<8:
        crease = np.abs((y+hinge+slant)%1-.5)
        colour_in(rgb,i,c["sage"],(crease<.14)*front*(.72+.24*e.thump))
        colour_in(rgb,i,c["clay"],(crease<.09)*~front*.52)
    # Each kick tears upwards from the feet. The missing triangle shows
    # the peel of pale paper along its very edge.
    k, snap = v["kick"], v["snap"]
    lift = .07+min(1.,k*1.53)*(.42+.39*drive)*f.knob["peel"]
    split = lift-y-.97*slant-.12*(right!=bool(n%2))
    if k<.70:
        rgb[i[(split>0)&(split<.16)&front]] *= .10
        colour_in(rgb,i,c["clay"],(split>-.10)*(split<0)*front*(.4+.7*drive))
    # Ceiling fragments slide apart on the clap. Between them the hats
    # leave a pale notch in every other tile.
    j = v["top"]
    along = v["along"][j]
    near = (v["z"][j]>.7) & v["cross"][j]
    r = np.abs(along-.5)
    tile = (along*(5+n//8%2)+phase*3)%1
    base = (tile<.35)*near*(r<.16+.18*b) & (drive>.42)
    colour_in(rgb,j,c["plum"],base*(.32+.57*drive))
    colour_in(rgb,j,c["sage"],(tile>.84)*near*min(1.,2.*e.air))
    blade = np.abs(r-min(.52,.06+snap*.79))
    colour_in(rgb,j,c["sage" if side else "clay"],(blade<.104)*(.52+.61*drive)
              *max(0.,1-snap)*near)
    # She walks off the painting. Each footprint leaves a shorter one
    # behind it, the lower edge of the wall splitting where they meet.
    j = v["foot"]
    along = v["along"][j]
    near = (v["z"][j]>.65) & v["cross"][j]
    walk = ((n+min(v["beat"]*2,1.))%8)/8
    step = .13+.74*abs(2*walk-1)
    if side:
        step = 1-step
    trail = (along-step)*np.where(walk<.5,1.,-1.)*(1-2*int(side))
    colour_in(rgb,j,c["clay"],(np.abs(trail)<.055+.175*b)*near*(.47+.6*drive))
    colour_in(rgb,j,c["chalk"],(trail>-.09)*(trail<.07)*near*(.32+.72*wide+.3*e.thump))
    wing = (~v["cross"][j]) & ((v["x"][j]>.5)==side)
    colour_in(rgb,j,c["sage"],wing*(np.abs(along-step)<.16)*wide)
    if wide:
        # The canvas pivots onto the footlights. The two halves open
        # from the centre and the freed figure crosses the seam.
        cut = abs((a%4)-2)*.18
        colour_in(rgb,j,c["sage"],near*(np.abs(along-.5)>cut)*wide*.89)
        arm = v["top"]
        over = (v["z"][arm]>.65) & v["cross"][arm]
        colour_in(rgb,arm,c["clay"],over*(np.abs(v["along"][arm]-.5)<.45-cut)*wide)
    rgb *= s.light*(.20+.8*np.clip(s.togo/8,0,1))
    # The fresh brush edge and the two pairs of eyes stay above the paint.
    colour_in(rgb,i,c["chalk"],brush*front*(.46+.7*attack+.26*wide)*s.hero_light)
    j = v["heads"]
    look = (v["x"][j]>.5)==side
    frame = np.where(look,v["seam"],1-v["seam"])
    colour_in(rgb,j,c["paper"],v["outline"]*(.86-.82*frame)*s.hero_light)
    colour_in(rgb,j,c["sage"],v["hatch"]*wide*look*.96*s.hero_light)
    blink = (v["age"]>.15) | (look==(v["pitch"]>.48))
    colour_in(rgb,j,c["chalk"],v["eyes"]*blink*1.25*s.hero_light)
    rgb *= min(1.,.24+f.energy*3)
