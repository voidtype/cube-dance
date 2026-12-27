"""Slag tipped at night. Black iron pots travel across the skyline, red at the lips.
Each sung attack tips one. A white nose of molten iron accelerates down a front
post and runs towards the centre of the bank. In the lull just the rims and a
cooling crust show. At the drop the whole train turns over against salmon clouds.
The second train pours in relays, its froth leaping back up through the falls."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Of The Night - Kove Remix", "artist": "Bastille, Kove", "bpm": 125.0, "seconds": 375}
SWATCHES = {"iron": "#c50b03", "slag": "#ff4903", "hot": "#ffe791", "cloud": "#ff6072"}
KNOBS = {"pour": Knob(1., .5, 1.7), "freight": Knob(1., .25, 2.)}
PADS = {"tip": Pad("fire", "hot"), "backdraft": Pad("hold", "cloud")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # A length of 1 down to the foot of a slope, then half a length to the lake.
    along = np.abs(x)<np.abs(z)
    foot = (cube.rails | cube.corners) & (y<0)
    roof = np.flatnonzero((cube.rails | cube.corners) & (y>0))
    bank = np.flatnonzero(cube.posts | (foot & (z>0) & ((along & ~cube.corners) | cube.diagonals)))
    run = np.where(cube.posts, (1-y)*.5, 1+(1-np.where(along,abs(x),abs(z)))*.5)
    side = ((x>0).astype(int) + 2*(z<0))
    return dict(hero=Hero("voice",385,1000), score=Score(), roof=roof, bank=bank,
                sky=np.where(along,x,z)[roof], lip=(y[roof]>.91), front=(z[roof]>.72),
                horizon=along[roof] & (~cube.corners[roof] | cube.diagonals[roof]),
                shade=np.where(z[roof]<-.72,.42,1.).astype('f'),
                side=side[bank], dist=run[bank], lane=g.lane[bank].astype('f'),
                grit=g.grain[bank], channel=(cube.posts | (along & ~cube.corners) | cube.diagonals)[bank], post=cube.posts[bank],
                trains=0., time=0., slugs=[], tap=0, pitch=.4, clank=9., kick=9.,
                bass=0., flare=9., start=0, drop=0)


def paint(layer,colour,amount):
    for channel in range(3):
        layer[:,channel] += amount*colour[channel]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(slugs=[], clank=9., kick=9., flare=9., start=0, drop=0, bass=0.,
                 hero=Hero("voice",385,1000))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,trains=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    relay = v["drop"] in (2,4) or f.pad["backdraft"].held
    act = (s.scene + int(relay))%3
    spill = max(0.,min(1.,10-s.since))
    go = max(s.drive,spill)
    v["time"] += b
    t = v["time"]
    v["clank"] = 0. if e.snap else v["clank"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    bass,k,snap = v["bass"],v["kick"],v["clank"]
    v["flare"] += b
    v["trains"] += b*f.knob["freight"]*(.08+.22*go+.26*e.thump)*(-1 if n//16%2 else 1)
    if h.note or f.pad["tip"].pressed or s.drop:
        v["tap"] ^= 1
        v["pitch"],v["flare"] = h.pitch,0.
        v["slugs"] = v["slugs"][-5:] + [[0.,v["tap"],h.pitch,s.drop or f.pad["tip"].pressed]]
    # The rims roll on the high chords. Every other beat of a pair the
    # opening rotates down to the low chords. Against fire the pot is black.
    i = v["roof"]
    layer = np.zeros((len(i),3),np.float32)
    x = v["sky"]
    u = (x*2.4 + v["trains"])%1
    rim = np.abs(u-.5)
    lip = (v["lip"] ^ ((u<.5) & (n//8%2==1)))
    cloud = .5+.5*np.sin(5*x+.8*t+.5*np.sin(8*x-1.2*t))
    clang = np.maximum(0.,1-np.abs(abs(x)-min(1.,1.8*snap)) * 3.1)*max(0.,1-snap)
    mask = (rim<.115) | ((rim<.205)&lip)
    paint(layer,c["iron"],mask*v["horizon"]*v["shade"]*(.5+.4*go))
    paint(layer,c["cloud"],(~mask)*v["shade"]*(.52*cloud*go+.85*clang+.64*spill)*(rim>.37)*(v["front"] | (spill>.5) | (snap<.38)))
    paint(layer,c["slag"],(rim<.08)*lip*v["horizon"]*(.45+.35*e.air)*v["shade"])
    # Black silhouettes separate the upper edge of the curtain into pots.
    if spill:
        layer[mask & ~lip] *= 1-.97*spill
    star = np.abs(x-1.45*(v["pitch"]-.5))<.23
    paint(layer,c["hot"],star*v["front"]*lip*max(h.level,np.exp(-v["flare"]/.37)))

    rgb[i] = layer
    i,d,side,lane = v["bank"],v["dist"],v["side"],v["lane"]
    layer = np.zeros((len(i),3),np.float32)
    front = side<2
    stream = v["channel"] & front
    splash = stream | (v["post"] & (lane<.62) & (spill>.3))
    width = f.knob["pour"]
    # The low end breaks open a bed of crust. A kick ejects a broken
    # sheet of hot clinker which falls back onto the heap under gravity.
    crust = np.sin(23*d+7*lane+2*np.sin(9*d-.56*t)+.8*t)
    bed = (d>1.20-.27*bass*go) & (crust<-.06+.28*bass)
    paint(layer,c["iron"],bed*stream*(.46+.56*bass))
    if k<.95:
        high = 1.08-(.44+.32*lane)*4*k*(.94-k)
        gap = abs(d-high)
        paint(layer,c["slag"],(gap<.145)*(.35+.65*go)*splash)
        paint(layer,c["hot"],(gap<.055)*splash*(v["grit"]<.48)*go*.8)
    # Feed the falling ribbons unevenly. The fronts join on the first
    # downbeat. Later the two sluices trade places every two kicks.
    fall = np.sqrt(np.maximum(0.,d)) + .23*lane
    offset = (side%2)*(.46 if relay or n//8%2 else .09)
    cut = (1.47*fall-t*(.61 if act==1 else .88)+offset)%1
    wide = .14+.18*bass+.11*e.thump+.27*spill
    sheet = (cut<wide*width) & (splash | (v["post"] & (side%2==n//2%2)&(act==2)))
    heat = go*(.6+.37*spill)*np.where(front,1.,.62)
    paint(layer,c["slag"],sheet*heat)
    paint(layer,c["hot"],(cut<.095)*sheet*heat*.62)
    if spill:
        # The train empties onto its two outside banks, then pulls apart.
        edge = abs(d-(.14+.74*(.5-.5*np.cos(s.since*np.pi))))
        paint(layer,c["cloud"],(edge<.29)*spill*(~front)*.84)
        paint(layer,c["slag"],(edge<.26)*spill*front)
    if relay:
        spray = ((d+.88*t+lane*.24)%1 < .18) & (v["grit"]<.78)
        paint(layer,c["cloud"],spray*splash*go*.78)
    if snap<.76:
        spray = (abs(d-(1.38-1.86*snap))<.22)&(v["grit"]<.62)
        paint(layer,c["cloud"],spray*(stream | (v["post"] & (side%2==n%2)))*(1-snap)*(.34+.6*go))
    dim = s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    rgb *= dim
    layer *= dim
    # Each vowel has its own leading edge, with an orange wake behind it.
    for slug in v["slugs"]:
        age,j,pitch,both = slug
        slug[0] += b
        lead = .08+1.05*age*age if age<1 else 1.13+1.65*(age-1)
        gap = lead-d-.11*lane
        tongue = np.clip(1-gap/((.34+.36*pitch)*width),0,1)*(gap>-.06)
        tongue *= stream if both else stream & (side==j)
        paint(layer,c["hot"],tongue**2*s.hero_light)
        paint(layer,c["slag"],tongue*(1-tongue)*3*s.hero_light)
    v["slugs"] = [q for q in v["slugs"] if q[0]<2.3]
    rgb[i] = layer
    rgb *= min(1.,.12+3.5*f.energy)
