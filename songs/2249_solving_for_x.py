"""Channel X cuts an X into the frame. Coral and blue blade tips straddle the
front posts, scissoring over the corners to the sound of the bass. Each high
call strikes a rivet and leaves a little X in the actual crossed corner wires.
The blades fold into one white upright for a beat, then spring past each other.
Next time the hinge changes hands, and finally a second pair cuts from behind."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "We love the X - Original Version", "artist": "Channel X", "bpm": 126.0, "seconds": 379}
SWATCHES = {"coral": "#ff4334", "ink": "#213bff", "glint": "#ffe6dc"}
KNOBS = {"opening": Knob(1., .32, 1.38), "blade": Knob(1., .48, 1.55)}
PADS = {"snip": Pad("fire","glint"), "cross": Pad("toggle","coral")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # A distance along each half of a square rim. Zero is halfway up a post.
    side = cube.rails & (np.abs(z)<np.abs(x))
    face = np.flatnonzero(~side)
    u = np.arctan2(y[face], np.abs(x[face])) * (4/np.pi)
    rails = np.flatnonzero(side)
    corner = np.flatnonzero(cube.corners)
    def pair(idx):
        return np.sign(x[idx]*y[idx])
    return dict(score=Score(), hero=Hero("lead",295,1060), face=face, u=u,
                hand=np.sign(x[face]), front=z[face]>0, cross=cube.diagonals[face],
                rails=rails, d=z[rails], pair=pair(rails), corner=corner,
                mark=pair(corner), near=z[corner]>0, lace=cube.diagonals[corner],
                clock=0., hit=9., clap=9., close=99., call=9., pitch=.5, sign=1,
                origin=0, bass=0., scars=np.zeros(2), angle=0., change=1,act=0)


def light(rgb, idx, col, mask):
    j = np.flatnonzero(mask>.012)
    rgb[idx[j]] += col * mask[j,None]


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",295,1060),hit=9.,clap=9.,close=99.,call=9.,
                 angle=0.,bass=0.,clock=0.,origin=0,change=1,act=0)
        v["scars"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(origin=e.beats,clock=0.,act=s.drops)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["act"] = max(1,sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                               for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.15*s.span))
        v["change"] = (-1)**(v["act"]-1)
    if s.drop or (f.pad["snip"].pressed and v["close"]>1.8):
        v.update(close=0.,change=-v["change"])
    else:
        v["close"] += b
    n = e.beats-v["origin"]
    phase, swap, swing = (n//32+v['act'])%4, n//8%2, n//16%2
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["call"] += b
    v["scars"] *= np.exp(-b/.68)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.24 and v["call"]>.28):
        v.update(call=0.,pitch=h.pitch,sign=-v["sign"])
        v["scars"][int(v["sign"]>0)] = 1.
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.125))
    low = v["bass"]
    burst = min(1.,max(0.,(12-s.since)/3))
    go = max(s.drive,burst)
    pull = min(1., max(0.,s.togo/8))
    v["clock"] += b*(.23+.77*go)*(0 if f.freeze else -1 if f.reverse else 1)
    t = v["clock"]
    k = v["hit"]
    a = v["close"]
    way = v["change"]*(-1 if f.pad["cross"].active else 1)
    # Each kick squeezes the pivot. The two ends have different leverage.
    beat = np.exp(-k/.31)
    rock = np.cos(t*np.pi/(8,4,2,4)[phase])
    aim = (.79 + .48*rock + .41*low - .39*beat)*f.knob["opening"]*pull
    v["angle"] += (aim-v["angle"])*(1-np.exp(-b/.14))
    gap = min(1.68,v["angle"])
    if a<3.5:
        gap = 0 if a<1 else (1-np.exp(-4*(a-1)))*(gap+.85*np.exp(-(a-1)*1.6))
    reach = min(1.72,gap)
    i,u,hand,front = v["face"],v["u"],v["hand"],v["front"]
    blade = u*hand*way
    if phase==2 or v['act']>=3:
        blade = np.where(front,blade,-blade)
    tilt = .31*np.sin(.79*t)*swing + (.24*e.crack*(1-2*swap) if phase!=0 else 0.)
    blade = blade - tilt*hand
    # During the clap an edge splits off each blade and races to its tip.
    width = (.127+.095*go+.05*low+.135*burst)*f.knob["blade"]
    show = np.where(front,1.,(.44*go+.24*burst)*(((hand==1-2*swap) & (np.abs(u)<.87)) | (burst>.5)))
    if not s.drops and s.opened<16:
        show *= np.where(front,1.,.12)
    shut = a<1
    for sign,ink in ((1,c["coral"]),(-1,c["ink"])):
        r = blade*sign-reach
        if shut:
            continue
        cut = np.clip((width-np.abs(r))*30,0,1)
        bevel = np.clip((.065-np.abs(r-width*.64))*40,0,1)
        metal = cut*(.53+.20*low+.31*burst+.16*beat)
        if phase==3 or (phase==1 and swing):
            metal *= np.where((np.abs(r)<.062),.05,1.)
        light(rgb,i,ink,metal*show)
        light(rgb,i,c["glint"],bevel*show*(.16+.26*beat+.37*burst))
        if v["clap"]<.8:
            split = np.abs(r-(1-2*swap)*(.22+v["clap"]*1.35))
            light(rgb,i,ink,(split<.135)*show*(1-v["clap"]/.8)*go)
    # Bass cuts a pair of long slots through the depth rails. Hats nick their edges.
    j,d = v["rails"],v["d"]
    along = d*v["pair"]*(1-2*swap)
    pos = .88-1.35*low
    if phase==1 or swing:
        along = np.abs(d)*2-1
    slot = np.abs(along-pos)
    power = go*(.64+.36*low)*(.48 if shut else 1.)
    light(rgb,j,c["ink"],(slot<.145+.105*low+.19*burst)*power)
    light(rgb,j,c["coral"],(np.abs(d-(.95-2.45*k))<.245)*power)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    light(rgb,j,c["glint"],(np.abs(slot-.32)<.075)*hat)
    # An X scar remains on the lacing after the blade has left it.
    j = v["corner"]
    scar = v["scars"][(v["mark"]>0).astype(int)]
    scar = np.maximum(scar,np.exp(-abs(reach-1)*6))
    light(rgb,j,c["coral"] if swap else c["ink"],v["lace"]*scar*np.where(v["near"],.87,.28*burst))
    rgb *= s.light*(.15+.85*pull)*(.87+.28*burst)
    if shut:
        # On the last return both uprights close, then open into opposite Xs.
        pole = front & ((hand==way) | (v["act"]>=3)) & (np.abs(u)<1.18)
        light(rgb,i,c["glint"],pole*1.05)
    else:
        # A pitch-addressed pair of rivets on the two visible blade ends.
        shine = max(.68*h.level,np.exp(-v["call"]/.55))
        r = np.abs(blade*v["sign"]-reach+.39-.66*v["pitch"])
        rivet = np.clip((.107+.08*shine-r)*32,0,1)*front
        light(rgb,i,c["glint"],rivet*(.26+.94*shine)*s.hero_light)
        light(rgb,j,c["glint"],scar*v["near"]*v["lace"]*.53*s.hero_light)
    rgb *= min(1.,.16+3*f.energy)
