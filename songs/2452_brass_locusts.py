"""Prophet's plague. A lime hopper skips along the sill, catches its twin and
turns to brass. They double on contact until the floor is milling with striped
locusts. Each high note jumps one up the front frame and unfolds its ivory wings.
The kick launches them from the roots and the snare shakes chaff out of the crop.
At the drop the whole brood takes flight in a single bank, chewing the stalks
down to ash. On the return two opposing swarms cut a pair of scissors."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Prophet (Culprate Remix)", "artist": "Pretty Lights", "bpm": 125.0, "seconds": 284}
SWATCHES = {"leaf": "#65ed14", "brass": "#ffac09", "husk": "#bf4b03",
            "wing": "#fff6ba", "ash": "#9babb1"}
KNOBS = {"brood": Knob(1, .5, 1.55), "bank": Knob(1, .1, 1.8)}
PADS = {"hatch": Pad("fire", "leaf"), "migrate": Pad("hold", "brass")}


def rim(x, z):
    m = np.maximum(np.abs(x), np.abs(z)) + .0001
    a, b = x/m, z/m
    return np.where(b >= abs(a), a, np.where(a >= abs(b), 2-b,
                    np.where(b <= -abs(a), 4-a, 6+b))).astype('f')


def setup(cube):
    p = Place(cube)
    x, y, z = (cube.xyz.astype('f')/1.3).T
    front = np.flatnonzero(z > .76)
    rails = np.flatnonzero(~cube.posts)
    stems = np.flatnonzero(cube.posts)
    return dict(hero=Hero("lead", 320, 910), score=Score(), x=x, y=y, z=z,
                rails=rails, stems=stems, front=front, ring=rim(x,z)[rails],
                arch=rim(y,-x)[front], lane=p.lane.astype('f'), grain=p.grain,
                t=0., dash=0., step=0., note=9., side=1, pitch=.5,
                kick=9., clap=9., bass=0., born=0, bite=0., start=0, hatch=9., flight=0)


def ink(rgb, i, colour, shape):
    j = np.flatnonzero(shape > .008)
    if j.size:
        rgb[i[j]] += shape[j,None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,910), kick=9., clap=9., note=9., born=0,
                 bite=0., hatch=9., start=0, dash=0., step=0., flight=0, bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, flight=s.drops, bite=0.)
        if f.track and f.track.phrase:
            v["flight"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.15)
    n = e.beats-v["start"]
    flip, act = (-1 if n//8%2 else 1), s.scene%4
    rise = min(1., max(0., (10-s.since)/2))
    fly = max(rise, float(f.pad["migrate"].held), s.storm if s.drops and s.storm>.59 else 0.)
    split = v["flight"]%2 == 0 and v["flight"]>0
    go = max(s.drive, rise)
    v["t"] += dt*(.35+.65*go)
    t = v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["hatch"] = 0. if f.pad["hatch"].pressed else v["hatch"]+dt
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-dt/.14))
    bass, k, clap = v["bass"], v["kick"], v["clap"]
    if e.kick or h.note:
        v["born"] += 1
        v["step"] += (.34+.26*bass)*flip
    v["dash"] += (v["step"]-v["dash"])*(1-np.exp(-dt/.095))
    v["bite"] = min(1., v["bite"]+dt*.7) if fly else max(0.,v["bite"]-dt*.08)

    # Pairs meet head to head on the front sill. Each generation halves
    # their spacing. The roof catches them as the swarm clears the posts.
    i = v["rails"]
    u, y, z = v["ring"], v["y"][i], v["z"][i]
    brood = min(4, v["born"]//9 + int(s.drops>0)*3)
    count = (1, 2, 4, 8, 12)[brood]
    if v["hatch"]<4 or fly:
        count = 12
    stride = 8/count
    offset = v["dash"]*.42 + t*.16
    if count < 4:
        offset = .72*np.cos(t*1.3)
    q = (u-offset+stride/2)%stride-stride/2
    other = (u+offset+stride/2)%stride-stride/2
    d = np.minimum(abs(q),abs(other)) if count<8 else abs(q)
    size = (.131+.029*bass+.043*e.thump)*f.knob["brood"]
    bug = (d<size)*((d<.058) | (d>.105))
    gold = min(1., max(0., (v["born"]-7)/12))
    coat = c["leaf"]*(1-gold)+c["brass"]*gold
    floor = (y<0)*(.46+.27*go+.15*e.thump)*(1-.96*fly)
    roof = (y>0)*fly*min(1.,s.since*.85)*(.56+.39*bass)
    ink(rgb,i,coat,bug*(floor+roof)*np.where(z>.62,.89,np.where(z>-.48,.42,.076)))
    ink(rgb,i,c["wing"],(d<.038)*(floor+roof)*(.32+e.air)*(z>-.55))
    # A snare strips a pair of husks off the front lintel, then down the sides.
    scatter = abs((u+4)%8-4)-min(3.6,3.7*clap)
    chaff = (abs(scatter)<.34)*(y>0)*(v["grain"][i]>.23)
    ink(rgb,i,c["wing"],chaff*max(0.,1-clap)*(.29+.34*go))
    ink(rgb,i,c["husk"],(y>0)*(abs(scatter+.52)<.19)*max(0.,1-clap)*.55)
    if v["hatch"]<2:
        ink(rgb,i,c["leaf"],(abs(abs((u+4)%8-4)-2*v["hatch"])<.34)*(y<0)*.9)

    # Living stalks flex independently on the bass. The kick kicks off a
    # jumping pair, landing at the same height again after one beat.
    i = v["stems"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    front = z>0
    lane = v["lane"][i]
    depth = np.where(front,1.,.27)
    height = -.56 + .93*bass + .28*np.sin(1.5*t+x*flip+z*2)
    leaf = (y<height)*((lane<.25) | (np.sin(12*y+3*x+t)>.51))
    ink(rgb,i,c["leaf"],leaf*depth*(.32+.39*go)*(1-v["bite"]))
    ink(rgb,i,c["ash"],(lane<.31)*(y<height+.28)*depth*v["bite"]*.34)
    hop = - .82 + 6.4*min(k,1)*(1-min(k,1))
    gap = abs(y-hop) if not n//16%2 else abs(y-hop*np.sign(x))
    ink(rgb,i,c["brass"],(gap<.205+.071*bass)*(gap>.065)*depth*max(0.,1.5-k*1.5)*(.21+.48*go))
    fray = abs(y-.86+clap*2.3)
    ink(rgb,i,c["wing"],(fray<.165)*(lane>.24)*depth*max(0.,1.15-clap)*go*.62)

    # A single sheet peels up, banks, folds and dives through the crop.
    # The bass opens the wings. The second flight crosses the first.
    if fly:
        a = s.since
        bank = f.knob["bank"]*(.52+.16*e.crack)*np.sin(t*1.35)
        mid = -.88+1.48*min(1.,a/1.65) if a<1.65 else .60*np.cos((a-1.65)*(.88 if act!=2 else 1.6))
        if act == 1:
            mid, bank = bank*.65, .49*flip
        if act == 3:
            bank = .64*np.cos(t*.78)
        dy = y-mid-bank*x*.73-.18*z
        dist = np.minimum(abs(dy),abs(y+mid+bank*x*.73-.18*z)) if split else abs(dy)
        width = (.27+.14*bass+.10*rise)*(.65 if split else 1.)
        feather = np.sin(30*dy+lane*4-t*12) > -.48
        ink(rgb,i,c["brass"],(dist<width)*feather*depth*fly)
        ink(rgb,i,c["wing"],(abs(dist-width)<.076)*depth*fly*(.48+.32*e.air))
        ink(rgb,i,c["husk"],(dist<width)*~feather*depth*fly*.58)
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))

    # Distinct black waist, bright head and two opening wings on each note.
    v["note"] += dt
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.19 and v["note"]>.28) or s.drop:
        v.update(side=-v["side"], note=0., pitch=h.pitch)
    i = v["front"]
    u, age = v["arch"], v["note"]
    pos = (v["pitch"]-.5)*1.36+.48*np.sin(min(1.,age)*np.pi)
    off = abs((u-pos+(4 if v["side"]<0 else 0)+4)%8-4)
    power = max(h.level, np.exp(-age/.54))
    spread = .32+.38*power+.07*np.sin(3*t)
    mask = off<spread+.12
    rgb[i[mask]] *= .035
    ink(rgb,i,c["brass"] if gold else c["leaf"],(off<.25)*(.57+.32*power)*s.hero_light)
    ink(rgb,i,c["wing"],((off<.10)|((off>.34)&(off<spread)))*(.42+.55*power)*s.hero_light)
    rgb *= min(1.,.2+f.energy*3.4)
