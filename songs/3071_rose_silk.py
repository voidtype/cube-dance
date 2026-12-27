"""Snow Angels. Two ski tracks fork at the crown, curve down the front posts and
meet under the DJ. The blue shadows check their descent as a peach flare goes up.
Each clear note catches a hood in moonlight. At the drop the skiers throw their
cloaks wide, rose inside, and on the return two files weave past one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Snow Angels", "artist": "London Elektricity", "bpm": 173.0, "seconds": 287}
SWATCHES = {"shade": "#1244ff", "ice": "#60bbff", "moon": "#e1f8ff",
            "silk": "#ff205c", "flare": "#ff995c"}
KNOBS = {"carve": Knob(1, .35, 1.8), "cloak": Knob(1, .4, 1.55)}
PADS = {"flare": Pad("fire", "flare"), "unfurl": Pad("hold", "silk")}


def setup(cube):
    # A half-perimeter measured in edges, running from the crown to the valley.
    x,y,z = (cube.xyz / 1.3).T.astype(np.float32)
    post = cube.posts | cube.corners
    cross = np.abs(x) < np.abs(z)
    rail = np.where(cross, x, z)
    d = np.where(post, 1-.5*y, np.where(y>0, .5*abs(rail), 2-.5*abs(rail)))
    front = (post | cross) & (z>0)
    rods = (np.abs(cube.xyz)>1.25).sum(axis=1)
    return dict(hero=Hero("lead",350,1140), score=Score(), d=d, side=np.sign(x),
                front=front, flank=~post & ~cross, outer=rods>0,
                tracks=(rods==2) | cube.diagonals, fleck=cube.rng.random(cube.n).astype(np.float32),
                t=0., run=0., kick=4., spray=4., call=4., hand=1, flare=12., start=0, drop=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",350,1140), t=0., run=0., kick=4., spray=4.,
                 call=4., hand=1, flare=12., start=0, drop=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(run=.63, start=e.beats, flare=12., drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed+.12)
    n = e.beats-v["start"]
    act = (n//32)%4
    swap = 1-2*(n//8%2)
    pair = v["drop"]%2==0 and v["drop"]>0
    v["t"] += b
    v["flare"] = 0. if f.pad["flare"].pressed else v["flare"]+b
    v["call"] += b
    if h.note or s.drop:
        v.update(call=0.,hand=-v["hand"])
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["spray"] = 0. if e.snap else v["spray"]+b
    launch = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,launch)
    flying = max(launch,s.storm if s.drops else 0.,float(f.pad["unfurl"].held))
    signal = min(v["flare"],16-s.togo if .1<s.togo<=16 else 20.)
    flare = max(0.,min(1.,signal, (16-signal)/4))
    # Turns start out staggered. A kick digs in both skis and carries the
    # following skier through the bend. The returning file carves in opposition.
    v["run"] += b*(.047+.129*go+.24*e.thump*go)*f.knob["carve"]*(1-.96*flare)
    d,side,front = v["d"],v["side"],v["front"]
    t = v["t"]
    swing = .19*np.sin(np.pi*v["run"]*(2 if act==2 else 1))
    slope = d + side*(swing*(.38 if act==1 else 1)+.048*swap)
    slope += (~front)*(.28+.27*v["flank"]+.14*np.sin(1.4*t))
    answer = ((side==swap) ^ v['flank']) & v['outer']
    weight = np.where(front,1.,answer*(.22+.35*go)).astype(np.float32)
    weight *= np.where((side==swap) | (n//16%2==1),1.,.74)
    length = (.095+.125*e.rumble+.062*go)*(1-.64*flare)
    period = 1. if not pair or flying<.5 else .82
    behind = (v["run"]-slope+period*.26)%period-period*.26
    if pair and flying>.5:
        behind = np.where(side>0,behind,(v["run"]+slope+.26*period)%period-.26*period)
    shade = np.clip(1-np.abs(behind-length*.4)/(length*.62),0,1)
    tracks = v["tracks"]*(behind>length*.63)*(behind<.39*period)*front
    shadow = (.32+.58*go)*np.minimum(1,shade*2.4)
    lining = np.clip((length*f.knob["cloak"]*.60-abs(behind-length*.56))*23,0,1)
    lining *= flying*(.63+.37*np.sin(13*behind+t*1.5)**2)
    def add(tone,amount):
        a = amount.astype(np.float32)
        for j in range(3):
            rgb[:,j] += a*c[tone][j]
    add("shade",weight*((1-.88*lining)*shadow+.44*tracks))
    add("silk",weight*lining)
    # The bass stretches each shadow. The snare scatters powder out of the
    # two tails, and the kick stamps an expanding wedge into the valley.
    dust = v["spray"]
    if dust<1:
        puff = abs(behind-.41*dust)<.045+.08*dust
        add("ice",puff*weight*go*(1-dust)*(.23+.72*(v["fleck"]<.62)))
    k = v["kick"]
    if k<1.2:
        wake = abs(d-1.97+.68*k)<.113+.035*e.rumble
        add("ice",wake*weight*(.75-.58*k)*go)
    if launch:
        # The seams split at the shoulders, exposing two long panels of silk.
        split = .21+.48*abs(np.cos(np.pi*s.since/4))
        seam = abs(abs(d-1)-split)
        add("silk",(seam<.128)*launch*weight*.84)
        add("flare",(seam<.023)*launch*weight*.65)
    if flare:
        up = min(1.,signal/8)
        dist = abs(d-(1.73-1.57*up))
        add("flare",front*flare*np.clip(1.25-3.4*dist,0,1))
        add("moon",front*flare*(dist<.055)*.8)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    note = max(h.level,.98*np.exp(-v["call"]/.48))
    hood = abs(behind+.03)<.025+.037*note
    add("moon",front*hood*(.18+.68*note)*np.where(side==v["hand"],1.,.54)*s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
