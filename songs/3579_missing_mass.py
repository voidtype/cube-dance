"""Neptune found with a pencil. A mint bead on the roof repeatedly runs late
over one empty foot of the frame. Each sung syllable marks its error on the
front glass. White sight lines converge there and a cobalt globe opens out
of the predicted corner, one bright wisp slipping over its skin. On later
passes the globe rocks across the foot rail and its orbit tilts upright."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "I Found You (Neptune)", "artist": "EDX, Jess Ball", "bpm": 124.0, "seconds": 158}
SWATCHES = {"sea":"#093cff", "night":"#161697", "cloud":"#83ccff", "chalk":"#e5fff3", "bead":"#48ff91"}
KNOBS = {"gravity":Knob(1.,.15,1.65), "year":Knob(1.,.35,2.2)}
PADS = {"discover":Pad("fire","sea"), "retrograde":Pad("toggle","bead")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    top = np.flatnonzero((cube.rails | cube.corners)&(y>0))
    bottom = np.flatnonzero(cube.rails & (y<0))
    frame = np.flatnonzero((cube.posts | cube.corners | (cube.rails & (abs(x)<abs(z))))&(z>0))
    xf,yf = x[frame],y[frame]
    # Unroll the front square at each possible observation point.
    track = []
    for sign in (-1,1):
        high = (yf>0)&(abs(yf)>abs(xf))
        low = (yf<0)&(abs(yf)>abs(xf))
        u = np.where(high,3-sign*xf,np.where(low,7+sign*xf,np.where(xf*sign>0,1+yf,5-yf)))
        track.append(u)
    return dict(hero=Hero("voice",310,890), score=Score(), x=x,y=y,z=z,
                front=frame, track=track, near=z>.74, roof=top, floor=bottom,
                az=np.arctan2(x[top],z[top])/(2*np.pi), bend=x[top],
                far=np.where(abs(x[bottom])<abs(z[bottom]),x[bottom],z[bottom]),
                grain=cube.rng.random(cube.n).astype(np.float32),
                edge=(z[frame]>.96)&((abs(xf)>.96)|(abs(yf)>.96)), time=0., year=0., kick=99., snap=99.,
                age=99., count=0, hit=99., orbit=0., seen=0., pitch=.5, obs=[], start=0, low=0.)


def paint(rgb,i,tone,w):
    j = np.flatnonzero(w>.008)
    rgb[i[j]] += tone*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,890), time=0., year=0., kick=99., snap=99., age=99.,
                 count=0,hit=99.,orbit=0.,seen=0.,obs=[],start=0,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["discover"].pressed:
        count = s.drops
        if s.drop and f.track and getattr(f.track,"phrases",None):
            ph = f.track.phrases
            count = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                        for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.12)
        v.update(count=max(1,count),age=0.,start=e.beats,kick=0.,snap=0.,year=0.,obs=[])
    n = e.beats-v["start"]
    mirror, vertical = n//8%2,n//16%2
    v["time"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["hit"] += b
    v["age"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.22))
    t,k,clap,r,bass = v["time"],v["kick"],v["snap"],v["age"],v["low"]
    count = v["count"]
    opening = min(1.,max(0.,(12-r)/4))
    drive = max(s.drive,opening)
    alive = min(1.,.23+3*f.energy)
    chart = min(1.,max(0.,s.togo/8))
    scene = (s.scene+count)%3
    gravity = f.knob["gravity"]
    # The next prediction is on the other side. Hide the old globe first.
    future = (not count or (s.togo<25 and r>16))
    target = (count+int(future))%2
    sign = 2*target-1
    phase = -1 if f.pad["retrograde"].active else 1
    v["year"] += b*f.knob["year"]*phase*(.041+.076*drive+.038*opening)
    predicted = v["year"]+.125*sign
    lag = .058*np.sin(2*np.pi*v["year"])*gravity
    true = predicted-lag
    pull = .5+.5*np.cos(2*np.pi*v["year"])
    v["orbit"] += b*(.31+.62*bass)*phase
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["hit"]>.3):
        v.update(hit=0.,pitch=h.pitch)
        v["obs"] = v["obs"][-1:]+[[0.,2.15+1.66*h.pitch]]
    for obs in v["obs"]:
        obs[0] += b
    v["obs"] = [q for q in v["obs"] if q[0]<3]
    # A travelling tide on the floor. Low notes pull it towards the
    # predicted corner. The kick throws the two crests away from it.
    i = v["floor"]
    u = v["far"]
    d = 1-np.where(abs(v["x"][i])<abs(v["z"][i]),u*sign,u)
    side = np.where(v["near"][i],1.,np.where(v["z"][i]<-.74,.09,.49))
    tide = abs(d-.76-.38*np.cos(v["orbit"])-.3*bass)
    paint(rgb,i,c["sea"],(tide<.13+.13*bass)*side*(.28+.58*drive))
    crest = np.clip((.245-abs(d-2.4*k))*9,0,1)
    paint(rgb,i,c["cloud"],crest*side*drive*.68)
    # Rulers on the near face, ticked from each end. A clap folds the
    # two measuring arms down from the roof. They meet just before discovery.
    i = v["front"]
    d = v["track"][target]
    dist = np.minimum(d,8-d)
    scale = abs(dist*3-np.rint(dist*3))<.055
    arm = (d<4) if not mirror else (d>4)
    reach = 2.05+1.87*(1-chart)+.61*np.sin(t*.84)
    draw = (dist<reach)&v["edge"]
    paint(rgb,i,c["cloud"],draw*(.25+.34*drive)*np.where(arm,1.,.28))
    paint(rgb,i,c["chalk"],scale*(.23+.22*drive))
    clamp = np.clip((.38-abs(dist-3.9+4.6*clap))*6,0,1)
    paint(rgb,i,c["cloud"],clamp*(.18+.42*drive))
    for age,origin in v["obs"]:
        gap = dist-origin+age*1.74
        ray = np.clip((.53-abs(gap))*3,0,1)*max(0.,1-age/2.7)
        paint(rgb,i,c["bead"],ray*np.where(arm,1.,.15)*.74)
    if opening:
        wave = abs(dist-(r%4)*1.28)
        paint(rgb,i,c["sea"],(wave<.43)*opening*.94)
    # A fixed sky, with more stars picked out by the hats.
    stars = np.flatnonzero(v["grain"]> .994-.013*e.air)
    rgb[stars] += c["cloud"]*(.31+.32*e.air)
    # A sphere missing from the chart, then a body with a dark limb.
    want = max(opening, s.storm if count and not future else 0.)
    v["seen"] += (want-v["seen"])*(1-np.exp(-b/(.24 if opening else 1.9)))
    size = v["seen"]
    if size>.04:
        sway = .11*gravity*pull
        if count==2 or scene==0:
            sway += (.5-.5*np.cos(.77*v["orbit"]))*.76*min(1.,r/5)
        cx = sign*(.89-sway)
        cy = -.86+.15*pull
        if count>=3 or (vertical and scene==2):
            cy += .64*(1-np.cos(.69*v["orbit"]))*min(1.,r/5)
        dx,dy,dz = v["x"]-cx,v["y"]-cy,v["z"]-.88
        radius = (.91+.28*bass+.18*opening+.14*e.thump)*min(1.,size*1.6)
        dist = np.sqrt(dx*dx+dy*dy+dz*dz)
        j = np.flatnonzero(dist<radius)
        sea = np.clip((radius-dist[j])*12,0,1)
        # A sloping cloud belt and one thin white wisp sheared by rotation.
        lat = dy[j]*.72+dx[j]*sign*.59+dz[j]*.42
        wind = np.sin(5*dx[j]+2.6*dz[j]+v["orbit"])*.11
        belt = abs(lat-wind-.38*np.sin(v["orbit"]*.86))
        band = np.clip((.12-belt)*14,0,1)
        rgb[j] *= (1-sea[:,None])
        limb = np.clip((dist[j]/radius-.64)*3,0,1)
        paint(rgb,j,c["sea"],sea*(1-.76*limb)*(.78+.45*opening)*(.66+.34*size))
        paint(rgb,j,c["night"],sea*limb*.78)
        paint(rgb,j,c["cloud"],sea*band*(.32+.19*h.level))
        paint(rgb,j,c["chalk"],sea*(belt<.053)*.7)
        paint(rgb,j,c["cloud"],(dist[j]>radius-.064)*(.31+.24*e.thump))
    rgb *= s.light*(.25+.75*chart)*(1-.21*h.shine)
    # The singer is the green point. Its white predicted position runs
    # ahead. When it passes behind, its projection stays on the front lintel.
    i,a = v["roof"],v["az"]
    gap = (true-a)*phase
    behind = (gap+.035)%1-.035
    strength = max(h.level,np.exp(-v["hit"]/.53))
    train = np.clip(1-behind/(.068+.068*strength),0,1)*(behind>-.024)
    paint(rgb,i,c["bead"],train*(.64+.48*strength)*s.hero_light)
    paint(rgb,i,c["chalk"],(abs(behind)<.019)*s.hero_light*.92)
    paint(rgb,i,c["chalk"],(abs(a-predicted-np.rint(a-predicted))<.009)*s.hero_light*.75)
    shadow = abs(v["bend"]-.79*np.sin(2*np.pi*true))
    lens = np.clip((.19+.08*strength-shadow)*10,0,1)*v["near"][i]
    paint(rgb,i,c["bead"],lens*(.58+.66*strength)*s.hero_light)
    rgb *= alive
