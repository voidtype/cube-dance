"""A stolen oxblood mask passes from hand to hand. Its two jade eyes cut
through the lacquer on each pitched call. Each owner stamps a wax seal.
The drop breaks all eight seals in reverse and returns the mask to its maker.
On its second return a gilded cast pulls free and looks back at the original."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Topic - Provenance", "artist": "MANT", "bpm": 128.0, "seconds": 401}
SWATCHES = {"oxblood": "#ae0021", "wax": "#ff0732", "gold": "#ff9e30",
            "bone": "#fff3cb", "jade": "#46ffdb"}
# Each handoff changes exactly one coordinate. Hold the mask up to the
# audience even while the seal is being made on the back of the cube.
ORDER = (7, 6, 2, 3, 1, 0, 4, 5)


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    faces = {}
    for k in (1,3,5,7):
        # Along the two cheek bones, bending round the corner.
        a,b = np.sign(cube.corner_xyz[k,:2])
        i = np.flatnonzero((z>.75) & (a*x>-.24) & (b*y>-.24))
        faces[k] = i, np.maximum(1-a*x[i],1-b*y[i]), np.sign(a*x[i]-b*y[i]), cube.diagonals[i]
    rank = np.argsort(ORDER)[g.near]
    r = g.arm.astype(np.float32)
    i = np.flatnonzero(r<.65)
    rails = np.flatnonzero(cube.rails)
    j = np.flatnonzero(cube.posts)
    return dict(h=Hero("lead",390,710), score=Score(), faces=faces, x=x, y=y, z=z,
                i=i, rank=rank[i], r=r[i], cut=cube.diagonals[i], rails=rails,
                along=np.where(abs(x[rails])<abs(z[rails]), x[rails], z[rails]),
                post=j, outer=(abs(x[j])+abs(z[j])>1.8),
                clock=0., start=0, owner=0, last=0, pass_age=9., note=9., pitch=.5,
                kick=9., knock=9., low=0., hand=1, bar=0, turn=1, lap=0, drop=0)


def lay(rgb,i,c,value):
    j = np.flatnonzero(value>.01)
    rgb[i[j]] += value[j,None]*c


def mask(v,rgb,c,k,level,hit,tilt,copy=False):
    i,d,side,crest = v["faces"][k]
    # Two black almond sockets in a single flared shell. The note opens
    # the lids and turns the pair of pupils towards the next owner.
    width = .93+.18*hit
    gap = abs(d-.54-.097*tilt*side)
    eyes = gap < .21+.07*hit
    skin = (d<width) & ~eyes
    rgb[i[d<width+.10]] *= 1.-min(1.,level*1.28)
    lay(rgb,i,c["jade"],crest*level*.83)
    lay(rgb,i,c["gold" if copy else "wax"],(skin & ~crest)*level*(.69+.26*hit))
    lay(rgb,i,c["jade"],(gap<.085+.097*hit)*level*(.87+.42*hit))
    lay(rgb,i,c["oxblood" if copy else "gold"],(abs(d-width-.045)<.046)*level)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",390,710), clock=0., start=0, owner=0, last=0, pass_age=9.,
                 note=9., kick=9., knock=9., low=0., bar=0, lap=0, drop=0)
    h = v["h"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["clock"] += dt
    v["note"] += dt
    v["pass_age"] += dt
    if s.drop:
        v.update(bar=0,start=e.beats, owner=0, last=0, pass_age=9., drop=s.drops, lap=0)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    flip, pair = n//8%2, n//16%2
    second = v["drop"]>=2
    act = (s.scene+2*second)%4
    burst = max(0.,min(1.,(10.-s.since)/2))
    go = max(s.drive,burst)
    if h.note or (h.on and v["note"]>.27 and abs(h.pitch-v["pitch"])>.20):
        v.update(note=0.,pitch=h.pitch,hand=-v["hand"])
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["knock"] = 0. if e.snap else v["knock"]+dt
    if e.snap:
        v["turn"] *= -1
    v["low"] += (min(1.,1.32*e.rumble)-v["low"])*(1-np.exp(-dt/.16))
    low,beat,t = v["low"],v["kick"],v["clock"]
    hit = max(np.exp(-v["note"]/.32),.68*h.level)
    # Four beats for the impression. In the break it changes hands
    # slowly. The final eight beats collect any missing signatures.
    pace = 8 if s.calm>4 else (2 if act in (1,3) else 4)
    if e.beat and not burst:
        v["bar"] += 1
        if v["bar"]>=pace or s.togo<8:
            v.update(last=v["owner"],owner=(v["owner"]+1)%8,pass_age=0.,bar=0,lap=v["lap"]+1)
    index = v["owner"]
    # The bass squeezes drops of hot wax down the posts. Runnels
    # reverse into rising threads when the mould is pulled away.
    j = v["post"]
    x,y,z = v["x"][j],v["y"][j],v["z"][j]
    direction = np.sign(x) if pair else 1
    u = .5-.5*y*direction
    if act==3:
        u = abs(y)
    if second:
        u = 1-u
    drip = (u-.16*t-.19*(x>0)-.10*v["outer"]-.16*low)%1
    flow = (.14+.86*go)*np.where(z>0,1.,.58*(pair or burst))
    lay(rgb,j,c["oxblood"], (drip<.11+.29*low)*flow)
    lay(rgb,j,c["gold"], (drip<.066+.04*low)*flow*(.41+.58*low))

    # Kick closes the press from both ends. The clap drives a gold
    # fracture through the other beam. Hat teeth cut through the foil.
    j = v["rails"]
    d,z,y = v["along"],v["z"][j],v["y"][j]
    press = (y>0)==bool(flip)
    depth = np.where(z>.74,1.,.76*((z>-.58)&bool(pair or burst)))
    piston = abs(abs(d)-.78*min(1.,beat*2.2))
    q = np.clip((.82-beat)*4,0,1)*press*depth*go
    lay(rgb,j,c["wax"], (piston<.24)*q)
    lay(rgb,j,c["gold"], (piston<.075)*q)
    snap = v["knock"]
    slash = abs(d*v["turn"]+.79-2.7*snap)
    lay(rgb,j,c["gold"], (slash<.36)*(~press)*depth*go*max(0.,1.13-snap))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else beat%1
    hat = max(0.,1-5*abs(phase-.52))*min(1.,e.air*4)
    lay(rgb,j,c["bone"],(abs(np.sin(d*12+flip))<.42)*hat*depth*(~press))
    # Each seal is an X set in a raised circular rim. The counterseal
    # at the back cools to a thin line. Then they break, last in first out.
    i,r,rank = v["i"],v["r"],v["rank"]
    front = v["z"][i]>0
    recent = (index-rank)%8
    signed = (recent<=min(7,v["lap"])) | (rank<8-s.togo)
    hot = (recent==0) | ((recent==1)&(v["pass_age"]<1.))
    ring = abs(r-(.34+.10*low))<.07
    emboss = ((r<.31)&v["cut"]) | ring
    if burst:
        age = s.since-(7-rank)*(.55 if second else .85)
        whole = (age<0) & (r<.37)
        shard = (abs(r-.21-.42*age)<.15)&(age>=0)
        lay(rgb,i,c["wax"],whole*.91)
        lay(rgb,i,c["gold"],shard*1.1)
        lay(rgb,i,c["wax"],(age>=0)*emboss*burst*.7)
    else:
        bright = np.where(hot,1.,np.where(front,.35,.20))
        lay(rgb,i,c["wax"],signed*emboss*bright*(front|hot|(go>.5)))
        lay(rgb,i,c["gold"],(r<.32)*hot*(~v["cut"])*(.33+.61*e.thump))
    rgb *= s.light*(.23+.77*max(0.,min(1.,s.togo/8)))*(1.-.22*hit)
    # Lacquer stays on top. A turned mask casts its gilded twin
    # diagonally across the front during the second release.
    tilt = v["hand"]*(.48+.52*v["pitch"])
    k = ORDER[index]|1
    level = (.85+.21*go)*s.hero_light
    if second and (burst or (go>.5 and (pair or act==2))):
        mask(v,rgb,c,k^6,level*.89,hit,-tilt,True)
    if v["pass_age"]<.75 and (ORDER[v["last"]]|1)!=k:
        mask(v,rgb,c,ORDER[v["last"]]|1,level*(1-v["pass_age"]/.75),0.,-tilt)
    mask(v,rgb,c,k,level,hit,tilt)
    rgb *= min(1.,.1+3.4*f.energy)
