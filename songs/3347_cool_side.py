"""Sleepless. A pillow warms from a dent in the centre, turns over to the
cold side and gets hot again. The bass squashes the stuffing sideways. A
synth note tugs out one feather at a time, until a whack against a bedpost
splits the seam. First the feathers fly up, then they fall from the ceiling,
and finally the two pillows burst into each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sleepless", "artist": "Feed Me", "bpm": 128., "seconds": 332}
SWATCHES = {"linen":"#fff0c9", "hot":"#ff4605", "cold":"#69dfff",
            "flight":"#0875ff", "down":"#cefaff"}
KNOBS = {"loft": Knob(1.,.65,1.4), "flutter": Knob(1.,.25,2.)}
PADS = {"flip": Pad("fire","linen"), "pillow fight": Pad("fire","cold")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    post = cube.posts
    along = np.where(post,y,np.where(abs(x)<abs(z),x,z))
    depth = (abs(z)<.99)
    front = (z>.99)
    rail = np.where(depth,z,x)
    # The front seam is unrolled around the four corners, starting at the foot.
    u = np.where(post,np.where(x>0,3+y,7-y),np.where(y<0,1+x,5-x))
    u[cube.corners] = np.where(y[cube.corners]<0,np.where(x[cube.corners]>0,2,0),
                               np.where(x[cube.corners]>0,4,6))
    face = np.flatnonzero(front & (~cube.corners | ~cube.diagonals))
    # Give each shaft its own float, angle and wobble. Two vanes carried on
    # neighbouring strips twist past one another as the feather turns.
    edge = np.where(post,0,np.where(depth,4,8)) + 2*(np.where(post,x,y)>0) + (np.where(depth,x,z)>0)
    seeds = cube.rng.random((3,12)).astype(np.float32)
    loose = np.flatnonzero(cube.edges & ((z>-.7) | cube.posts))
    branch = edge[loose]
    split = ((abs(cube.xyz) > 1.22).sum(1)==2).astype(np.float32)
    return dict(hero=Hero("lead",300,710),score=Score(),x=x,y=y,z=z,frame=face,
                around=u[face], wall=np.flatnonzero(post & front), foot=np.flatnonzero(cube.rails & (y<0) & (z>-.6)),
                hem=np.flatnonzero(cube.rails & (y>0) & (z>-.2)), rail=rail, 
                loose=loose, bias=seeds[0,branch], clock=seeds[1,branch]*6.28,
                pace=.79+.42*seeds[2,branch], pos=along[loose], fin=split[loose],
                side=np.where(x[loose]>0,1.,-1.).astype(np.float32),
                cross=np.flatnonzero(cube.diagonals & front), 
                impact=[np.hypot(x-side*1.13,y+.52)+.52*(1.3-z) for side in (-1,1)],
                tick=0.,turn=99.,heat=0.,hit=9.,slap=9.,age=99.,low=0.,toss=0.,
                spin=1, wait=0.,start=0, number=0,wind=0.,snow=0.,plumes=[],pitch=.5, step=0)


def paint(rgb, i, tone, strength):
    j = np.flatnonzero(strength>.01)
    if j.size:
        rgb[i[j]] += strength[j,None].astype(np.float32)*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(plumes=[],age=99.,turn=99.,slap=9.,hit=9.,snow=0.,number=0,start=0,
                 heat=0.,wait=0.,hero=Hero("lead",300,710))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["tick"] += b
    v["age"] += b
    v["turn"] += b
    v["wait"] += b
    if s.drop or f.pad["pillow fight"].pressed:
        v.update(start=e.beats,age=0.,number=max(1,s.drops),snow=1.,wind=0.,heat=0.)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            ph = f.track.phrases
            v["number"] = max(v["number"],sum(p.kind=="chorus" and (j==0 or ph[j-1].kind!="chorus")
                            for j,p in enumerate(ph) if p.time<=f.track.elapsed+.2*s.span))
    n, t, age = e.beats-v["start"],v["tick"],v["age"]
    swap, twin, act = n//8%2, n//16%2, n//32%3
    lift = max(0.,min(1.,(12-age)/4))
    drive = max(lift,s.drive)
    torn = age<15 or (s.storm>.52 and v["number"]>0 and s.calm<4)
    v["snow"] += (float(torn)-v["snow"])*(1-np.exp(-b/2.7))
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["slap"] = 0. if e.snap or s.drop else v["slap"]+b
    k, smack = v["hit"],v["slap"]
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.14))
    bass, snow = v["low"],v["snow"]
    x,y,z = v["x"],v["y"],v["z"]
    length = 2 if s.togo<8 else 4 if s.togo<21 else (8 if drive>.5 else 16)
    if (e.beat and v["wait"]>=length-.4 and not torn) or f.pad["flip"].pressed:
        v.update(turn=0.,wait=0.,spin=-v["spin"],heat=0.)
    v["heat"] = min(1.2,v["heat"]+b*(.8+.55*bass)/length)
    flip = np.pi*min(1.,v["turn"]/1.5)
    arc = float(np.sin(flip))
    if v["turn"]<1.5 and f.pad["flip"].pressed:
        v["snow"] = snow = 0.
    warm = v["heat"]
    # The ends fly apart in height when turned. The plump middle sags
    # to the front rail, where a hot patch leaks out from under the head.
    tone = c["linen"] if v["turn"]>30 else c["cold"]
    pillow = max(1-snow,.10*drive)
    i = v["wall"]
    mid = -.53+.54*arc+.69*arc*v["spin"]*x[i]+.13*np.sin(t*.45+z[i])-.16*e.thump
    r = abs(y[i]-mid)
    loft = (.36+.1*bass-.14*e.thump)*f.knob["loft"]
    cover = np.clip((loft-r)*20,0,1)*(.68+.09*drive)*pillow
    piping = np.clip(1.3-abs(r-loft)*20,0,1)
    heat = np.clip((warm-.52-r)*3.3,0,1)
    paint(rgb,i,tone,cover*(1-heat))
    paint(rgb,i,c["hot"],cover*heat)
    paint(rgb,i,c["flight"],piping*(.26+.46*drive))
    i = v["foot"]
    d = abs(v["rail"][i])
    patch = np.clip((1.54*warm-d)*3.6,0,1)
    flat = (1-arc)*pillow*(.46+.24*drive)*np.where(z[i]>.98,1.,.12)
    dent = np.clip((d-.1-.25*bass)*9,0,1)
    paint(rgb,i,tone,flat*dent*(1-patch))
    paint(rgb,i,c["hot"],flat*dent*patch)
    # The kick whacks a hollow in the middle and pushes two hot folds
    # into the bedposts. During the fight they come from opposite ends.
    r = d if not twin else 1-d
    strike = np.clip(1.4-abs(r-1.75*k+.1)*5.4,0,1)
    paint(rgb,i,c["hot"],strike*(.32+.68*drive))
    i = v["cross"]
    thud = np.clip(1.45-abs(k-.47)*4,0,1)
    paint(rgb,i,c["hot"],(y[i]<0)*thud*drive)
    # A snare pulls the seam taut. The high end of the break picks out
    # alternating stitches between the advancing rip and the far corner.
    i = v["hem"]
    line = v["rail"][i]*(1-2*swap)
    rip = line+.92-min(2.6,smack*2.8)
    stitches = np.sin(24*line+np.pi*(n%2))>.31
    paint(rgb,i,c["cold"],np.clip(1.45-abs(rip)*3,0,1)*(.25+.49*drive))
    paint(rgb,i,c["flight"],stitches*(z[i]>.99)*(.15+.42*e.air+.26*drive)*(rip<0))
    if age<3:
        dist = v["impact"][v["number"]%2]
        if v["number"]>=3:
            dist = np.minimum(dist,v["impact"][0])
        ring = np.clip(1.3-abs(dist-.27-age*1.95)*2.4,0,1)
        rgb += ring[:,None]*c["cold"]*max(0.,1-age/2.6)
    # Loose down clings to the torn corner until the next kick.
    if snow>.1:
        i = v["cross"]
        side = 1 if swap else -1
        paint(rgb,i,c["cold"],(x[i]*side>0)*(y[i]>0)*snow*(.27+.36*bass))
    # First a fountain, then a fall, finally two gusts colliding.
    v["wind"] += b*(.41+.57*bass+.51*e.crack)*f.knob["flutter"]
    if snow>.02:
        i = v["loose"]
        direction = -1 if v["number"]==2 else 1
        if v["number"]>=3 or twin:
            direction = v["side"]
        tremor = np.sin(v["clock"]+t*4.6+3*v["pos"])*(.045+.08*e.air)
        path = v["pos"]*direction
        if act==1:
            path = abs(path)*1.32
        elif act==2:
            path += .37*np.sin(t*.88+v["clock"])
        drift = v["wind"]*v["pace"]*(1-2*swap)
        q = (drift-path+v["bias"]+tremor*v["fin"])%1.13
        vane = ((q<.23+.10*bass)&(q>.06)) | ((q>.39)&(q<.46))
        level = snow*np.where(z[i]>.98,.81,.35)
        paint(rgb,i,c["flight"],vane*level)
        paint(rgb,i,c["cold"],(q<.10)*level*(.59+.26*lift))
    build = max(0.,min(1.,s.togo/8))
    rgb *= s.light*(.19+.81*build)*(.9+.20*lift)
    # A loose quill for each synth attack. High ones catch the top left
    # draught, low ones the opposite. Turn broadside then vanish edge on.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["toss"]>.28):
        v["step"] += 1
        v["toss"],v["pitch"] = 0.,h.pitch
        v["plumes"] = v["plumes"][-1:]+[[0.,h.pitch,1-2*(v["step"]%2)]]
    v["toss"] += b
    i = v["frame"]
    for plume in v["plumes"]:
        a,p,way = plume
        plume[0] += b
        center = (5 if p>.48 else 1)+way*(.53+1.9*a+.22*np.sin(a*5))
        delta = abs((v["around"]-center+4)%8-4)
        quill = np.clip(1.36-delta/(.19+.15*abs(np.sin(4*a+p))),0,1)
        paint(rgb,i,c["down"],quill*.86*max(0.,1-a/1.32)*s.hero_light)
    v["plumes"] = [pl for pl in v["plumes"] if pl[0]<1.32]
    rgb *= min(1.,.26+3*f.energy)
