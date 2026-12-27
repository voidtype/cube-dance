"""A rooftop cistern on steel legs. Each syllable hangs as a pearl, then
falls into one of two reservoirs. The bass tips the water and a clap sends
ripples back along the gutter. At the chorus the tap opens and the two
streams plait together, pouring down one leg, then its twin, then both.
Only a bead of water clings to the empty spout before they fill again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Save Your Tears (Remix) (with Ariana Grande) - Bonus Track",
        "artist": "The Weeknd, Ariana Grande", "bpm": 118.0, "seconds": 191}
SWATCHES = {"blue":"#228aff","lilac":"#cb6dff","pearl":"#e4faff","iron":"#244a85"}
KNOBS = {"gravity":Knob(1.,.5,1.8), "braid":Knob(1.,.45,1.7)}
PADS = {"tear":Pad("fire","pearl"), "tap":Pad("fire","blue")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # A gutter running over the front, turning down the legs, then
    # following the floor back out to the centre. One half per voice.
    post = cube.posts | cube.corners
    front = (z>.7)
    u = np.where(post,2-y,np.where(y>0,abs(x),4-abs(x)))
    outer = np.where(post,abs(x)>.9,abs(y)>.9)
    sides = []
    for right in (False,True):
        i = np.flatnonzero(front & ((x>0)==right))
        sides.append((i,u[i].astype('f'),outer[i],z[i]>.9))
    depth = np.flatnonzero(cube.rails & (abs(z)<=.7))
    rear = np.flatnonzero((z<-.7)&(y>0))
    return dict(hero=Hero("voice",310,910), score=Score(), sides=sides,
                depth=depth, distance=(.72-z[depth])*.7, high=y[depth]>0, right=x[depth]>0,
                rear=rear, rim=y[rear], edge=abs(x[rear]), wet=np.zeros(2), pearls=[],
                ripple=np.full(2,9.), k=9., clap=9., t=0., last=0, flow=99.,
                start=0, lean=0., twist=0., swing=1, drops=0)


def band(x,r):
    return np.clip((r-abs(x))*36+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,910),k=9.,clap=9.,t=0.,flow=99.,start=0,drops=0,
                 lean=0.,twist=0.,last=0)
        v["pearls"].clear()
        v["wet"][:] = 0
        v["ripple"][:] = 9
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["t"] += b
    t = v["t"]
    v["flow"] += b
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["swing"] *= -1
    if s.drop or f.pad["tap"].pressed:
        v.update(flow=0., start=e.beats, drops=v["drops"]+1)
        if s.drop and f.track and f.track.phrase:
            parts = f.track.phrases
            v["drops"] = max(1,sum(part.kind=="chorus" and (not j or parts[j-1].kind!="chorus")
                                   for j,part in enumerate(parts) if part.time<=(f.track.elapsed or 0)+.08))
        v["wet"][:] = .88
    a = v["flow"]
    n = e.beats-v["start"]
    k,r = v["k"],v["clap"]
    gush = min(1.,max(0.,(13-a)/4))
    drive = max(s.drive,gush)
    v["twist"] += b*(.55+.71*drive+.5*e.rumble)
    v["lean"] += ((e.rumble-.42)*v["swing"]-v["lean"])*(1-np.exp(-b/.25))
    # High and low phrases collect on opposite sides. Hold the assignment
    # through the middle of the range so a run stays together.
    if h.note or f.pad["tear"].pressed:
        side = 1 if h.pitch>.52 else 0 if h.pitch<.31 else v["last"]
        if f.pad["tear"].pressed or len(v["pearls"])>=2 and all(p[0]==side for p in v["pearls"][-2:]):
            side = 1-v["last"]
        v["last"] = side
        v["pearls"] = v["pearls"][-5:] + [[side,0.,.13+.11*h.level]]
    v["ripple"] += b
    v["wet"] *= np.exp(-b/(2.4 if gush else 25))
    surface = 2.12-np.minimum(.85,v["wet"])+np.array([1.,-1.])*v["lean"]*.32
    for p in v["pearls"]:
        p[1] += b*f.knob["gravity"]
        if .55+.92*p[1]**2 >= surface[p[0]]:
            v["ripple"][p[0]] = 0.
            if not gush:
                v["wet"][p[0]] = min(.92,v["wet"][p[0]]+.115)
            p[1] = 99.
    v["pearls"] = [p for p in v["pearls"] if p[1]<3.]
    build = .27+.73*np.clip(s.togo/8,0,1)
    light = s.light*build
    tones = (c["blue"],c["lilac"])
    for side,(i,u,out,near) in enumerate(v["sides"]):
        col = tones[side]
        mirror = (n//8+side)%2
        level = surface[side]+.052*np.sin(2.4*t+side*3)-.15*e.thump
        # Upper half of the tank, a hard waterline, and a single exposed steel leg.
        pool = (u>=level)&(u<2.4)
        wet = (.37+.35*drive)*pool*(out | (np.sin(15*u+3*t)>.13))
        leg = (u>2.42)&(u<3.1)&out&near
        body = wet[:,None]*col + (.66*leg)[:,None]*c["iron"]
        ring = band(u-level,.052+.036*h.level)
        body += ring[:,None]*c["pearl"]*.73
        # The gutter feeds each post. A snare sends a bright ring inward.
        stream = (u<.84)*(u>.12)*(.44+.18*np.cos(12*u-3*t+3*side))*out
        clap = band(u-1.08+1.59*r,.16)*max(0.,1-r)
        wave = band(u-level+v["ripple"][side]*1.62,.105)*max(0.,1-v["ripple"][side]*.72)
        body += (stream+wave+clap*drive)[:,None]*col
        body += (clap*.55*drive)[:,None]*c["pearl"]
        # Kick splashes meet below the tap. The bass determines how far
        # the puddle spreads before it recedes along the same beam.
        end = 3.21+.51*e.rumble+.12*mirror
        puddle = (u>3.11)&(u<end)
        strike = band(u-3.-min(1.13,k*1.75),.19)*max(0.,1-k)
        body += (puddle*(.28+.46*drive)+strike*drive)[:,None]*col
        body += (strike*.65*drive)[:,None]*c["pearl"]
        # One long rope, with the two colours passing over and under.
        # Delay the second outlet until the answer in the first chorus.
        if 12.5<a<16:
            body *= .16+.22*drive
            body += band(u-2.51-.06*np.sin(5*t),.09)[:,None]*c["pearl"]
        if a<14:
            lead = side==(v["drops"]-1)%2
            delay = 0. if lead or v["drops"]>=3 else 3.5
            reach = a-delay
            pour = (reach>=0)&(u>1.04)&(u<min(4.,1.78+reach*2.6))&(u>1.+(reach-9)*.92)
            turns = (u*1.17*f.knob["braid"]-v["twist"]+out*.43+near*.21)*6.283
            weave = np.sin(turns if side==0 else turns+2.1)
            rope = np.where((weave>0)[:,None],tones[0],tones[1])
            body[pour] = rope[pour]*(.54+.55*abs(weave[pour,None]))
            body += (pour*(abs(weave)<.2)*.65)[:,None]*c["pearl"]
        lip = band(u-2.4,.067)*(.55+.44*h.level)
        body += lip[:,None]*c["pearl"]
        body *= light
        for which,age,size in v["pearls"]:
            if which!=side:
                continue
            d = u-(.55+.92*age**2)
            bead = band(d,size)
            tail = (d<0)*np.clip(1+d/(.23+.48*age),0,1)*near
            body *= (1-.87*band(d,size+.12))[:,None]
            body += s.hero_light*((bead+.45*tail)[:,None]*col+band(d,size*.48)[:,None]*c["pearl"])
        rgb[i] = body
    # The sound of water entering the tank, and the spill shooting away
    # from the crowd. The second chorus exchanges their rhythms.
    i,d = v["depth"],v["distance"]
    top = v["high"]
    flip = (n//16)%2
    marks = np.cos(14*d+v["right"]*3+t*(2+flip*2))>.64
    echo = band(d-1.23*(r if not flip else k),.16)
    wash = band(d-1.52*(k if not flip else r),.22)
    amt = np.where(top,marks*(.36+.44*e.air)+echo*.63,wash+.76*gush*marks)
    amt *= (v["right"]==bool(n//4%2)) | (gush>.1)
    rgb[i] = np.where(v["right"][:,None],tones[1],tones[0])*(amt*drive*light)[:,None]
    rim = (v["rim"]>.76)&(v["edge"]<.27+.47*e.rumble)
    rgb[v["rear"]] = c["blue"]*(rim*(.07*drive+.48*gush)*light)[:,None]
    rgb *= min(1.,.27+f.energy*3)
