"""Rush. Two timber uprights and a gold crown pulley. The vocal jerks a
striped drill out of the well one collar at a time, the kick drives it down.
In the spoken bridge the rods hang loose and the voice alone pulls the cable.
A black gusher blots out the wood at the drop. Its gold lip hits the roof and
breaks into heavy beads. On the return two wells trade blows across the roof."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rush", "artist": "Big Audio Dynamite", "bpm": 124.04, "seconds": 258}
SWATCHES = {"timber":"#d18443", "oil":"#ff9a03", "glint":"#fff09d",
            "shale":"#5512ed", "pressure":"#ad32ff"}
KNOBS = {"stroke":Knob(1., .4, 1.3), "gravity":Knob(1., .45, 2.)}
PADS = {"strike":Pad("fire","oil"), "twin wells":Pad("toggle","pressure")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.30).T
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails)
    k = np.flatnonzero(cube.corners)
    beam = np.where(abs(x[j])<abs(z[j]), x[j], z[j])
    return dict(residue=np.zeros((cube.n,3),np.float32),score=Score(), hero=Hero("voice",360,1030),
                posts=(i,y[i],np.sign(x[i]),z[i]>0,abs(x[i])>.91,g.lane[i].astype(np.float32)),
                bars=(j,beam,y[j]>0,z[j]>.82,abs(x[j])>.82,y[j]),
                joints=(k,y[k]>0,z[k]>0,cube.diagonals[k],np.sign(x[k]),g.grain[k]),
                clock=0., hit=9., snap=9., word=9., gush=99., foot=0., side=1,
                pit=1, start=0, rain=0., low=0., lift=.3, depth=.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",360,1030),hit=9.,snap=9.,word=9.,gush=99.,
                 lift=.3,low=0.,start=0,foot=0.,depth=.25)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, pit=1 if s.drops%2 else -1)
    if s.drop or f.pad["strike"].pressed:
        v.update(gush=0., rain=0.)
    else:
        v["gush"] += b
    n = e.beats-v["start"]
    t = v["gush"]
    twin = (s.drops>=2) ^ f.pad["twin wells"].active
    surge = min(1.,max(0.,(10-t)*.5))
    go = max(s.drive,surge)
    flood = max(surge, s.storm if s.drops and s.calm<4 else 0.)
    act = (s.scene+int(twin))%3
    v["clock"] += b
    v["rain"] += b*f.knob["gravity"]*(.51+.18*go)
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["side"] *= -1
    if h.note:
        v.update(word=0., depth=.09+.79*h.pitch,foot=min(1.,v["foot"]+.34))
    else:
        v["word"] += b
    v["foot"] *= np.exp(-b/.96)
    v["lift"] += (v["depth"]-v["lift"])*(1-np.exp(-b/.13))
    word = max(np.exp(-v["word"]/.42), .7*h.level)
    kick,clap = v["hit"],v["snap"]
    drive = min(1.,kick*4)*max(0.,1.-(kick-.23)*1.6)
    side = v["pit"]*(-1 if n//8%2 else 1)
    if twin and t>=1:
        side *= (-1 if n//2%2 else 1)
    light = s.light*(.28+.72*min(1.,max(0.,s.togo/8)))
    # The head of the column arrives at the crown. After the first rush,
    # subsequent kicks only throw it part way up unless the bass sustains.
    rise = min(1.,t*1.45) if t<1.2 else min(1.,kick*2.75)*max(0.,1.-(kick-.39)*1.58)
    height = -1.+2.23*rise*(1. if t<1.2 else .58+.42*low)
    i,y,x,front,outer,lane = v["posts"]
    well = (x==side) | (twin & (t<1.5 or act==2))
    stem = np.where(well,np.float32(height),np.float32(-1.+1.44*rise))
    under = (y<stem)&(flood>.60)
    # Timbers converge by stepping from the outside rails to the inside.
    collar = abs(y*2.6-np.rint(y*2.6))<.103
    frame = (outer==(y<.2))|collar
    scale = np.where(front,1.,.045+.39*surge).astype(np.float32)
    frame &= collar | ((x!=side)&(go>.4)) | (y>.51)
    timber = frame*scale*(.40+.21*go+.21*collar)*(1-.78*flood)*(~under)
    post = timber[:,None]*c["timber"]
    # The drill bit travels on a short pull and a much longer downstroke.
    alternate = np.where((x==side)|(n//16%2==1), np.float32(drive), np.float32(max(0.,1.-abs(kick-.46)*3.)))
    tip = np.clip(-.36+.87*v["lift"]+.32*v["foot"]-1.18*alternate*f.knob["stroke"],-.77,.69)
    d = y-tip
    screw = ((d>0)&(d<.66)&(abs(d*5-np.rint(d*5))<.30))
    tool = (screw*.58+(abs(d)<.135)*1.06)*scale*(~under)
    post += (tool*(.48+.48*word)*(1-.87*flood))[:,None]*c["glint"]
    if flood>.10:
        # Twin gold edges around a black core. Rain accelerates separately
        # on each strand, with a bright round head and a long dark tail.
        off = y-stem
        lip = (abs(off)<.24) | ((off<0)&(off>-.72)&outer)
        post += (lip*scale*flood)[:,None]*c["oil"]
        post += ((abs(off)<.082)*scale*flood)[:,None]*c["glint"]
        age = (v["rain"]*(.74+.63*lane)+lane*3.7)%1.
        trail = y-(1.-2.32*age**2)
        rain = np.clip(1.-abs(trail-.05)*3.8,0,1)*(~under)*scale*flood*min(1.,max(0.,3*t-1.9))
        post += rain[:,None]*c["oil"] + ((abs(trail)<.07)*rain)[:,None]*c["glint"]
    rgb[i] = post*light
    # The pressure pocket splits under the kick. A second bass seam
    # undulates away from it all the way down both floor joists.
    i,u,top,front,deep,y = v["bars"]
    r = abs(u)
    p = v["clock"]
    drift = .23*np.sin(p*1.37+u*4)
    pocket = abs(r-.19-.49*min(1.,kick*2.5)-drift*.4)
    floor = (~top)*np.where(front,1.,.04+.5*surge).astype(np.float32)
    fault = (pocket<.09+.105*low)*floor
    bar = (fault*(.45+.48*go))[:,None]*c["shale"]
    bar += (floor*(r<.12+.32*low)*(.075+.74*e.thump))[:,None]*c["pressure"]
    # The crown pulley moves on the sung line, throwing the travelling
    # block across the top at each clap. Oil hits it and fans out.
    center = .93*(v["lift"]-.48)*side
    crown = abs(u-center)
    beam = top*front
    bar += (beam*(crown<.115+.18*word)*(.52+.53*word)*(1-.78*flood))[:,None]*c["glint"]
    knock = abs(u*v["side"]+.82-2.64*clap)<.24
    bar += (top*knock*(front|deep)*(.25+.50*go))[:,None]*c["timber"]
    if flood>.1:
        radial = abs(u-side*.81)*.5 if twin else r
        wet = 1.55*(t-.46) if t<1.26 else (kick-.14)*2.05
        sheet = (radial<wet)&(radial>wet-.68)
        beads = abs(np.sin(9*u+3*p*(1 if n//8%2 else -1)))<.49
        oil = top*(sheet | (beads&(t>.72)))*flood*np.where(front,.86,.50).astype(np.float32)
        bar += oil[:,None]*c["oil"]
        bar += (oil*(abs(radial-wet)<.11)*.48)[:,None]*c["glint"]
    rgb[i] = bar*light
    i,top,front,lace,x,speck = v["joints"]
    # Braced feet and the crossheads. On a strike the diagonal braces
    # vanish into shadow and the outside rectangles catch the spray.
    near = np.where(front,1.,.035+.12*surge).astype(np.float32)
    feet = (~top)*near*(lace==(n//8%2==0))*(.22+.64*low+.22*e.thump)
    joints = feet[:,None]*c["pressure"]
    braces = top*near*lace*(.08+.59*e.crack)*(1-.8*flood)
    joints += braces[:,None]*c["timber"]
    spray = near*((~lace)&(top|(x==side)))*flood*(.56+.36*surge)
    joints += spray[:,None]*c["oil"]
    joints += (near*top*(speck>.85)*min(1.,e.air*2))[:,None]*c["glint"]
    rgb[i] = joints*light
    rgb *= min(1.,.15+3.5*f.energy)
    # Surface tension keeps the glints on the wet wood a fraction of a beat.
    residue = v["residue"]
    if f.discontinuity or s.drop:
        residue.fill(0.)
    residue += (rgb-residue)*(1.-np.exp(-b/.105))
    rgb[:] = residue
