"""Scrapped. An army coat hangs from the front lintel over a hungry rag
mill. The bass turns a black, steel-toothed cylinder, kicks ram the coat
down and every snare rips one sleeve off. Lint collects on the floor.
A brass collar jams the mill on the drop. The teeth buck, reverse, then
spit buttons up the posts. Later jams shear the axle into counter-rotating
halves and finally blow both ends off at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Scrapped","artist":"Noisia","bpm":172.0,"seconds":182}
SWATCHES = {"steel":"#9ebdd1","edge":"#effaff","khaki":"#a79059","navy":"#284598",
            "field":"#637f71","lint":"#bdb1ab","brass":"#ffad00","spark":"#fff47a"}
KNOBS = {"Gears":Knob(1,.3,1.7),"Feed":Knob(1,.35,1.6)}
PADS = {"Jam":Pad("fire","brass"),"Reverse":Pad("hold","steel")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    groups = []
    for mask in (cube.posts, cube.rails & (y>0), cube.corners, cube.rails & (y<0)):
        i = np.flatnonzero(mask)
        groups.append((i,x[i],y[i],z[i],g.grain[i]))
    i = groups[0][0]
    return dict(score=Score(),hero=Hero("bass",48,305), groups=groups, diagonal=cube.diagonals,
                theta=np.arctan2(y[i],abs(z[i])), rim=abs(x[i])> .96,
                rotation=0., feed=0., jam=99., count=0, drum=0, snap=9., stroke=9., bite=9.,
                side=1, pitch=.5, low=0., press=0., lint=0., loose=[],rev=99.)


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.006)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",48,305),loose=[],snap=9.,stroke=9.,bite=9.,jam=99.,
                 count=0,drum=0,rev=99.,press=0.,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for k in ("snap","stroke","bite","jam"):
        v[k] += b
    if s.drop or f.pad["Jam"].pressed:
        v.update(jam=0.,stroke=0.,bite=0.,drum=e.beats,rotation=0.,loose=[])
        if s.drop:
            v["count"] = s.drops
            if f.track and f.track.phrase and f.track.elapsed is not None:
                v["count"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.13)
    n = e.beats-v["drum"]
    pair = (n//16%2==1) ^ (v["count"]==2)
    double = v["count"]>=3 or s.scene%3==2
    jam = v["jam"]
    burst = max(0.,min(1.,(11-jam)/3))
    go = max(s.drive,burst)
    alive = min(1.,.23+f.energy*3.5)
    if e.kick:
        v["stroke"] = 0.
    if e.snap:
        v["snap"],v["side"] = 0.,-v["side"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["bite"]>.24):
        v.update(bite=0.,pitch=h.pitch)
    v["low"] += (max(h.level,e.rumble)-v["low"])*(1-np.exp(-b/.135))
    low = v["low"]
    hit = np.exp(-v["bite"]/.32)
    stroke, snap = v["stroke"],v["snap"]
    push = max(0.,1-abs(stroke-.21)*2.16)
    v["press"] += (push-v["press"])*(1-np.exp(-b/.09))
    ram = v["press"]
    # A caught button shakes in place for a beat, then the drum
    # unwinds for two. The release flings a staggered row of studs.
    if jam<1.1:
        v["rotation"] = .105*np.sin(17*jam)*max(0.,1-jam)
    else:
        speed = (-1.4 if jam<3. else 1.)*(-1 if f.pad["Reverse"].held else 1)
        v["rotation"] += b*speed*(.19+go*.62+1.05*low+.67*hit)*f.knob["Gears"]
    if (v["rev"]<3<=jam) or (jam<10 and e.snap and jam>3):
        v["loose"] = v["loose"][-2:]+[[0.,v["side"]]]
    v["rev"] = jam
    v["feed"] += b*(.09+.22*low+.68*go*ram)*f.knob["Feed"]*(jam>1.2)
    v["lint"] += b*(.28+go*.39+e.air*.65)
    cloth = c[("khaki","navy","field")[(n//8+v["count"])%3]]
    # Shoulders with a cut-out neck and a small brass clasp. Each
    # snare opens a rip, from the selected shoulder to the collar.
    i,x,y,z,grain = v["groups"][1]
    cross = abs(x)<abs(z)
    u = np.where(cross,x,z)
    shoulder = abs(u)>.115+.13*ram
    tear = np.clip(.89-1.6*snap,-.3,1)
    cut = abs(tear-u*v["side"])
    feed = (z>0)*np.where(cross,1.,.46)
    ply = .73+.24*np.sin(27*u+v["feed"]*4)
    add(rgb,i,cloth,shoulder*(cut>.19)*feed*ply*(.57+.36*go))
    add(rgb,i,c["edge"],(cut<.13)*feed*max(0.,1-snap)*(.62+.32*go))
    add(rgb,i,c["brass"],(abs(u)<.079)*feed*(.46+burst*.47))
    if burst:
        add(rgb,i,c["brass"],(abs(u)<.48)*(abs(u)>.18)*cross*(z>0)*burst)
    # Four bent corner plates. A kick closes the front pair like
    # tongs. The empty sleeve leaves its diagonal stitching behind.
    i,x,y,z,grain = v["groups"][2]
    upper = (y>0)&(z>0)
    seam = v["diagonal"][i]
    add(rgb,i,cloth,upper*(seam|(grain<ram*.78))*(.42+.53*go))
    add(rgb,i,c["edge"],upper*seam*(x*v["side"]>0)*e.crack*.67)
    add(rgb,i,c["lint"],(y<0)*(z>0)*(grain<.08+.18*low)*(.25+.28*go))
    add(rgb,i,c["brass"],(z>0)*(~seam)*burst*.78)
    # Loose grey flock tumbles off in torn strips, not a solid carpet.
    i,x,y,z,grain = v["groups"][3]
    u = np.where(abs(x)<abs(z),x,z)
    fluff = np.sin(7*u+v["lint"]*2*np.sign(x)+1.6*grain)
    bits = (fluff>-.16)&(grain<.35+.42*low)
    reach = np.where(z>0,1.,.12*go)
    add(rgb,i,c["lint"],bits*reach*(.28+.34*low+.22*e.air))
    rag = abs(u*v["side"]-.87+1.88*snap)
    add(rgb,i,cloth,(rag<.32)*reach*max(0.,1-snap)*go)
    if burst:
        add(rgb,i,c["brass"],(abs(fluff)<.34)*burst*reach)
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))
    # The posts intersect the cylinder at four tangents. Pitch changes
    # the throat height, and the outer rod bites a fraction of a tooth early.
    i,x,y,z,grain = v["groups"][0]
    front = z>0
    loose = x*v["side"]>0
    depth = np.where(front,1.,.09*go+.31*burst)
    torn = np.where(loose,max(0.,1-snap/1.1),0.)
    end = .52+.39*torn-.34*ram-.18*low
    sleeve = front & (y>end)
    light = s.hero_light*(.37+.63*min(1.,s.togo/6))
    add(rgb,i,cloth,sleeve*(.39+.36*go)*light)
    add(rgb,i,c["edge"],(abs(y-end)<.075)*front*(.48+.48*ram)*light)
    shred = abs(y-.72+snap*1.9)<.23
    add(rgb,i,c["steel"],shred*loose*front*light*(.43+.55*go))
    tilt = .18*(v["pitch"]-.5)+.13*(n//8%2)*np.sign(x)
    turn = v["rotation"]*np.where((x>0)&pair,-1.,1.)
    teeth = (v["theta"]-tilt)*(3.3 if double else 2.44)+turn*np.sign(z)+.14*v["rim"]
    tooth = teeth-np.floor(teeth)
    jaw = abs(y-tilt)<.33+.24*low+.13*go+.12*burst
    cutting = jaw*(tooth<.315+.14*hit)*depth*light
    add(rgb,i,c["steel"],cutting*(.42+.31*go+.18*hit))
    add(rgb,i,c["edge"],cutting*(tooth<.10)*(.32+.35*hit))
    # The bass bites out two negative bands edged in bright metal.
    lip = abs(abs(y-tilt)-(.17+.29*low+.13*hit))
    add(rgb,i,c["steel"],(lip<.057)*depth*light*(.44+.49*hit))
    if jam<3.:
        studs = abs(abs(y)-(.18+.12*np.sin(8*jam)))
        # A dark socket around each stud keeps it clear of the steel.
        rgb[i[studs<.193]] *= .06
        add(rgb,i,c["brass"],(studs<.13)*depth*light)
        add(rgb,i,c["spark"],(studs<.04)*depth*light*.69)
    v["loose"] = [one for one in v["loose"] if one[0]<2.]
    for one in v["loose"]:
        one[0] += b
        age = one[0]-(x*one[1]<0)*.23-(~front)*.31
        path = abs(y) if double else y*np.sign(x)*one[1]
        gap = 1.58*age-path
        studs = (age>=0)&(gap>0)&(gap<.72)&(abs(np.sin(10*gap))>.42)
        rgb[i[studs]] *= .08
        add(rgb,i,c["brass"],studs*light*(1.-.82*gap))
        add(rgb,i,c["spark"],studs*(gap<.16)*light*.86)
    rgb *= alive
