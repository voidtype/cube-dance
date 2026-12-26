"""The medium hides in a plum shadow at lower left. Gum spools from her
mouth up the post, snags on the roof and droops in loops. The low growl
pulls a mint ghost out of each strand. At the drop a huge pink bubble
shivers, inflates and bursts across the truss. The mess alternately sticks,
reels in and blows out again as the break chops it up."""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "Chewing Gun", "artist": "Plago", "bpm": 174.0, "seconds": 198}
SWATCHES = {"gum": "#ff268c", "shadow": "#520d66", "bruise": "#9626de",
            "spirit": "#19ff83", "film": "#ffe0ea"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz / 1.3).T
    # Geodesic distance from each knot. The lip nearest the audience
    # pulls a single thread over two corners, left to right.
    mouth = np.sqrt((x+1)**2+(y+1)**2+(z-1)**2)
    face = (z>0) & ((np.abs(z)>=np.minimum(abs(x),abs(y))) | g.corner)
    front = np.flatnonzero(face)
    a = np.arctan2(x[front],y[front])*2/np.pi
    cord = (a+1.5)%4
    radius = np.maximum(abs(x[front]),abs(y[front]))
    skew = (radius-.97)*1.9
    low = np.flatnonzero(mouth<.69)
    # Looking along the twelve trusses, let the bubble intersect each
    # one in a pair of wet footprints. Each surface has a different tilt.
    horiz = np.abs(x) < np.minimum(np.abs(y),np.abs(z))
    axial = np.where(g.post,y,np.where(horiz,x,z))
    side = np.where(g.post,x,np.where(horiz,z,y))
    bias = np.where(g.post,z,np.where(horiz,y,x))
    peel = np.abs(axial)
    return dict(score=Score(), chew=Hero("bass",48,242), front=front, cord=cord,
                skew=skew, low=low, mouth=mouth[low], x=x, y=y, z=z, side=side,
                along=axial, bias=bias, peel=peel, lane=g.lane.astype(np.float32),
                weight=np.where(face,1.,np.where(z>0,.67,.43)).astype(np.float32),
                far=z<0, arm=g.arm.astype(np.float32), corner=g.corner,
                time=0., pull=0., slack=0., beat=9., pop=9., last=0., hiss=0.,
                wobble=0., spits=0, note=0.)


def paint(rgb, light, tone, idx=None):
    if idx is None:
        for j in range(3):
            rgb[:,j] += light*tone[j]
    else:
        for j in range(3):
            rgb[idx,j] += light*tone[j]


def render(f,rgb):
    t,c = f.state,f.colour
    if f.discontinuity:
        t.update(time=0., pull=0., slack=0., beat=9., pop=9., last=0., hiss=0.,
                 wobble=0., spits=0, note=0., chew=Hero("bass",48,242))
    h = t["chew"]
    s = t["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    t["time"] += dt
    if s.drop:
        t.update(time=0., spits=0)
    t["beat"] = 0. if e.kick or s.drop else t["beat"]+dt
    t["pop"] = 0. if e.snap or s.drop else t["pop"]+dt
    t["hiss"] = max(t["hiss"]*np.exp(-dt/.23),min(1.,7*(e.air-t["last"])))
    t["last"] = e.air
    t["note"] *= np.exp(-dt/.34)
    if h.note:
        t["spits"] += 1
        t["note"] = 1.
    t["pull"] += (h.level-t["pull"])*(1-np.exp(-dt/.15))
    t["slack"] += (t["pull"]-t["slack"])*(1-np.exp(-dt/.63))
    live = min(1.,f.energy*3.5)
    blast = max(0.,min(1.,(11-s.since)/3))
    go = max(blast,s.drive)
    if f.track and f.track.phrase and f.track.phrase.kind in ("intro","down"):
        go *= .10
    kick = max(0.,1-t["beat"]/.73)
    snap = max(0.,1-t["pop"]/.72)
    chew = t["pull"]
    stretch = chew-t["slack"]
    block = int(t["time"]//8)
    act = (block//4)%5
    reflection = block%2
    t["wobble"] += dt*(.48+go*(.60+chew))
    wave = t["wobble"]
    hush = .18+.82*min(1.,max(0.,s.togo/8))
    gain = live*hush*(1+.32*blast)
    # The shadow has a slit for a mouth. It opens twice, the lower
    # lip a little late. The hand above it keeps pulling even in the break.
    m = t["mouth"]
    paint(rgb,(m<.41)*.66,c["shadow"],t["low"])
    lip = np.abs(m-.23-.12*t["slack"])<.043+.061*chew
    paint(rgb,lip*(.45+.51*chew),c["gum"],t["low"])
    u = t["cord"]
    if act == 3 and go>.5:
        u = (3-u)%4
    reach = .96 + 1.58*min(1.,t["time"]/12) + .62*chew+.40*stretch
    hook = .31*np.sin(u*4.9+wave) + .19*np.sin(u*9.2-.64*wave)
    neck = np.abs(t["skew"]+hook*(.37+chew)+.10*np.sin(wave))
    string = (neck < .069+.094*(1-go)+.048*t["slack"]) & (u < reach) & (u>.17)
    paint(rgb,string*(.69-.39*go),c["gum"],t["front"])
    # Little folds bunch wherever the tension dies away.
    knot = np.abs(u - (reach-.18)) < .075+.08*stretch+.042*chew
    paint(rgb,knot*(.58+.31*chew),c["film"],t["front"])

    if go>.38:
        # One inflated membrane, seen in cross section. Open on impact,
        # buckle on the snare, then peel away from the corners in strips.
        p = t["along"]
        y, x, z = t["y"], t["x"], t["z"]
        camber = (.12*np.sin(wave)*t["side"] + .095*np.cos(.7*wave)*t["bias"])
        if act==1:
            camber += .26*y*np.sin(.7*wave)
        elif act==2:
            camber += .27*x*z
        elif act==3:
            camber += .23*np.cos(1.6*wave)*x
        elif act==4:
            camber += .21*(x*y+z)*np.sin(.68*wave)
        radius = .24+.41*chew+.20*kick+.19*stretch
        if s.since<2.5:
            radius = .11+.34*s.since+.035*np.sin(13*s.since)
        elif s.since<4:
            radius = 1.-.41*(s.since-2.5)
        elif (block//2)%2:
            radius = 1.-radius
        delta = np.abs(p-camber)-radius
        width = .079+.031*chew+.069*blast
        belly = np.clip((width-abs(delta))*32,0,1)
        # Leave the opposite half of the rear frame in shadow. On the
        # front the bubble stays whole even when it is at its thinnest.
        visible = (z>0) | ((x if reflection else -x) > .16) | (blast>.3)
        weight = t["weight"]*go*visible
        paint(rgb,belly*weight*(.72+.21*kick),c["gum"])
        paint(rgb,(abs(delta+width*.60)<.021)*weight*(.45+.51*t["hiss"]),c["film"])
        # Bass drum leaves a purple suction ring at the corners. The
        # snare tears holes from the middles out, flicking the skin away.
        ring = abs(t["arm"]-(.10+1.22*t["beat"])) < .103+.043*chew
        paint(rgb,ring*weight*kick*((y<0) if reflection else (y>0)),c["bruise"])
        tear = abs(t["peel"]-(.12+1.38*t["pop"])-.24*t["lane"]) < .092
        paint(rgb,tear*weight*snap*((y>=0) if reflection else (y<=0)),c["film"])
        if blast or act==4:
            splat = (t["arm"]<.32+.13*kick) & (t["lane"]<.42)
            paint(rgb,splat*weight*(.36+.44*blast),c["bruise"])
    rgb *= s.light*gain*(1-.21*t["note"])

    # The voice inside the gum. Pitch throws the green tip from knot to
    # knot. It splits in two when the next eight beats answer the first.
    tooth = (.59,1.36,2.39,1.82,.92,2.80)[t["spits"]%6]
    tip = tooth+.44*h.pitch+.23*stretch
    off = np.abs(u-tip+.29*t["skew"])
    if reflection or blast:
        off = np.minimum(off,abs(u-3.54+tip-.14*t["skew"]))
    ghost = np.clip((.097+.095*chew+.102*t["note"]-off)*25,0,1)
    rgb[t["front"][ghost>.15]] *= .12
    paint(rgb,ghost*(.55+.60*chew+.34*t["note"])*live*s.hero_light*hush,c["spirit"],t["front"])
