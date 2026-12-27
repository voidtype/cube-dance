"""Polygon's twenty bolted triangles, now made of petrol glass and mandarin enamel.
The singer strikes one plate at a time along the front. Kicks wrench the two halves
apart and snares solder the exposed edges. The first drop spins the hemispheres
against each other, the second splits them vertically like a double door, and the
third breaks the ball into four independently geared pieces. Between them the
plates fall away and the bare cage floats back into register.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Polygon - ShockOne VIP", "artist": "ShockOne", "bpm": 175.0, "seconds": 394}
SWATCHES = {"glass": "#00edb8", "rod": "#ff5105", "bolt": "#fff4c5", "petrol": "#0065b5"}
KNOBS = {"torque": Knob(1., .25, 1.8), "joint": Knob(1., .5, 1.6)}
PADS = {"split": Pad("fire", "rod"), "weld": Pad("hold", "glass")}
G = (1+5**.5)/2
# One representative of each antipodal pair of face normals
FACES = np.array([(1,1,1),(1,1,-1),(1,-1,1),(-1,1,1),
                  (0,1/G,G),(0,-1/G,G),(1/G,G,0),(-1/G,G,0),
                  (G,0,1/G),(G,0,-1/G)], np.float32)/np.float32(3**.5)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Keep the counterweight at the rear to a single strip on each truss.
    ids = np.flatnonzero((z>.72) | ((z>-.72) & (y>0)) |
                         ((np.abs(cube.xyz)>1.265).sum(axis=1)>=2))
    x,y,z = x[ids],y[ids],z[ids]
    return dict(ids=ids,hero=Hero("voice", 345, 1140), score=Score(), x=x,y=y,z=z,
                front=np.where(z>.72, 1., np.where(z<-.7,.31,.54)).astype(np.float32),
                row=np.arange(len(x)), spin=0., twist=0., impulse=0., clock=0.,
                kick=9., snap=9., tear=99., phrase=0, start=0, bass=0.,
                word=0, sung=np.zeros(20,np.float32), aim=0, pitch=.5, age=9.)


def render(f,out):
    v,c = f.state,f.colour
    rgb = out[v["ids"]]
    if f.discontinuity:
        v.update(hero=Hero("voice",345,1140), kick=9.,snap=9.,tear=99.,phrase=0,
                 start=0, impulse=0., age=9., twist=0., bass=0.)
        v["sung"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(phrase=s.drops,start=e.beats,twist=0.)
        if f.track and f.track.phrase:
            v["phrase"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n = e.beats-v["start"]
    for name in ("kick","snap","tear","age"):
        v[name] += b
    if e.kick or s.drop:
        v["kick"] = 0.
        v["impulse"] += .53
    if e.snap:
        v["snap"] = 0.
    if s.drop or f.pad["split"].pressed:
        v["tear"] = 0.
    rip = max(0.,min(1.,(10-v["tear"])/2))
    go = max(s.drive,rip)
    storm = max(rip, s.storm if s.drops else 0.)
    build = min(1.,max(0.,1-s.togo/12))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    low = v["bass"]
    k = np.exp(-v["kick"]/.49)*go
    snap = np.exp(-v["snap"]/.46)*go
    t = v["clock"]
    way = -1 if (n//8)%2 else 1
    mode = (max(0,v["phrase"]-1)+s.scene)%3
    lock = f.pad["weld"].held
    thrust = v["impulse"]*(1-np.exp(-b/.19))
    v["impulse"] -= thrust
    v["spin"] += (.047*b+(.34*thrust+.073*b)*go)*f.knob["torque"]
    v["twist"] += way*(thrust+.15*b+.16*b*low)*f.knob["torque"]*(.55 if mode==2 else 1.)
    x,y,z = v["x"],v["y"],v["z"]
    # Separate gears. Rotate in the coordinate system of each piece before
    # finding its facets. On the break the cuts heal into a single shell.
    gear = (np.sign(y) if mode==0 else np.sign(x) if mode==1 else
            np.sign(x)+2*np.sign(y))
    split = (.20*go+.8*storm)*(1-build)*(not lock)
    # Take out the whole turns before closing, to avoid winding back at speed.
    whole = round(v["twist"]/(2*np.pi))
    if whole and abs(v["twist"])>2*np.pi:
        v["twist"] -= np.sign(whole)*2*np.pi
    angle = np.float32(v["spin"])+gear*np.float32(v["twist"]*split + .65*k*(not lock))
    co,si = np.cos(angle),np.sin(angle)
    a,d = co*x-si*y,si*x+co*y
    tilt = .64*np.sin(.23*t)+.51*snap
    co,si = np.cos(tilt),np.sin(tilt)
    p = np.stack((a,d*co-z*si,z*co+d*si),axis=1).astype(np.float32)
    # Two largest support values coincide exactly along the rods.
    projection = p @ FACES.T
    dist = np.abs(projection)
    face = dist.argmax(1)
    q = v["row"],face
    plate = 2*face+(projection[q]<0)
    first = dist[q]
    dist[q] = 0
    seam = first-dist.max(1)
    weight = v["front"]
    hot = z>.74
    # The voice always chooses a plate actually visible on the truss.
    v["sung"] *= np.exp(-b/(.71-.34*go))
    if h.note or (h.on and v["age"]>.32 and abs(h.pitch-v["pitch"])>.2):
        v.update(age=0., word=v["word"]+1, pitch=h.pitch)
        side = 1 if v["word"]%2 else -1
        u,w = (side,.95*(2*h.pitch-1)) if v["word"]%4<2 else (.65*side,1 if h.pitch>.42 else -1)
        v["aim"] = int(np.argmax(u*x+w*y+1.35*z+.8*seam))
        v["sung"][plate[v["aim"]]] = 1.
    if h.on and v["age"]<.4:
        v["sung"][plate[v["aim"]]] = max(.67*h.level,v["sung"][plate[v["aim"]]])
    # A bass note hollows the glass out from the centre. Snares spread
    # solder across the seams, kicks leave a gap between rim and enamel.
    rim = (.023+.007*go+.038*snap+.021*rip)*f.knob["joint"]
    rods = np.clip((rim-seam)*70,0,1)
    chosen = (plate*7+n//2+3*(n//16))%10
    reach = .115+.24*low+.07*storm
    panel = (seam>rim+.035+.105*k)&(seam<reach)
    if (s.scene+n//16)%3==1 and go>.45:
        panel = (seam>rim+.03)&(np.abs(seam-.15-.14*low)<.063+.06*rip)
    quiet = s.opened<52 and not s.drops or s.calm>6
    show = ((chosen<1+go+storm) | (hot & (chosen<4+2*storm)) | lock)
    if quiet and not rip:
        show = hot & (chosen<2)
        rods *= hot | (chosen<1)
        go *= .32
    metal,glass = (c["glass"],c["rod"]) if mode==1 else (c["rod"],c["glass"])
    light = rods*(.36+.4*go+.43*snap+.32*rip)*weight*(hot | (chosen<1+2*go+2*rip))
    enamel = panel*show*weight*(.38+.39*go+.21*storm+.36*rip)
    rgb += light[:,None]*metal
    rgb += enamel[:,None]*glass
    # A torn equator exposes the cobalt interior. The split races to the poles.
    cut = np.abs(y) if mode==0 else np.abs(x) if mode==1 else np.minimum(abs(x),abs(y))
    fissure = np.abs(cut-.69*k-.15*low)
    ice = (fissure<.085+.065*rip)*weight*go
    ice *= (z>0) | (rip>.5)
    rgb += ice[:,None]*c["petrol"]*1.25
    rgb *= s.light*(1-.84*build)
    sung = v["sung"][plate]*hot*np.clip((seam-.034)*50,0,1)
    rgb *= 1-.85*sung[:,None]
    rgb += c["bolt"]*(sung*s.hero_light*(1-.55*build))[:,None]
    # Keep the white bolts distinct without turning fast tumbles into flashes.
    np.minimum(rgb,.98,out=rgb)
    out[v["ids"]] = rgb*(.72*min(1.,.26+3*f.energy))
