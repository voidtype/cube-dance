"""India drives into Asia. Brick and slate close over a narrow turquoise sea.
Each bass attack throws rock up the fault. The snare fractures it and the
kick drives the lower plate underneath. On impact the ocean floor climbs
to the roof, leaving shells in the snow. Later collisions turn the range
upside down and split it between two moving faults."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Collision", "artist": "Audio", "bpm": 174.0, "seconds": 375}
SWATCHES = {"india": "#fa3010", "asia": "#376bbf", "sea": "#0cd9ce",
            "snow": "#d3fcff", "magma": "#ff792b"}
KNOBS = {"uplift": Knob(1.,.52,1.38), "rift": Knob(1.,.4,1.6)}
PADS = {"quake": Pad("fire","magma"), "overturn": Pad("hold","snow")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unroll both routes from the floor centre to the top centre.
    # Each route passes through two corners on the crowd side.
    rim = np.flatnonzero((abs(z)>.73) & ~cube.corners)
    rise = np.where(cube.posts,1.8+y,np.where(y<0,abs(x),3.6-abs(x)))[rim]
    depth = np.flatnonzero(cube.rails & (abs(z)<.73))
    end = np.flatnonzero(cube.corners)
    return dict(hero=Hero("bass",49,245), score=Score(), rim=rim, rise=rise,
                jag=(.92-abs(z[rim]))*1.3+(.9-abs(x[rim]))*.17,
                left=x[rim]<0, fore=z[rim]>0, wall=cube.posts[rim],
                end=end, west=x[end]<0, top=y[end]>0, near=z[end]>0, cracks=cube.diagonals[end],
                depth=depth, along=z[depth], roof=y[depth]>0,
                time=0.,kick=9.,snap=9.,quake=9.,note=9.,side=False,base=0,collision=0,
                tilt=0.,force=0., slip=0., piled=0.)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",49,245),kick=9.,snap=9.,quake=9.,note=9.,base=0,
                  collision=0,time=0.,tilt=0.,force=0.,slip=0.,piled=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["time"] += dt
    if s.drop:
        count = s.drops
        if f.track and f.track.phrase:
            count = max(count,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.16))
        st.update(collision=count,base=e.beats,quake=0.,slip=0.,piled=0.)
    if f.pad["quake"].pressed:
        st["quake"] = 0.
    n = e.beats-st["base"]
    age = st["quake"]
    st["quake"] += dt
    wave = min(1.,max(0.,(10-age)*.5))
    go = max(s.drive,wave)
    t = st["time"]
    event = st["collision"]
    act = (s.scene+event*2)%5
    flip = (event==2 and (age<10 or act==0)) ^ f.pad["overturn"].held
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["note"] += dt
    if h.note or s.drop:
        st.update(note=0.,side=not st["side"])
        st["slip"] += .22+.27*h.pitch
    st["piled"] += (st["slip"]-st["piled"])*(1-np.exp(-dt/.13))
    st["force"] += (e.rumble-st["force"])*(1-np.exp(-dt/.10))
    kick = np.exp(-st["kick"]/.46)
    crack = np.exp(-st["snap"]/.38)
    shove = np.exp(-st["note"]/.48)
    bass = st["force"]
    # One bar, one step. When the ocean returns the plates start apart again.
    closeness = max(e.lift, min(.95, (n//4%32)/31))
    sea = max(.028,.49*(1-closeness)**1.3)*f.knob["rift"]
    mountain = bool(event and (go>.34 or s.calm<6)) or wave>0
    if not mountain:
        target = .87+.27*go+.15*np.sin(t*.28)
    else:
        # Overthrust, two bluffs, overturned strata, a broken ridge and a rolling fold.
        target = (1.45+.52*np.cos(t*.77), 1.35+.28*(n%4),
                  1.75+.63*np.sin(.46*t), 1.22+.4*(n//2%3), 1.65+.68*np.cos(t*.35))[act]
    st["tilt"] += (target-st["tilt"])*(1-np.exp(-dt/.37))
    i = st["rim"]
    left,fore = st["left"],st["fore"]
    r = 3.6-st["rise"] if flip else st["rise"]
    high = left == (n//8%2==0)
    slab = left ^ bool(n//16%2 and mountain)
    # Stagger the ridges across individual chords of the truss.
    jag = st["jag"]
    offset = (.32+.24*(act==1))*np.where(high,1.,-1.).astype(np.float32)
    lift = (st["tilt"]+.41*bass+.29*kick+offset*go+.19*h.level)*f.knob["uplift"]
    if wave:
        crest = min(1.,age/1.42)
        crest = .99+2.31*(1-(1-crest)**2) - .48*abs(np.sin(max(0.,age-1.42)*1.23))
        if event>=3:
            crest = np.where(high,crest,3.6-.83*crest).astype(np.float32)
        lift = lift*(1-wave)+crest*wave
    tip = np.clip(lift+jag*st["wall"]-.38*(~fore),.45,3.54)
    gap = tip-r
    power = np.where(fore,1.,.49 if mountain else .09).astype(np.float32)
    power *= np.where(fore | (left==bool(n//8%2)),1.,.12)
    # Force the advancing sea bed up in shelves. Beyond the crest is clear air.
    seam = sea if not mountain else .12+.19*(1-bass)
    foot = np.maximum(seam,tip-(.87+.31*go+.44*wave)) if mountain else seam
    body = (r>foot)&(gap>0)
    shear = gap* (1.46 if act!=3 else 2.12)+.42*st["piled"]+.13*crack
    layer = shear-np.floor(shear)
    rock = body*power*(.53+.33*go+.25*wave)*np.where(layer<.16,.02,.68+.32*layer)
    paint(rgb,i,c["india"],rock*slab)
    paint(rgb,i,c["asia"],rock*(~slab))
    paint(rgb,i,c["magma"],body*(layer>.82)*power*(.13+.54*bass)*(r>.86))
    if not mountain:
        paint(rgb,i,c["sea"],(r<sea)*power*(.48+.23*e.air))
    # The kick drives a wedge in from each side. The seam shuts on contact.
    plough = abs(r-(.14+.84*kick))
    wedge = (plough<.115+.22*bass)*power*(.22+.76*go)*(.38+.62*kick)*(r>seam)
    paint(rgb,i,c["india"],wedge*slab)
    paint(rgb,i,c["asia"],wedge*(~slab))
    paint(rgb,i,c["magma"],(plough<.078)*power*kick*(r>seam))
    # A snare split runs down from above. Hard bright tip with a dark chasm behind.
    fault = r-(3.4-2.8*st["snap"])+jag
    cut = (abs(fault)<.19)&(st["snap"]<1.14)
    rgb[i[cut]] *= .12
    paint(rgb,i,c["sea"],cut*(fault<.04)*power*(.09+.76*go))
    j = st["depth"]
    d,roof = st["along"],st["roof"]^flip
    edge = abs(d-.64+1.34*min(1.,st["snap"]))
    paint(rgb,j,c["snow"],roof*(edge<.20)*(.16+.68*go)*max(0.,1-st["snap"]))
    paint(rgb,j,c["asia"],(~roof)*(abs(d-.3*kick)<.19+.19*bass)*(.11+.6*go))
    if mountain:
        shell = np.abs(np.sin(8*d+.28*t))>.94
        paint(rgb,j,c["sea"],roof*shell*(.34+.5*wave+.16*e.air))
    # The first seabed remains trapped in the high corner lacing.
    j = st["end"]
    top = st["top"]^flip
    up = st["near"] & top
    down = st["near"] & ~top
    split = st["cracks"]
    paint(rgb,j,c["india"],down*st["west"]*(~split)*(.46+.44*kick))
    paint(rgb,j,c["asia"],down*(~st["west"])*(~split)*(.52+.44*bass))
    paint(rgb,j,c["magma"],down*split*(.2+.75*kick)*go)
    paint(rgb,j,c["sea"],up*split*(.23*mountain+.68*crack*go+.42*wave))
    if wave:
        paint(rgb,j,c["snow"],up*(~split)*wave*(.52+.33*shove))
    build = .27+.73*min(1.,max(0.,s.togo/8))
    rgb *= build*s.light*(1-.19*shove)
    # Each fresh bass attack sets off a new slip on alternating slopes.
    # Snow sticks to the rising edge, shells to the highest shelf.
    face = (left==st["side"]) & fore
    press = np.abs(gap-.28*st["note"])
    peak = (abs(gap)<.083+.092*shove+.05*wave)
    light = s.hero_light*(.45+.55*build)
    paint(rgb,i,c["snow"],peak*power*(.52+.46*wave+.41*shove)*light)
    paint(rgb,i,c["magma"],(press<.32)*face*shove*light*1.2*(r>seam))
    if mountain:
        paint(rgb,i,c["snow"],(r>2.96)*(abs(np.sin(14*r))>.96)*fore*light*(.46+.41*e.air))
    rgb *= min(1.,.14+3.75*f.energy)
