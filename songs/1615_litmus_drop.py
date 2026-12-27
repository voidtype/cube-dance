"""Say yes in a drop of water. A glass pipette fills syllable by syllable,
a bead lets go every bar and its pink stain keeps washing out. On the drop
the stain sticks. It draws a great tick down, across and up the front glass.
Next the tank tips upside down. Finally beads from both sides collide and
throw a pink crown up all four walls."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "05 - Sigala - Say You Do (Kove Remix)", "artist": "", "bpm": 174.0, "seconds": 259}
SWATCHES = {"glass":"#62dcff", "water":"#173eff", "dye":"#ff0073", "bead":"#ddffff", "rim":"#ff95dc"}
KNOBS = {"Viscosity":Knob(1.,.55,1.6), "Ripple size":Knob(1.,.45,1.7)}
PADS = {"Drip":Pad("fire","bead"), "Invert":Pad("toggle","dye")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Flatten the water surface into four two-metre lengths. Preserve
    # the thickness of the corner lattice so a ripple has a curved edge.
    edge = np.where(np.abs(z)>=np.abs(x),np.where(z>0,x,4-x),np.where(x>0,2-z,6+z))
    edge = (edge+1)%8
    i = np.flatnonzero((cube.rails | cube.corners) & (z>-.45) & (~cube.corners | cube.diagonals | (z>1.16)))
    j = np.flatnonzero(cube.posts & ((z>0)|(np.abs(x)>1.15)))
    return dict(score=Score(), hero=Hero("voice",340,1340), rim=i, edge=edge[i],
                top=y[i]>0, inside=np.abs(y[i])<1.14, cross=cube.diagonals[i],
                swell=(np.abs(y[i])-1.15)*1.45, front=z[i]>.88, corner=cube.corners[i],
                post=j, x=x[j], y=y[j], z=z[j], lip=np.abs(x[j])>1.16,
                since=4., kick=9., snare=9., release=8., pitch=.5, note=8., low=0.,
                spin=0., base=0, chorus=0, left=True, calls=0, marks=np.zeros(6,np.float32))


def add(rgb,i,tone,light):
    j = np.flatnonzero(light>.015)
    if j.size:
        rgb[i[j]] += tone*light[j,None].astype(np.float32)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(since=4.,kick=9.,snare=9.,release=8.,note=8.,calls=0,low=0.,
                 hero=Hero("voice",340,1340),base=0,chorus=0,spin=0.,left=True)
        v["marks"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats,since=0.,kick=0.,release=1.,left=True,chorus=s.drops)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["chorus"] = max(s.drops,sum(p.kind=="chorus" and (not n or phrases[n-1].kind!="chorus")
                                          for n,p in enumerate(phrases)
                                          if p.time<=(f.track.elapsed or 0)+.2*s.span))
    count = e.beats-v["base"]
    swap,twist = count//8%2,count//16%2
    act = (s.scene+max(0,v["chorus"]-1))%3
    flip = f.pad["Invert"].active ^ (v["chorus"]==2 and s.storm>.52)
    twin = v["chorus"]>=3 or (s.drops and act==2 and twist and s.togo>4)
    for k in ("since","kick","snare","note"):
        v[k] += b
    v["marks"] *= np.exp(-b/1.45)
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.19 and v["note"]>.32):
        v.update(note=0.,pitch=h.pitch,calls=v["calls"]+1)
        v["marks"][min(5,int(h.pitch*6))] = 1.
    if e.kick:
        v["kick"] = 0.
    if e.snap:
        v["snare"] = 0.
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    surge = np.clip((11-s.since)/3,0.,1.)
    go = max(s.drive,surge)
    fixed = max(surge,s.storm if s.drops else 0.)
    v["spin"] += b*(.28+.61*low+.27*go)
    if (e.beat and count%4==3 and v["since"]>2) or f.pad["Drip"].pressed:
        v.update(release=0.,since=0.,left=not swap)
    v["release"] += b/f.knob["Viscosity"]
    age = v["release"]
    if s.togo<1:
        v["left"] = True
        age = 1-max(0.,s.togo)
    fall = min(age,1.)**2
    hit = max(0.,age-1)
    dry = 1.12+min(1.75,s.opened/55)
    stain = max(fixed,max(0.,1-hit/dry) if age>=1 else 0.)
    shout = max(h.level,np.exp(-v["note"]/.48))
    # Along the frame of the tank. A water ring on the kick, splitting
    # at the corners, a broken film of bubbles under the lid on the snare.
    i,u = v["rim"],v["edge"]
    roof = v["top"] ^ flip
    path = (u if v["left"] else 2-u)%8
    dist = np.minimum(path,8-path)
    if twin:
        dist = np.minimum(dist,np.abs((u+2)%8-4))
    width = f.knob["Ripple size"]
    arc = dist+v["swell"]
    k = v["kick"]
    wash = np.abs(arc-3.9*min(k,1.3))
    ripple = np.clip((.34*width-wash)*9,0,1)*max(0.,1-.75*k)
    rim = np.abs(arc-2.6*hit)
    foam = np.clip((.34*width-rim)*10,0,1)*(age>=1)
    water = np.sin(3.14*arc*(1+twist*.5)-v["spin"]*2.3)
    surface = (water>.38-.32*low)&(~v["cross"])
    deep = np.where(v["front"],1.,.54).astype(np.float32)
    blue,pink = c["water"],c["dye"]
    ink = blue+(pink-blue)*stain
    add(rgb,i,ink,(~roof)*surface*(.49+.37*low+.16*fixed)*deep)
    add(rgb,i,c["glass"],(~roof)*ripple*(.18+.58*go))
    add(rgb,i,c["rim"],(~roof)*foam*(.29+.39*stain))
    # The dye races across the front and around the sides. The black
    # holes in it keep turning even once the dye is permanent.
    eddy = np.cos(4.71*arc+v["spin"]*(1 if swap else -1))
    pool = (~roof)&(eddy>.02)&(dist<.6+hit*3+fixed*4)
    add(rgb,i,pink,pool*stain*deep*(.73+.25*low))
    snap = v["snare"]
    spit = np.abs(dist+.45*v["swell"]-snap*4)
    add(rgb,i,c["rim"] if fixed>.5 else c["glass"],
        roof*(spit<.48)*(.24+.71*go)*max(0.,1-.8*snap))
    holes = (eddy>.47)&(v["inside"] ^ v["cross"])
    add(rgb,i,ink,roof*holes*deep*(.32+.48*go))
    if surge:
        # Contact at the foot of the tick, then a broken pink lip
        # bursting out of both ends of the tank.
        lip = np.abs(arc-1.4*s.since)<.55
        add(rgb,i,c["rim"],lip*surge*(~roof | (s.since>1.25)))
        add(rgb,i,pink,roof*(~v["inside"])*surge*(eddy>-.3)*.72)
    # Slosh up the walls. The weight of the bass leans the tank, and
    # snare hits rip the crest away from the pool in two pieces.
    j,x,z = v["post"],v["x"],v["z"]
    y = -v["y"] if flip else v["y"]
    front = z>0
    pipe = front & (((x<0)==v["left"]) | bool(twin))
    side = np.sign(x) if act!=1 else np.sign(z*x)
    lean = .36*np.sin(v["spin"]*1.65)*side
    height = -.89+.86*low+.22*fixed+lean
    depth = height-y
    add(rgb,j,ink,(depth>0)*(depth<.32+.38*low)*(.37+.54*go))
    add(rgb,j,c["rim"] if fixed>.5 else c["glass"],(np.abs(depth)<.09)*(.57+.32*go))
    lift = np.abs(y+1-2.4*snap)
    add(rgb,j,c["rim"],(lift<.26)*max(0.,1-snap)*go)
    if fixed>.3:
        streak = (np.abs(y-1+2*max(0.,1-(s.since-.65)/.86))<.28)
        fill = (y< -1+2*np.clip((s.since-.65)/.86,0,1))&(s.since<4)
        add(rgb,j,pink,(~pipe)*(streak | fill)*surge)
        if twin:
            add(rgb,j,pink,(np.abs(y+height)<.25)*fixed*.82)
    if s.since<2.6:
        # Reserve a clean black space ahead of the point of the tick.
        travel = s.since*2.95
        d = np.where(roof,5.+dist,dist)
        add(rgb,i,c["dye"],(~roof)*v["front"]*(d<travel)*.9)
        add(rgb,i,c["bead"],(np.abs(d-travel)<.29)*v["front"])
        if not twin:
            rgb[j[front & (~pipe) & ((y+3)>travel)]] *= .08
            add(rgb,j,c["bead"],front*(~pipe)*(np.abs(y+3-travel)<.27))
    rgb *= s.light*(.15+.85*min(1.,s.togo/8))
    # The pipette is a ruled glass tube. Six measured levels remember
    # the last sung notes. The newest has a round, bright meniscus.
    line = np.clip(((y+1)*3).astype(int),0,5)
    level = v["marks"][line]
    add(rgb,j,c["glass"],pipe*v["lip"]*(.31+.45*level)*s.hero_light)
    add(rgb,j,c["glass"],pipe*(~v["lip"])*level*s.hero_light)
    bead = 1-2*fall if age<1 else 1.6*v["pitch"]-.8
    head = np.abs(y-bead)
    add(rgb,j,c["bead"],pipe*(head<.13+.11*shout)*(.72+.41*shout)*max(.48,s.hero_light))
    add(rgb,j,c["dye"],pipe*(head>.24)*(head<.38)*shout*s.hero_light)
    rgb *= min(1.,.14+3.8*f.energy)
