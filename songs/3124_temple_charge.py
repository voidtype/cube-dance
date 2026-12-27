"""A rhino in turquoise armour paws the earth. The bass pushes a stepped shell horn
up through its brow. Every sharp syncopation shakes coral tiles loose from the cheeks.
On the charge the turquoise jumps clear of a running gold animal, then clicks back
into place. The second charge splits the horn and sends it up both front corners."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Aztec Rhino", "artist": "Opiuo", "bpm": 172.0, "seconds": 336}
SWATCHES = {"stone": "#00c4c8", "coral": "#ff3119", "shell": "#fff4cf",
            "gold": "#ffb400", "plume": "#76db09"}
KNOBS = {"tusk": Knob(1.,.57,1.36), "rattle": Knob(1.,.2,1.8)}
PADS = {"charge": Pad("fire","gold"), "twin": Pad("toggle","shell")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    i = np.flatnonzero(~cube.rails)
    j = np.flatnonzero(cube.rails)
    depth = abs(x[j])>abs(z[j])
    # A pyramid has four steps, one strip fewer on every step.
    strip = (abs(x[i])>.91)*1+(abs(z[i])>.91)*2
    return dict(score=Score(),hero=Hero("bass",48,245),reed=Hero("lead",305,815),
                post=i, rail=j, up=(1+y[i])*.5, left=x[i]<0, front=z[i]>0,
                strip=strip, cross=cube.diagonals[i],
                depth=depth, top=y[j]>0, d=np.where(depth,z[j],x[j]),
                near=z[j]>.73,
                time=0., slam=99., kick=9., chop=9., snort=9., notes=0,
                pitch=.35, note=9., start=0, turn=0, foot=0, second=False,
                tread=0., speed=0., bass=.0, power=.0)


def mosaic(rgb,i,tone,amount):
    ix = np.flatnonzero(amount>.008)
    rgb[i[ix]] += tone*amount[ix,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(slam=99.,kick=9.,chop=9.,snort=9.,note=9.,start=0,second=False,
                 hero=Hero("bass",48,245),reed=Hero("lead",305,815),power=0.,bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    reed = v["reed"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,second=s.drops>1,turn=0,foot=0)
        if f.track and f.track.phrase:
            v["second"] = v["second"] or any(p.kind=="chorus" and p.time<f.track.phrase.time
                                             for p in f.track.phrases)
    n = e.beats-v["start"]
    v["time"] += b
    v["slam"] = 0. if s.drop or f.pad["charge"].pressed else v["slam"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["chop"] = 0. if e.snap else v["chop"]+b
    v["snort"] = 0. if h.note else v["snort"]+b
    v["note"] += b
    if reed.note or (reed.on and abs(reed.pitch-v["pitch"])>.16 and v["note"]>.23):
        v.update(note=0.,pitch=reed.pitch,notes=v["notes"]+1)
    if e.kick:
        v["foot"] ^= 1
    if e.snap:
        v["turn"] ^= 1
    charge,k,chop = v["slam"],v["kick"],v["chop"]
    launch = np.clip((10.-charge)*.5,0,1)
    gold = np.clip(4.-charge,0,1)
    second = v["second"]
    act = (s.scene+int(second))%4
    # The heaviest breaks are outside the marked choruses. Follow the low end there.
    v["power"] += (max(e.drive,s.drive)-v["power"])*(1-np.exp(-b/.82))
    v["bass"] += (max(e.rumble,.84*h.level)-v["bass"])*(1-np.exp(-b/.12))
    go = max(launch,s.drive,v["power"])
    bass = v["bass"]
    v["speed"] += ((.11+.6*go+.34*bass)-v["speed"])*(1-np.exp(-b/.33))
    v["tread"] += b*v["speed"]
    clock = v["tread"]
    driver = -1 if n//8%2 else 1
    nod = np.sin(clock*1.59)
    step = np.exp(-k/.42)
    flare = max(np.exp(-v["snort"]/.38),.73*h.level)
    ring = np.exp(-v["note"]/.44)
    # The main horn changes shoulder in a short lunge each time the beat turns.
    left = bool(n//16%2) ^ bool(v["turn"] and act==3)
    twins = bool(second and (launch or act in (1,3))) ^ f.pad["twin"].active
    i,u,front = v["post"],v["up"],v["front"]
    strong = (v["left"]!=left) | twins
    w = np.where(front,1.,.16+.32*go).astype(np.float32)
    if s.opened<8 and not s.drops:
        w *= np.where(strong,1.,.24).astype(np.float32)
    # Stagger the two cheeks. The tiles separate from the gold underbody in flight.
    kick = np.where(v["left"]==v["foot"],step,.18*step)
    line = .25+.08*nod+.14*kick+.08*strong+.075*bass
    if act==2:
        line += .15*np.where(strong,nod,-nod)
    if launch:
        line += .13*np.sin(charge*3.14)*launch
    line = np.asarray(line,np.float32)
    # Shaking is in blocks, not grain. Adjacent squares leave in opposite directions.
    row = np.floor((u-line)*10.)
    away = (row.astype(int)%2)*2-1
    rattle = (np.sin(np.pi*min(1.,chop*1.31))*.083+.055*ring)*f.knob["rattle"]
    drift = away*(rattle+.16*gold)*np.where(v["left"]==v["turn"],1.,.48)
    tile = (u-line-drift)*10.
    filled = (abs(tile-np.rint(tile))<.37)&(abs(tile)<1.48+1.3*bass+.52*go)
    bead = (np.rint(tile).astype(int)+v["strip"]+n//8)%3==0
    mosaic(rgb,i,c["stone"],filled*~bead*w*(.62+.29*go+.22*e.crack))
    mosaic(rgb,i,c["coral"],filled*bead*w*(.74+.33*go))
    if gold:
        mosaic(rgb,i,c["gold"],(abs(u-line)<.21)*gold*w)
    # A kick stamps a horseshoe of coral around the nearest heel. A snare
    # throws a shell eye out of the head and it falls back into its socket.
    heel = abs(u-.06-.42*k)
    mosaic(rgb,i,c["coral"],(heel<.103)*w*go*max(0.,1-k))
    eye = u-line-.105-.26*np.sin(np.pi*min(1.,chop*1.26))
    mosaic(rgb,i,c["shell"],(abs(eye)<.044)*w*(.69+.41*e.crack)*(v["left"]==v["turn"]))
    j,d,top,depth = v["rail"],v["d"],v["top"],v["depth"]
    side = np.where(v["near"],1.,.34+.29*go).astype(np.float32)
    # A claw scuffs back, then digs in. A low growl widens the tracks into blocks.
    hoof = d*(1 if v["foot"] else -1)
    if act in (1,2):
        hoof = abs(d)*2-1
    skid = abs(hoof-.68+1.64*min(k,.84))
    stepper = ~top*(skid<.24+.21*go)
    mosaic(rgb,j,c["gold"] if gold else c["coral"],stepper*side*(.53+.45*go))
    ridge = (d+.13*driver*nod)*3.15
    bars = abs(ridge-np.rint(ridge))<.115+.094*bass
    mosaic(rgb,j,c["stone"],~top*bars*side*(.35+.53*bass))
    # The feather crest flexes down the back with each pitched chirp.
    curl = d*driver-.48*nod+.47*ring
    feather = abs(curl)<.21+.35*reed.level
    ribs = np.cos(curl*24)>.04
    mosaic(rgb,j,c["plume"],top*depth*feather*ribs*(.46+.49*go))
    crest = v["cross"] & (u>.88) & (v["left"]==bool(v["notes"]%2))
    mosaic(rgb,i,c["plume"],crest*w*(.26+.46*ring+.21*go))
    across = abs(d-(v["pitch"]*1.44-.72)*driver)
    mosaic(rgb,j,c["stone"],top*~depth*(across<.33+.21*go)*bars*side*(.54+.4*go))
    mosaic(rgb,j,c["shell"],top*~depth*(across<.18)*ring*side)
    if launch:
        # The horn punches through the front. Scattered stones come back down the flanks.
        rush = d-1.+min(charge,2.)*1.18
        mosaic(rgb,j,c["gold"],depth*(abs(rush)<.47)*launch)
        mosaic(rgb,j,c["stone"],top*bars*side*launch)
    rgb *= s.light*(1-.18*flare)
    # Four receding tiers with a solid ivory cap. Higher overtones tip the horn forward.
    reach = (.21+.17*bass+.14*flare+.08*h.pitch)*f.knob["tusk"]
    tip = np.minimum(.99,line+.1+reach*(.63+.37*strong))
    if launch:
        tip += (.97-tip)*launch*max(0.,1-charge*.34)
    tier = (tip-u)/max(.12,reach)*4
    horn = (tier>=0)&(tier<3.75)&(v["strip"]+tier>2.85)
    bright = front*(strong | (go>.64))*(.46+.57*flare+.2*launch)*s.hero_light
    mosaic(rgb,i,c["gold"],horn*bright)
    mosaic(rgb,i,c["shell"],((abs(tier)<.45)|(horn&(tier%1<.21)))*bright)
    rgb *= (.24+.76*np.clip(s.togo/8,0,1))*min(1.,.12+3.1*f.energy)
