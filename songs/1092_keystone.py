"""Two masons answer each other across a timber former. Every syllable sets a honey stone,
its higher notes reaching further up the curve. The kick seats the feet, bass loads the arch
and the snare shakes sawdust from the supports. At the chorus the keystone seats, the timber
falls away and an apricot ripple runs to both feet. Later arches carry the sound into depth,
or let a voice through a single opening where the crown used to be."""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "So Right", "artist": "BCee feat. Darrison, BCee, Darrison", "bpm": 172.0, "seconds": 291}
SWATCHES = {"honey": "#ffc238", "clay": "#bb3914", "apricot": "#ff7844", "pearl": "#fff4c1",
            "timber": "#87421a", "shade": "#6b4162"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Distance following the arch, from either foot to the centre of the lintel.
    # Bevel the joints through the thickness of the truss towards a common centre.
    curve = np.arctan2(y+.25,np.abs(x)+.0001)
    height = np.where(y>.76, 2.1+1-np.abs(x), 1+y)
    length = .65*height+.35*(curve+.66)*1.38
    front = np.flatnonzero((z>.75) & (g.post | (y>.75)))
    u = np.clip(length[front]/3.09,0,1)
    stone = np.minimum(8,(u*9).astype(int))
    bevel = u*9-stone
    face = np.where(z[front]>.91,1.,.54)
    # One wooden rib behind each leg, resting on a long sole plate.
    frame = np.flatnonzero((g.post & (z>.75) & (np.abs(x)<.85)) |
                           (cube.rails & (y>0) & (np.abs(z)<.76)))
    foot = np.flatnonzero((z>.75) & (y<-.75))
    return dict(g=g, score=Score(), singer=Hero("voice",285,590), front=front, u=u,
                stone=stone, bevel=bevel, side=np.sign(x[front]), face=face,
                foot=foot, floor=np.abs(x[foot]), frame=frame, timber=height[frame],
                tie=np.flatnonzero(cube.rails & (np.abs(z)<.76)), rise=np.array([1.3,.6]),
                reply=np.zeros((2,9)), hits=[], beat=0., kick=9., snare=9., turn=0, last=8.,
                load=0., swing=0., start=0, level=0., stage=0.)


def render(f, rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(singer=Hero("voice",285,590),hits=[],kick=9.,snare=9.,last=8.,
                 stage=0.,start=0,turn=0,level=0.)
        w["rise"][:] = [1.3,.6]
        w["reply"].fill(0.)
    h,g = w["singer"],w["g"]
    s = w["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        w["start"] = e.beats
        w["rise"][:] = 8.
        w["hits"] = []
    n = e.beats-w["start"]
    line, mirror, act = n//8%2,n//16%2,(n//32+s.drops)%4
    w["beat"] += dt
    w["kick"] = 0 if e.kick else w["kick"]+dt
    w["snare"] = 0 if e.snap else w["snare"]+dt
    w["last"] += dt
    w["stage"] += dt
    w["load"] += (e.rumble-w["load"])*(1-np.exp(-dt/.24))
    drop = np.clip((13-s.since)/5,0,1)
    go = max(s.drive,drop)
    building = min(1.,w['stage']/56) if not s.drops else 1.
    go *= .32+.68*building
    w["level"] += (go-w["level"])*(1-np.exp(-dt/1.3))
    play = max(drop,w["level"])
    bass = w["load"]
    w["swing"] += dt*(.6+play*.4)
    # The vocal sets a block and sends the next answer towards the opposite springing.
    w["reply"] *= np.exp(-dt/1.34)
    if h.note and w["last"]>.23:
        j = w["turn"] = 1-w["turn"]
        w["last"] = 0.
        w["rise"][j] = min(8.,w["rise"][j]+.39)
        k = min(int(w["rise"][j]), int(1+7*h.pitch), 7)
        w["reply"][j,k] = 1.
        w["hits"] = w["hits"][-2:]+[[0.,2*j-1,(k+.5)/9]]
    if s.calm>6 and s.drops and s.togo>16:
        w["rise"][:] = np.maximum(2.4,w["rise"]-dt*.48)
    if e.beat:
        w["rise"][line] = min(8.,w["rise"][line]+.23)
    idx,u,block,side = w["front"],w["u"],w["stone"],w["side"]
    half = (side>0).astype(int)
    lip = w["bevel"]
    limit = np.maximum(w["rise"][half], 1.6+5.7*play)
    limit = np.maximum(limit,8*np.clip((32-s.togo)/24,0,1))
    limit = np.minimum(limit,1.35+building*6.65+side*.40*(1-building))
    placed = np.clip(limit-block,0,1)*(block<8)
    live = min(1.,.18+3*f.energy)
    shade = .38+.62*np.clip(s.togo/8,0,1)
    def add(ids, colour, level):
        for k in range(3):
            rgb[ids,k] += colour[k]*level

    # A ribbon of light walks the joints under compression. Alternate springings take the load.
    apex = np.abs(1-(w["swing"]*.25)%2)
    if act==1:
        apex = (apex+side*.27)%1.
    elif act==2:
        apex = np.where(side>0,1-apex,apex)
    elif act==3:
        apex = .48+.36*np.sin(w["swing"]*.77+side*1.2)
    stress = np.clip(1-np.abs(u-apex)/(.22+.13*bass),0,1)
    gap = .265-.085*drop+.055*np.sin(w["beat"]*.76+block*1.3)
    course = (lip>gap)&(lip<.94)
    heat = w["reply"][half,block]
    weight = (.21+.23*play+.45*stress+.24*drop)*w["face"]
    if not drop:
        weight *= np.where((block+line)%3==0,.35+.48*bass,1.)
    add(idx,c["apricot" if s.drops else "honey"],course*placed*weight)
    add(idx,c["clay"],placed*(lip<.052)*(.27+.37*play))
    # Scaffolding pulls out from the top, falling clear of the new span.
    fidx = w["frame"]
    release = np.clip(1-s.since/2.7,0,1) if s.drops else 1.
    brace = max(release,1-play if s.since>16 else 0.)
    add(fidx,c["timber"],(w["timber"]<3.22*brace)*(.81 if not s.drops else .53)*((g.z[fidx]>.75)&(g.y[fidx]<.42)))
    kick = w["kick"]
    base = w["floor"]
    # Two broad footings spread inwards as the sub loads them.
    add(w["foot"],c["clay"],(base>.79-.39*bass)*(.41+.4*play)*(~g.corner[w['foot']] | f.cube.diagonals[w['foot']]))
    if kick<1.45:
        seat = np.clip(1-np.abs(u-kick*.76)/.24,0,1)
        add(idx,c["honey"],seat*(.54+.42*play)*(1-.40*kick))
        add(w["foot"],c["apricot"],(np.abs(base-(1-kick))<.32)*(.8-.44*kick))
    snap = w["snare"]
    tie = w["tie"]
    if snap<1.65:
        stream = 1-g.z[tie]-snap*1.38
        if mirror:
            stream = 1+g.z[tie]-snap*1.38
        chips = (np.abs(stream)<.435)*(g.grain[tie]>.28)
        add(tie,c["honey"],chips*(1-snap*.48)*(.46+.46*play))
        add(idx,c["pearl"],(np.abs(1-u-snap*.77)<.12)*course*(.38+.27*go))
    if s.drops>=2 and play>.45:
        # A second bay of the arcade picks up each returning note.
        shadow = np.abs(g.z[tie]-np.cos(w["swing"]*.84+g.x[tie]*1.9))
        add(tie,c["shade"],(shadow<.34)*(.64+.3*bass))

    # The last stone arrives from the inner chord. Each drop seats it differently.
    if s.drops:
        key = (block==8) & (g.y[idx]>.96-.24*min(1.,s.since*2))
        add(idx,c["honey"],key*(.37+.41*play+.39*drop))
        if drop:
            fall = s.since*.61
            pulse = np.abs((1-u) - (fall if s.drops%2 else np.abs(1-fall)))
            add(idx,c["pearl"],(pulse<.22)*course*.64)
            if s.drops==1:
                add(tie,c["apricot"],(np.abs(g.z[tie]-np.cos(s.since*1.36))<.34)*.72*drop)
            else:
                # A pair of flying buttresses. Launch from opposite feet on alternate beats.
                echo = (s.since+.5*(g.x[tie]>0)+.75*(g.y[tie]>0))%2
                arch = np.abs(g.z[tie]-(1-echo))
                add(tie,c["honey"],(arch<.38)*.76*drop)
                back = np.flatnonzero(g.corner & (g.z<0) & (g.y>0) & f.cube.diagonals)
                add(back,c["apricot"],(.5+.44*np.sin(s.since*np.pi+g.x[back]*1.6))*drop)
                notch = np.abs(u-(.52+.32*np.cos(s.since*1.57+side*1.57)))
                rgb[idx[notch<.10]] *= .09
    rgb *= (.66+.19*play+.19*drop)*live*shade*s.light
    # Each sung note sends a pale echo over the crown and down the other leg.
    glow = heat*course
    for hit in w["hits"]:
        hit[0] += dt
        age,sign,origin = hit
        along = np.where(side==sign,u,2-u)
        trail = (origin+age*(.58+.32*play))-along
        voice = np.clip(1-np.abs(trail)/.18,0,1)*np.clip((2.7-age)*.85,0,1)
        glow = np.maximum(glow,voice*(lip>.1))
    w["hits"] = [a for a in w["hits"] if a[0]<2.7]
    add(idx,c["pearl"],glow*(.78+.4*h.level)*live*shade*s.hero_light)
    # A chisel cuts through even a bright reflection. Leave the central wedge open
    # until it has a key, then close the joint only while it is carrying the load.
    dark = ((lip<gap)&(lip>.052) | (lip>.94)) & (block<8) & ~g.corner[idx]
    rgb[idx[dark]] *= .035
    if not s.drops:
        rgb[idx[block==8]] *= .018
        rgb[idx[block>limit+.6]] *= .07
    elif not drop and act==2:
        rgb[idx[block==8]] *= .1+.8*h.shine
    # Split light and shadow on alternate voussoirs, changing hands every two bars.
    off = ((block+half+line)%3==0)&(stress<.4)&(glow<.23)&(block<8)
    if not drop:
        rgb[idx[off]] *= .13
        rgb[idx[g.corner[idx] & ~f.cube.diagonals[idx] & (side==(-1 if line else 1))]] *= .08
