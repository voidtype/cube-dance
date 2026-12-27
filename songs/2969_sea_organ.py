"""A sea organ in drowned steps. Waves push up an indigo staircase and the singer
opens a pearl key in the pipes, answered in violet across the front. On the drop
the sea hangs from the ceiling and pours through the keys. Next the two banks
play upside down against one another, then the tides collide at the same key."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"The Siren - Bladerunner Remix", "artist":"Bungle, Ayah Marar", "bpm":175.0, "seconds":382}
SWATCHES = {"deep":"#1820ce","tide":"#005aff","pipe":"#8706ff","pearl":"#eadbff","song":"#fd49e6"}
KNOBS = {"tide":Knob(1.,.4,1.6), "echo":Knob(1.,.4,1.7)}
PADS = {"chord":Pad("fire","pearl"), "invert":Pad("toggle","pipe")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails)
    m = np.flatnonzero(cube.corners)
    # Lay out the keyboard by height, with three slightly different pipe lengths
    # on the parallel runs of the truss. The two floor channels feed its feet.
    u = np.clip(.5+y[i]*.616,0,1)
    lane = (np.abs(x[i])+np.abs(z[i])-1.84)*.34
    depth = abs(x[j])>abs(z[j])
    road = np.where(depth,z[j],x[j])*1.2
    return dict(hero=Hero("voice",310,1020),score=Score(),i=i,j=j,m=m,u=u,lane=lane,
                right=x[i]>0,near=z[i]>0,keys=np.minimum(7,(8*u).astype(int)),
                road=road,depth=depth,top=y[j]>0,face=(~depth)&(z[j]>0),side=x[j]>0,
                ct=y[m]>0,cf=z[m]>0,cr=x[m]>0,cross=cube.diagonals[m],
                reeds=np.zeros((2,8),np.float32),answer=[],note=9.,pitch=.5,
                kick=9.,clap=9.,clock=0.,low=0.,call=0,start=0,act=0,pour=0.)


def add(rgb,i,c,w):
    k = np.flatnonzero(w>.01)
    rgb[i[k]] += c*w[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,1020),answer=[],note=9.,pitch=.5,kick=9.,clap=9.,
                 clock=0.,low=0.,call=0,start=0,act=0,pour=0.)
        v["reeds"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops,pour=1.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not a or f.track.phrases[a-1].kind!="chorus")
                           for a,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n,act = e.beats-v["start"],v["act"]
    crash = np.clip((10-s.since)/2,0,1)
    go = max(crash,s.drive)
    flow = float(s.storm>.61 and act>0 and (go>.4 or s.since<14))
    v["pour"] += (flow-v["pour"])*(1-np.exp(-b/1.25))
    pour = max(v["pour"],crash)
    v["clock"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    t,k,a,low = v["clock"],v["kick"],v["clap"],v["low"]
    # Change the plumbing every eight bars. First rain, counterflow, then two
    # currents trying to meet. On the last chorus begin at the collision.
    mode = (s.scene+max(0,act-1))%3
    inverted = bool(pour>.51) ^ f.pad["invert"].active
    split = mode==1 and pour>.45
    both = mode==2 and pour>.45
    def reverse(right):
        return inverted ^ (right & split)

    # A sung interval lights a new key, a repeated syllable changes banks.
    # The answering pipe stays in tune even if the singer has moved on.
    reeds = v["reeds"]
    reeds *= np.exp(-b/(.67*f.knob["echo"]))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.25):
        v.update(note=0.,pitch=h.pitch,call=1-v["call"])
        key = int(np.clip(8*h.pitch,0,7))
        reeds[v["call"],key] = 1.
        v["answer"] = v["answer"][-5:]+[[.48,1-v["call"],key]]
    for q in v["answer"]:
        q[0] -= b
        if q[0]<=0:
            reeds[q[1],q[2]] = max(.74,reeds[q[1],q[2]])
    v["answer"] = [q for q in v["answer"] if q[0]>0]
    if f.pad["chord"].pressed or s.drop:
        reeds[:,(0,3,5,7)] = 1.
    idx = int(np.clip(v["pitch"]*8,0,7))
    if h.on:
        reeds[v["call"],idx] = max(.73*h.level,reeds[v["call"],idx])
    # Paired reservoirs along the floor. The kick drives a wedge to each end.
    # When gravity changes, the old floor is empty until the snare sends spray back.
    i,j,m = v["i"],v["j"],v["m"]
    u,r,front = v["u"],v["right"],v["near"]
    z,face,depth = v["road"],v["face"],v["depth"]
    wet = v["top"]==reverse(v["side"])
    swell = .16*np.sin(.56*t+z*2.8)
    coast = np.where(depth,(1-z)*.5,abs(z))
    mass = (.16+.31*low+.18*crash)*f.knob["tide"]
    wave = np.clip((mass+swell-coast)*16,0,1)
    thrust = np.abs(coast-1.1+1.35*k)
    add(rgb,j,c["deep"],wave*wet*(face|(depth & ((v['side']==n//8%2) | (crash>.3))))*(.53+.46*go))
    add(rgb,j,c["tide"],(thrust<.18)*wet*(face|depth)*max(0.,1-.81*k)*go)
    # A travelling break in the lip of the water, keeping a dark channel between banks.
    wake = abs(coast-.5-.33*np.sin(.8*t+v["side"]*1.6))
    add(rgb,j,c["pipe"],(wake<.16)*(~wet)*face*(.5+.35*low))
    spray = abs(coast-.94+1.31*a)
    add(rgb,j,c["song"],(spray<.14)*(~wet)*(face|depth)*max(0.,1-.92*a)*go)
    if crash:
        add(rgb,j,c["pipe"],(abs(z-.54*np.sin(s.since*2.4))<.34)*depth*crash)

    # Independent lengths for the pipes, quantised into eight steps in the build.
    sign = np.where(r,1.,-1.).astype(np.float32)
    height = np.where(reverse(r),1-u,u)
    tide = .115*np.sin(t*.65*sign+r*1.7)
    level = .14+.29*low+.12*go+tide+.14*e.thump+.08*crash
    level += v["lane"]+.07*(n//8%2)*sign
    level = level*(1-e.lift)+np.round(level*8)/8*e.lift
    if both:
        height = 2*np.minimum(u,1-u)
        level = .62+.28*e.thump+tide
    if s.since<1.6:
        level = .97-.42*s.since+tide
    flank = front | ((r==(n//8%2)) & (pour>.5))
    weight = np.where(front,1.,.53).astype(np.float32)*flank
    fill = np.clip((level-height)*28,0,1)
    slit = abs((u*8)%1-.5)
    holes = (slit<.27)
    add(rgb,i,c["deep"],fill*holes*weight*(.6+.36*go))
    add(rgb,i,c["pipe"],(abs(height-level)<.066)*weight*(.65+.26*low))
    # Snare shuts the lower keys and drives the air up through the rest.
    attack = abs(height-.09-a*1.1)
    add(rgb,i,c["song"],(attack<.104)*weight*max(0.,1-.77*a)*go)
    if pour>.04:
        flecks = (np.sin(17*height-5*t+12*v["lane"]+sign*1.8)>.36)
        add(rgb,i,c["tide"],flecks*(height>level)*weight*pour*(.45+.42*low))

        # A silver lip falls away from the ceiling. In counterflow the left
        # and right halves shear apart. On the final return two lips collide.
        drop = s.since%2
        edge = .08 + .97*min(1.,drop*.72)**1.48
        lag = edge-height
        foam = np.clip((.128-abs(lag))*25,0,1)
        tail = np.clip(1-lag/.48,0,1)*(lag>0)
        punch = max(crash,.68*e.thump)*max(0.,min(1.,(2-drop)*2))*pour
        add(rgb,i,c["tide"],tail*front*punch)
        add(rgb,i,c["pearl"],foam*front*punch*.84)

    # Inlets are violet crosses, alternating sides on the backbeat.
    inlet = v["ct"]==reverse(v["cr"])
    cross = v["cross"]
    add(rgb,m,c["pipe"],v["cf"]*inlet*(cross|(v["cr"]==n//2%2))*(.35+.58*low))
    add(rgb,m,c["tide"],v["cf"]*(~inlet)*(~cross)*(.78*e.crack+.30*crash)*go)
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0,1))*(1-.25*h.shine)
    # Each open mouth has a hot centre. The pitch is still legible in still water.
    key = reeds[r.astype(int),v["keys"]]*front*s.hero_light
    add(rgb,i,c["song"],key*(slit<.46))
    add(rgb,i,c["pearl"],key*(slit<.26)*1.24)
    voice = abs(z-.67*np.sin(.42*t)-.20*(2*v["pitch"]-1))
    add(rgb,j,c["pearl"],face*(~wet)*(voice<.11+.17*h.level)*(.36+.6*h.shine)*s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
