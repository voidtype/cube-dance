"""Hunting truffles before breakfast. A pink snout sniffs on the hats,
following an amber scent which keeps going cold. The growl of the bass
pulls its nose down into the dirt. At the drop it digs, kicking clods up
all four posts. The snare shaves a marbled slice off the black truffle.
The next find is a pair and the last one rolls all the way over the roof."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Found it","artist":"InsideInfo","bpm":172.0,"seconds":265}
SWATCHES = {"rose":"#ff297d","flush":"#ff9cae","mist":"#7d9eac",
            "loam":"#9f360c","amber":"#ff820f","cream":"#ffebc9"}
KNOBS = {"sniff":Knob(1,.35,1.65), "clods":Knob(1,.55,1.45)}
PADS = {"dig":Pad("fire","amber"), "shave":Pad("fire","cream")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # One continuous hunting ground from the left post under the stage
    # to the right post. Carry the nose around the elbows of the truss.
    front = (z>.74) & (y<.74)
    i = np.flatnonzero(front)
    track = np.sign(x[i])*(np.minimum(abs(x[i]),.89)+np.maximum(y[i]+.89,0))
    post = np.flatnonzero(cube.posts)
    high = np.flatnonzero(cube.rails & (y>0))
    low = np.flatnonzero(cube.rails & (y<0))
    cross = abs(x)<abs(z)
    u = np.where(cross,x,z)
    trim = np.flatnonzero(cube.corners)
    # Curving veins seen through successive parallel cuts in a solid.
    warp = 2.6*x+1.4*z+1.1*np.sin(7*y+3*z)+.65*np.sin(13*x-4*z)
    vein = 10*y-4*x+5*z+warp+1.6*np.sin(5*x+5*y+2*z)
    rind = .034*np.sin(37*y+11*x)+.052*np.cos(22*z-18*x+3*y)
    soil = np.sin(13*u+2*np.sin(4*x+8*z))+.48*np.sin(35*u+5*y)
    return dict(hero=Hero("bass",55,235), score=Score(), i=i, track=track,
                outer=y[i]<-.88, post=post, high=high, low=low, trim=trim,
                x=x,y=y,z=z,u=u,cross=cross,soil=soil,vein=vein,rind=rind,
                fine=cube.rng.random(len(y)).astype(np.float32),
                row=(cube.xyz[post,1]*.5+.5).astype(np.float32),
                dirt=cube.rng.uniform(.63,1.23,4).astype(np.float32),
                which=(x[post]>0).astype(int)+2*(z[post]<0).astype(int),
                tick=0.,nose=-.18, trail=-.3, bend=1., pace=0.,sniff=0.,age=9.,
                beat=9.,snap=9., dig=99., turn=0, start=0, hot=0., shards=[], lowpass=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",55,235), nose=-.18,trail=-.3,age=9.,beat=9.,snap=9.,
                 dig=99.,turn=0,start=0,hot=0.,shards=[],manual=9.,sniff=0.,lowpass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for name in ("tick","age","beat","snap","dig"):
        v[name] += b
    if s.drop or f.pad["dig"].pressed:
        v.update(dig=0.,start=e.beats,shards=[],turn=s.drops)
        if s.drop and f.track and f.track.phrase:
            v["turn"] = sum(ph.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                            for k,ph in enumerate(f.track.phrases) if ph.time<=(f.track.elapsed or 0))
    a = v["dig"]
    n = e.beats-v["start"]
    flip = n//8%2
    twins = v["turn"] in (2,4)
    act = (s.scene+v["turn"])%4
    go = max(s.drive,min(1.,max(0.,10-a)))
    found = a<10 or (s.storm>.6 and s.drive>.46 and s.drops>0)
    if e.kick or a==0:
        v["beat"] = 0.
        if go>.35:
            v["shards"] = v["shards"][-2:]+[[0.,.72+.39*e.rumble,int(flip)]]
    v["manual"] = 0. if f.pad["shave"].pressed else v.get("manual",9.)+b
    if e.snap or f.pad["shave"].pressed:
        v["snap"] = 0.
        v["bend"] *= -1
    if h.note:
        v["age"] = 0.
        v["pace"] += .34+.27*h.pitch
    v["sniff"] = max(v["sniff"]*np.exp(-b/.18),min(1.,2.7*e.air))
    v["lowpass"] += (max(h.level,e.rumble)-v["lowpass"])*(1-np.exp(-b/.16))
    bass = v["lowpass"]
    snort = np.exp(-v["age"]/.42)
    k,snap = v["beat"],v["snap"]
    t = v["tick"]
    x,y,z,u = v["x"],v["y"],v["z"],v["u"]
    p,r,l,j = v["post"],v["high"],v["low"],v["trim"]
    # Double back after a false trail. The note changes the target but
    # the nose and the lingering scent have different inertia.
    v["pace"] += b*(.27+.39*go)
    aim = (.69+.54*bass)*np.sin(v["pace"]+.39*np.sin(.94*t))
    if found:
        aim = (1.08+.56*h.pitch)*np.cos(.67*v["pace"])
    v["nose"] += (aim-v["nose"])*(1-np.exp(-b/.24))
    nose = v["nose"]+.086*np.sin(5.4*t)*v["sniff"]*f.knob["sniff"]
    v["trail"] += (nose-v["trail"])*(1-np.exp(-b/1.47))
    warm = .5+.5*np.sin(.31*t+1.9*h.pitch)
    v["hot"] += (max(warm,e.lift)-v["hot"])*(1-np.exp(-b/.64))
    # Broken soil underfoot, pushed aside at the point of impact.
    d = abs(u[l]-.52*v["trail"]*np.sign(z[l]))
    ground = (v["soil"][l]>.26) & (d>.15+.28*snort)
    rgb[l[ground]] = c["loam"]*(.51+.33*go+.26*bass)
    furrow = abs(d-(.09+.97*min(1.,k)))<.21
    rgb[l[furrow]] = c["amber"]*(.28+.63*go)*max(0.,1-k)
    # The scent clings to the damp corners. A beat sends a bank of mist
    # skidding away from the animal, curling up one post after the other.
    mist = .23+.11*np.sin(3*x[p]+.45*t+z[p])+.14*e.thump
    vapour = abs(v["row"]-mist+.045*v["soil"][p])
    warmth = v["hot"] if found else v["hot"]**3*.76
    shade = c["mist"]*(1-warmth)+c["amber"]*warmth
    trail = (vapour<.122)&((z[p]>0) | (go>.52))
    rgb[p[trail]] = shade*(.34+.28*go)*(1-.53*vapour[trail,None]/.122)
    scent = (y[j]<0)&(z[j]>0)&(x[j]*nose<0)&(v["fine"][j]<.65)
    rgb[j[scent]] = shade*(.55+.3*snort)
    # Clods launched from the floor. Different masses, same gravity.
    # The bass loosens larger chunks. Leave a dark channel behind each one.
    for shot in v["shards"]:
        shot[0] += b
        q = shot[0]
        speed = v["dirt"][v["which"]]
        height = (1.94*speed*shot[1]*q-.99*q*q)*f.knob["clods"]
        if shot[2]:
            height = (2.02*shot[1]*q-(.82+.27*speed)*q*q)*f.knob["clods"]
        delta = v["row"]-height+v["rind"][p]*.55
        clod = (abs(delta)<.057+.074*bass) & (v["fine"][p]>.14)
        light = min(1.,max(0.,2.4-q))*go*(1. if found else .67)
        rgb[p[clod]] = c["loam"]*1.48*light
        edge = clod & (delta>.046)
        rgb[p[edge]] = c["amber"]*light
    v["shards"] = [shot for shot in v["shards"] if shot[0]<2.4]
    # At the find, turn the knobbly truffle over one front corner.
    # A cut is a moving plane through the skin. Only the exposed veins
    # are cream. The second find splits in two and rolls opposite ways.
    if found or (v.get("manual",9.)<.85):
        side = v["bend"] if act!=3 else 1-2*flip
        roll = min(1.,a*.59) if a<2 else .5+.5*np.sin(.75*t)
        cy = -.94+1.82*roll if found else .81
        cx = .93*side
        if v["turn"]>=5 or (found and n//16%2 and act==1):
            cy,cx = .94,.89*np.sin(1.04*t)
        dx = (abs(x) if twins else x)-(abs(cx) if twins else cx)
        dist = np.sqrt(dx*dx+(y-cy)**2+(z-.91)**2)+v["rind"]
        radius = (.57+.2*bass+.14*snort+.16*(a<8))*(.85 if twins else 1.)
        near = np.flatnonzero(dist<radius)
        shell = dist[near]
        meat = np.sin(v["vein"][near]+2.4*min(1.,snap*1.6)+.4*t)
        slices = abs(meat)<.24+.23*e.crack+.12*(a<8)
        rgb[near] = c["loam"]*((shell>radius-.094)*.99+.048)[:,None]
        rgb[near[slices]] = c["cream"]*(.60+.17*e.crack+.094*(a<8))
    # Snare throws the fresh shaving over the roof, thin end curling back.
    q = min(1.,snap*1.28)
    razor = abs(u[r]-v["bend"]*(1.14-2.26*q))
    peel = (razor<.24+.09*go)&((z[r]>0) | ~v["cross"][r])
    if found:
        rgb[r[peel]] = c["cream"]*(1-q*q)*(.39+.39*go)
    else:
        # The air above the earth is cold. A clap sends a long wisp
        # across the front lintel, then it curls away down the sides.
        wisp = (razor<.46) & (v["fine"][r]<.55) & ((z[r]>0) | ~v["cross"][r])
        rgb[r[wisp]] = c["mist"]*(1-q*q)*(.43+.23*go)
        haze = (y[j]>0)&(z[j]>0)&(x[j]*v["bend"]>0)&f.cube.diagonals[j]
        rgb[j[haze]] = c["mist"]*(.27+.32*e.crack)
    if found:
        stripe = abs(np.sin(5*u[r]+2*np.sin(2*u[r]+.8*t)+.9*t))
        curl = (stripe<.24+.28*bass)&(v["fine"][r]>.16)
        rgb[r[curl]] += c["amber"]*(.62+.34*snort)
        # The last slice catches in the front lacing.
        cap = (z[j]>0)&(y[j]>0)&((x[j]*v["bend"]<0)|twins)&f.cube.diagonals[j]
        rgb[j[cap]] += c["cream"]*(.52+.21*e.crack)
    rgb *= s.light*(.23+.77*min(1.,s.togo/8))
    # Two actual dark nostrils. A pale rim wrinkles on the hats, and the
    # entire snout widens and digs into the trail on each growl.
    i = v["i"]
    gap = abs(v["track"]-nose)
    radius = .32+.15*bass+.10*snort
    holes = abs(gap-.41*radius)<(.05+.037*v["sniff"])*f.knob["sniff"]
    pink = gap<radius
    rim = pink & ((gap>radius-.054) | (~v["outer"] & (gap<.06)))
    rgb[i[pink]] = c["rose"]*(.77+.41*snort)*s.hero_light
    rgb[i[rim]] = c["flush"]*(.67+.18*v["sniff"])*s.hero_light
    rgb[i[holes & pink]] = 0
    rgb *= min(1.,.21+3.5*f.energy)
