"""Drive. A pair of cream headlights follows a road under eucalyptus.
The bass spreads the beams, kicks send white markers past the windows and
the lead steers through the trees. On the drop the car brakes hard, leans
and stops. A squat shadow with a bright eye waddles across the bumper.
It comes back with a joey, turns round, and finally stops to look at us."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Drive","artist":"Prunk","bpm":126.0,"seconds":239}
SWATCHES = {"gum":"#009365", "leaf":"#60d872", "lamp":"#ffe889",
            "white":"#fffbe5", "brake":"#fd2308", "fur":"#903a0f"}
KNOBS = {"steer": Knob(0,-.5,.5), "high beam": Knob(1,.52,1.55)}
PADS = {"wombat": Pad("fire","fur"), "hazards": Pad("toggle","brake")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    return dict(score=Score(), hero=Hero("lead",300,775), x=x,y=y,z=z,
                bumper=np.flatnonzero((y<-.76)&(z>.78)),
                lane=np.flatnonzero((y<-.81)&(abs(x)>.78)&(z<.78)),
                windows=np.flatnonzero(cube.posts),
                trees=np.flatnonzero((y>.78)&(z>-.82)),
                grain=a.lane.astype(np.float32), 
                outside=(abs(x)+abs(z)>1.9), clock=0., road=0., corner=0.,
                skid=99., kick=9., snap=9., note=9., rev=.0, start=0, 
                pitch=.5,  slip=0., side=1, count=0)


def lay(rgb,i,tone,v):
    j = np.flatnonzero(v>.01)
    rgb[i[j]] += v[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,775),skid=99., kick=9., snap=9., note=9.,
                 rev=0., start=0,   slip=0., count=0, road=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    v["skid"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop or f.pad["wombat"].pressed:
        v.update(skid=0., start=e.beats, count=v["count"]+1)
        if s.drop and f.track and f.track.phrase:
            v["count"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.19*s.span)
    age = v["skid"]
    act = (v["count"]-1)%4
    n = e.beats-v["start"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.27):
        v.update(note=0., pitch=h.pitch, side=-v["side"])
    aim = (v["pitch"]-.5)*.65+.13*v["side"]+f.knob["steer"]
    v["corner"] += (aim-v["corner"])*(1-np.exp(-b/.34))
    call = max(np.exp(-v["note"]/.42),h.level*.69)
    brake = min(1.,max(0.,(12-age)/3))
    stop = brake*min(1.,age/.84)
    go = max(s.drive,brake)
    v["rev"] += (e.rumble-v["rev"])*(1-np.exp(-b/.12))
    rev = v["rev"]
    hit = np.exp(-v["kick"]*3.2)
    snap = np.exp(-v["snap"]*2.85)
    # Dive onto the front suspension and rock twice. The low headlight
    # stays low on the verge until the crossing is clear.
    lean = -1 if act in (1,3) else 1
    tilt = lean*brake*(.25+.32*np.sin(7*age)*np.exp(-age*1.54))
    v["slip"] += (tilt-v["slip"])*(1-np.exp(-b/.13))
    steer = v["corner"]*(1-.82*stop)+v["slip"]
    v["road"] += b*(.17+.39*go+.25*rev+.53*hit)*(1-stop)
    road = v["road"]
    # Looking up, only strips of leaves catch light through the branches.
    i = v["trees"]
    x,z,strip = (v[k][i] for k in ("x","z","grain"))
    u = x+.52*z*(1-2*(n//16%2))
    tree = 1.12*u+.62*strip+.47*road+.08*np.sin(t*.6)
    if s.scene%2:
        tree = 1.43*abs(u-steer)-road*.46+.46*strip
    patches = abs(tree-np.rint(tree))
    wind = np.where(z>.78,1.,.09+.29*go*(x*lean>0))
    lay(rgb,i,c["gum"],(patches<.15)*wind*(.65+.40*go))
    lay(rgb,i,c["leaf"],(patches<.059)*wind*(.29+.64*call))
    # A cut in the canopy for each note. The clap flicks it shut like
    # a wiper and catches a green spray on the opposite side.
    glint = abs(x-steer-v["side"]*.34)
    lay(rgb,i,c["white"],(glint<.075+.14*call)*(z>.79)*(.18+.79*call))
    wiper = abs(x+v["side"]*(.84-2.32*min(.8,v["snap"])))
    lay(rgb,i,c["leaf"],(wiper<.30)*wind*max(0.,1-v["snap"])*.88)
    # The white posts approach in perspective. Each kick lifts a new
    # reflector. The stop turns them into two crooked red skid marks.
    i = v["windows"]
    x,y,z = (v[k][i] for k in "xyz")
    near = z>0
    line = y+.06+x*(.14*steer+.07)-.47*min(v["kick"],1.)
    post = (line<.16)&(line>-.36-.24*hit)
    face = np.where(near,1.,.075+.39*brake+.22*go*(x*v["side"]>0))
    lay(rgb,i,c["gum"],post*face*(.63+.28*rev))
    lay(rgb,i,c["white"],(abs(line-.08)<.068+.054*hit)*face*(.56+.44*hit))
    dip = -.32+.40*rev+.16*hit-.32*stop+x*v["slip"]
    lay(rgb,i,c["lamp"],(y<dip)*near*(y<-.41)*(.24+.27*call)*f.knob["high beam"])
    tail = abs(y-.34*x*lean-.17*np.sin(4*age))
    lit = brake if not f.pad["hazards"].active else max(brake,.42+.4*np.cos(t*np.pi))
    lay(rgb,i,c["brake"],(tail<.33+.18*rev)*face*lit*(.75+.35*hit))
    # Road beams run away along the bottom rails. A chain of narrow
    # white reflectors vanishes under the wheels as the car passes.
    i = v["lane"]
    x,z = v["x"][i],v["z"][i]
    width = .17+.32*rev+.22*hit
    cone = (.8-z)<(.23+width+x*steer)*f.knob["high beam"]
    stripe = z*(1.18+.4*(n//8%2))-road+.13*x
    lay(rgb,i,c["lamp"],cone*(.43+.28*go))
    lay(rgb,i,c["white"],(abs(stripe-np.rint(stripe))<.082)*(.31+.55*go))
    lay(rgb,i,c["brake"],(abs(z+.22)<.46)*lit*.84)
    # Two lamps and the road between. They suddenly overlap on the dip.
    i = v["bumper"]
    x,y = v["x"][i],v["y"][i]
    centre = .53-.23*stop+.06*np.sin(road*2)
    radius = abs(abs(x-.38*steer)-centre)
    beam = (.136+.14*rev+.10*hit+.36*brake)*f.knob["high beam"]
    fence = np.clip((beam-radius)*18,0,1)
    lay(rgb,i,c["lamp"],fence*(.52+.36*go))
    lay(rgb,i,c["white"],(radius<.06+.095*call)*(.37+.61*call))
    lay(rgb,i,c["brake"],(abs(x)>.77)*lit*(.62+.27*snap))
    rgb *= s.light*(.24+.76*max(0.,min(1.,s.togo/8)))
    # The unhurried walker interrupts all the bright strips. Only a
    # chestnut back, two short feet and the eye catch the headlights.
    if age<12 or s.togo<12:
        if age<12:
            along = (age-.15)/10.5
            if act==2:
                along = min(along*1.52,1.60-along*1.52)
                if age>5.68:
                    lean = -1
                    along = 1-along
            if act==3:
                along = min(.49,along*1.6)+max(0.,age-6.9)*.19
            centre = lean*(1.06-2.28*along)+.042*np.sin(age*5.4)
        else:
            centre = (.68+.19*min(1.,s.togo/8))*(-1 if v["count"]%2 else 1)
            lean = 1 if centre>0 else -1
        herd = [(centre,.294)]
        if act==1 and age<12:
            herd.append((centre+lean*.485,.136))
        for pos,size in herd:
            dx = lean*(x-pos)/size
            body = abs(dx)<1.
            rgb[i[body]] *= .025
            feet = abs(abs(dx)-(.47+.18*np.sin(t*5.4)))<.115
            lay(rgb,i,c["fur"],body*(.27+.32*feet+.24*v["outside"][i]+.14*hit)*s.hero_light)
            lay(rgb,i,c["white"],(abs(dx+.69)<.14)*(.79+.35*call)*s.hero_light)
    rgb *= min(1.,.12+3.2*f.energy)
