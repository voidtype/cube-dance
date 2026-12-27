"""Step One. A white boot searches down the gold ladder of a moon lander,
one rung per synth attack, and hangs above the dust. The first downbeat
leaves a ridged sole in the ash. Each kick plants another, the bass bends
the horizon and the snare kicks up a sheet of dust in low gravity. Later
the walker bounds clear over the roof and a second explorer answers."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Step One", "artist": "Xilent", "bpm": 175.0, "seconds": 334}
SWATCHES = {"foil": "#ffaf12", "gold": "#c87902", "sole": "#fff8db",
            "ash": "#828aa1", "earth": "#1653ff", "ice": "#83bbff"}
KNOBS = {"gravity": Knob(1.,.5,1.7), "stride": Knob(1.,.55,1.35)}
PADS = {"step": Pad("fire","sole"), "moonwalk": Pad("toggle","foil")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    grain = cube.rng.random(cube.n).astype(np.float32)
    sky = np.sqrt((x-.98)**2+(y-1.16)**2+(z+1.13)**2)
    post = cube.posts
    front = z>.96
    field = front | ((z>-.74)&(grain>.32)) | ((z<-.74)&(grain>.79)) | (sky<.61)
    select = np.flatnonzero(field)
    x,y,z,grain,sky,post,front = (arr[select] for arr in (x,y,z,grain,sky,post,front))
    corner,diag,rail = cube.corners[select],cube.diagonals[select],cube.rails[select]
    # A continuous measuring tape from the left foot up and round the
    # front hatch. The floor carries the same scale, flipped on the return.
    loop = np.where(post, np.where(x<0,1.15+y,5.75-y),
                    np.where(y>0,3.45+x,8.05-x)).astype(np.float32)
    i = np.flatnonzero(front & (post | (abs(x)<1.01) | corner))
    track = loop[i]
    flat = np.where(abs(x)<abs(z), x, z)
    steps = np.where(post,y,flat)
    rung = abs((y+.91)*4-np.rint((y+.91)*4))<.14
    foil = np.where(rung,.95,np.where((abs(x)>1.19)&(z>1.19),.42+.3*grain,0.))
    rings = [np.sqrt((x-sx*1.15)**2+(y-sy*1.15)**2+(z-1.15)**2)
             for sy in (-1,1) for sx in (-1,1)]
    # Keep live trigonometry off the long runs of the frame.
    return dict(sx=np.sin(2.2*x), cx=np.cos(2.2*x), ax=np.sin(1.67*x), bx=np.cos(1.67*x),
                select=select, canvas=np.zeros((len(select),3),np.float32),
                score=Score(), hero=Hero("lead",310,1410), x=x, y=y, z=z, i=i,
                front=front, foil=foil.astype(np.float32)*post*front, track=track,
                grain=grain, edge=steps, sky=sky, rings=rings, diag=diag,
                rim=corner, post=post, base=rail & (y<0), walk=0., target=0.,
                soles=[], beat=0, count=0, kick=9., clap=9., note=9., pitch=.5,
                dust=99., rung=0, fall=1.99, low=0., wind=0., step=0, hand=1, time=0.)


def add(rgb, tone, a):
    a = a.astype(np.float32,copy=False)
    for j in range(3):
        rgb[:,j] += a*tone[j]


def sole(layer, path, point, way, white, amber, pressure, width):
    # Thick heel, black instep, four raised cleats and a rounded toe.
    p = (path-point)*way
    p = (p-9.2*np.rint(p/9.2))/width
    if pressure>.59:
        layer[abs(p)<.72] = 0.
    heel = (p>-.55)&(p<-.30)
    tread = (p>-.18)&(p<.48)&(abs(p*5.6-np.rint(p*5.6))<.24)
    toe = (p>.49)&(p<.64)
    add(layer,white,(heel | tread | toe)*pressure)
    add(layer,amber,((p>-.31)&(p<-.22))*pressure*.8)


def render(f,out):
    v,c = f.state,f.colour
    rgb = v["canvas"]
    rgb.fill(0)
    if f.discontinuity:
        v.update(walk=0.,target=0.,soles=[],beat=0,count=0,kick=9.,clap=9.,note=9.,
                 dust=99.,rung=0,fall=1.99,low=0.,wind=0.,step=0,time=0.,hero=Hero("lead",310,1410))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    if s.drop:
        v.update(count=s.drops,beat=e.beats,dust=0.,step=0,soles=[],rung=0)
        if f.track and f.track.phrase:
            v["count"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.13*s.span)
    else:
        v["dust"] += b
    n, number = e.beats-v["beat"], v["count"]
    right = number in (2,3)
    age = v["dust"]
    surge = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,surge)
    walk = number and s.togo>8 and (s.calm<6 or surge)
    scene = (s.scene+number-1)%4
    if not number:
        drive *= .25+.75*min(1.,s.opened/42)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["wind"] += b*(.06+.39*low)*(-1 if n//8%2 else 1)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["hand"] *= -1
    k,a = v["kick"],v["clap"]
    v["note"] += b
    hit = h.note or (h.on and v["note"]>.27 and abs(v["pitch"]-h.pitch)>.18)
    if hit:
        if v["note"]>.69 or walk:
            v["rung"] = min(7,v["rung"]+1)
        v.update(note=0.,pitch=h.pitch)
    glint = max(h.level*.72,np.exp(-v["note"]/.41))
    x,y,z = v["x"],v["y"],v["z"]
    front, post, grain = v["front"],v["post"],v["grain"]
    i,path = v["i"],v["track"]
    boost = f.pad["step"].pressed
    # The lander stays behind as a glint of wrinkled foil. In the quiet
    # the astronaut tests one rung at a time, refusing the last step.
    face = -1 if (number%4 in (0,3)) else 1
    togo = min(1.,max(0.,s.togo/18))
    remaining = max(.055,min(1.,1-v["rung"]*.119,togo))
    if not walk and s.calm>8 and s.togo>28 and v["rung"]>=7:
        v["rung"] = 0
    v["fall"] += (.15+1.8*remaining-v["fall"])*(1-np.exp(-b/.24))
    leg = (x*face>0)
    side = leg if not walk else (leg | (n//16%2==1))
    foil = v["foil"]*side*(.84 if not walk else .43+.31*e.crack)
    add(rgb,c["foil"],foil)
    # Earth seen above the hatch, with a knife edge of sunlight.
    d = v["sky"]
    add(rgb,c["earth"],(d<.59)*(x>.96)*(.48+.4*h.level))
    add(rgb,c["ice"],(abs(d-.45)<.055)*(x>.96)*(.34+.38*glint))
    # A flat lunar plain. Its ridges flex with the low end. At full
    # weight successive contours climb the legs in long low-gravity arcs.
    sw,cw = np.sin(v["wind"]),np.cos(v["wind"])
    ridge = y+.89-.24*(v["sx"]*cw+v["cx"]*sw)-.31*low
    dunes = np.where(post, ridge, v["edge"]-.29*v["wind"])
    u = dunes*(1.7+.5*(n//16%2))
    bars = abs(u-np.rint(u))<.074+.066*low
    horizon = (post & (y<-.16+.91*low)) | v["base"]
    add(rgb,c["gold"],bars*horizon*(.26+.68*drive)*(front | (z>-.74) | (scene==2)))
    ash = (grain>.68)&v["base"]&(z>-.65)
    add(rgb,c["ash"],ash*(.39+.16*low))
    # The first footprint sends a slowly expanding dust ring past all
    # four walls. Each later landing repeats it on a smaller scale.
    if age<10:
        for j in ([int(right),1-int(right)] if number>=3 else [int(right)]):
            d = v["rings"][j]
            dist = d-.28-3.79*(1-np.exp(-age*.22))
            add(rgb,c["ash"],(dist<.06)*(dist>-.47)*(grain>.53)*surge*.94)
            add(rgb,c["foil"],(abs(dist)<.105)*surge*.9)
    if k<1.45:
        origin = (v["step"]%2) + 2*int(scene==2 and walk)
        radius = .24+1.98*k
        band = abs(v["rings"][origin]-radius)
        add(rgb,c["foil"],(band<.24)*drive*max(0.,1-k/1.45))
        add(rgb,c["ice"],(band<.074)*drive*.62)
    # Snare plumes fly up one side and hang weightless at the apex.
    if a<2.6:
        jump = min(1.,a*f.knob["gravity"]*.65)
        altitude = -1.09+2.21*jump*(2-jump)
        dust = y-altitude+.26*x*v["hand"]+.17*z
        plume = (abs(dust)<.19+.21*grain)&(x*v["hand"]>0)
        add(rgb,c["ash"],plume*(grain>.5)*drive*max(0.,1-a/2.6))
        add(rgb,c["ice"],plume*(abs(dust)<.08)*drive*.73)
    if walk:
        # A note changes the length of a bound and sketches a new gold
        # visor on the opposite post. A kick commits the boot to the ground.
        waypoint = (1 if n//8%2 else -1)*(.78-1.54*v["pitch"])
        visor = (abs(y-waypoint)<.13+.12*glint)&front&post
        add(rgb,c["foil"],visor*(.59+.41*glint))
        add(rgb,c["sole"],visor*(abs(y-waypoint)<.066)*glint)
        # A moving belt of blue-black sky, interrupted by stars on the hats.
        terminator = y+.52*(v["ax"]*cw+v["bx"]*sw)-.48*z
        add(rgb,c["earth"],(abs(terminator)<.13+.13*low)*(~v["rim"] | v["diag"])*drive)
        add(rgb,c["ice"],(grain>.94)*(y>.97)*min(1.,e.air*2.8))
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    layer = np.zeros((len(i),3),np.float32)
    reverse = -1 if f.pad["moonwalk"].active else 1
    for mark in v["soles"]:
        mark[0] += b
    v["soles"] = [m for m in v["soles"] if m[0]<4.2]
    if s.drop or boost or (walk and e.kick and age>.8):
        if s.drop:
            v["target"] = 7.47 if right else 8.63
            v["walk"] = v["target"]
        else:
            v["step"] += 1
            stride = (.84+.59*v["pitch"])*f.knob["stride"]
            if scene==0:
                v["target"] = (7.47,8.63)[v["step"]%2]
            elif scene==1:
                v["target"] += reverse*stride
            elif scene==2:
                v["target"] = (3.,7.46,3.93,8.67)[v["step"]%4]
            else:
                v["target"] -= reverse*stride*1.62
        v["soles"] = v["soles"][-2:]+[[0.,v["target"],reverse]]
    for old,at,way in v["soles"]:
        sole(layer,path,at,way,c["sole"],c["foil"],1.02*np.exp(-old/2.18),1.)
    if not walk:
        boot = v["fall"]+.03*np.sin(t*2.4)
        pos = boot if face<0 else 6.9-boot
        sole(layer,path,pos,face,c["sole"],c["foil"],.67+.32*glint,.69)
    else:
        v["walk"] += (v["target"]-v["walk"])*(1-np.exp(-b/.22))
        flight = min(1.,k*f.knob["gravity"])
        pos = v["walk"]+4*flight*(1-flight)*(.37+.62*v["pitch"])*reverse
        if age>.86 and .07<flight<.94:
            sole(layer,path,pos,reverse,c["foil"],c["sole"],.58+.29*glint,.78)
        if number>=3:
            sole(layer,path,6.9-pos,-reverse,c["ice"],c["foil"],.68,.83)
    if v["soles"] and walk:
        # Keep the latest imprint cut clear of the regolith.
        offset = path-v["soles"][-1][1]
        foot = abs(offset-9.2*np.rint(offset/9.2))<.66
        rgb[i[foot]] *= .075
    rgb[i] += layer*s.hero_light*(.4+.6*min(1.,max(0.,s.togo/6)))
    out[v["select"]] += rgb*min(1.,.25+f.energy*3.5)
