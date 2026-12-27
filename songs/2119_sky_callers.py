"""Four to the Floor. The four corners of the square dance hold up the night.
A different boot stamps each beat, the bass bends knees and a clap opens
four palms. The caller sings in four gold steps along the front of the sky.
The dancers crouch and toss the blue lid. It hangs, shedding stars, then
lands on four level hands. On the second throw the two halves trade places."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Four to the Floor - Thin White Duke Mix", "artist": "Starsailor", "bpm": 122.99, "seconds": 490}
SWATCHES = {"sky":"#1939ff", "star":"#f5eaff", "call":"#ffbe1b", "rust":"#e44220",
            "slate":"#5392cd", "bottle":"#00af74", "bone":"#ffdb94"}
KNOBS = {"knees":Knob(1,.25,1.5), "stars":Knob(1,.25,2)}
PADS = {"toss":Pad("fire","sky"), "bow":Pad("hold","call")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Front left, rear left, front right, rear right.
    who = ((x>0)*2+(z<0)).astype(int)
    rail = np.where(abs(x)>abs(z),z,x)
    top = np.flatnonzero((cube.rails|cube.corners)&(y>0))
    feet = np.flatnonzero((cube.rails|cube.corners)&(y<0))
    post = np.flatnonzero(cube.posts)
    return dict(score=Score(), hero=Hero("voice",490,1230), post=post, y=y[post],
                who=who[post], top=top, front=z[top]>.74, span=rail[top],
                trim=abs(y[top])>.92, dust=cube.rng.random(len(top)).astype(np.float32),
                foot=feet, boot=who[feet], step=1-abs(rail[feet]), face=z[feet]>.74,
                lace=cube.diagonals[feet], clock=0., first=0, age=99., hand=9., toe=9.,
                word=9., calls=0, order=0, kick=np.zeros(4), low=0., last=0, split=False)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",490,1230),clock=0.,first=0,age=99.,hand=9.,toe=9.,
                 word=9.,calls=0,order=0,low=0.,last=0,split=False)
        v["kick"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["clock"] += b
    v["age"] += b
    v["toe"] += b
    v["hand"] = 0. if e.snap else v["hand"]+b
    v["word"] += b
    if s.drop:
        v.update(first=e.beats,order=0)
    n = e.beats-v["first"]
    act, partners, mirror = n//32%4, n//16%2, n//8%2
    if s.drop or f.pad["toss"].pressed or (s.storm>.72 and e.beat and n%64==48):
        v.update(age=0.,split=s.drops%2==0 if s.drop else bool(partners))
    age,t = v["age"],v["clock"]
    launch = min(1.,max(0.,(10-age)/2))
    go = max(launch,s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    bass = min(1.,v["low"])
    clash = max(0.,1-v["hand"]*1.65)
    v["kick"] *= np.exp(-b/.48)
    if e.kick or s.drop:
        v["toe"] = 0.
        v["last"] = ((0,1,2,3),(2,0,3,1),(0,3,2,1),(2,1,0,3))[act][v["order"]%4]^ (2*mirror)
        v["kick"][v["last"]] = 1.
        v["order"] += 1
    if h.note or (h.on and abs(h.pitch-v.get("pitch",0))>.19 and v["word"]>.32):
        v.update(word=0.,calls=v["calls"]+1,pitch=h.pitch)
    voice = max(.81*h.level,np.exp(-v["word"]/.52))
    # A high pass, a pause at the apex, then the weight lands.
    crouch = max(float(f.pad["bow"].held),max(0.,1-s.togo/12))
    airborne = min(1.,max(0.,age/.86))*(1-min(1.,max(0.,(age-4)/1.55))**2)
    catch = max(0.,1-abs(age-5.65)*2.4)
    group = np.arange(4)
    phase = np.array([[0,1,2,3],[0,2,0,2],[1,3,3,1],[3,1,0,2]])[act]
    sway = np.sin(np.pi*(t+phase)/2)*(.09+.16*go)
    dip = v["kick"]+.45*v["kick"][group^2] if partners else v["kick"]
    knees = f.knob["knees"]*(.29*dip+.16*bass)*go
    palms = .46+sway-knees-.52*crouch+.18*clash
    if age<7:
        split = (.32*np.cos(np.pi*age/2)*np.sign(group-1.5) if v["split"] else np.zeros(4))
        palms = .45+.28*airborne-.29*catch+airborne*split
    body = np.clip(palms,-.45,.82)
    i,u,y = v["post"],v["who"],v["y"]
    d = body[u]-y
    tones = np.array([c["rust"],c["slate"],c["bottle"],c["bone"]])
    # Coloured tunic, dark belt and a separate bright palm. They exchange
    # coats by crossing diagonally when the two halves of the sky pass.
    swap = (2 if v["split"] and age>=2 else 0) ^ partners
    coat = (d>.20)&(d<.56+.14*bass)&(abs(d-.49)>.044)
    weight = np.where(u%2==0,1.,.64)*(.34+.53*go+.23*dip[u])
    rgb[i[coat]] = tones[u[coat]^swap]*weight[coat,None]
    grip = abs(d)<.065+.083*clash+.04*launch
    rgb[i[grip]] = c["bone"]*(.45+.53*max(clash,go))
    # Four sections of the sky come down to meet the palms. A clap
    # throws a second row of stars down the uprights.
    lid = abs(d+.18+.16*airborne)<.09+.08*go
    rgb[i[lid]] = c["sky"]*(.55+.40*go)
    if v["hand"]<.85 or launch:
        line = abs(y-.78+1.75*(v["hand"] if v["hand"]<.85 else (age*.7)%1))
        rgb[i[line<.075+.07*launch]] = c["star"]*(.55+.42*go)
    # Two print marks move apart at the feet. Even a rear step has a
    # partner on the front rail answering it half a step across.
    i,who,gap = v["foot"],v["boot"],v["step"]
    foot = v["kick"][who]
    boot = (gap<.145+.45*foot)&(~v["lace"])
    rgb[i[boot]] = tones[who[boot]^swap]*(.19+.68*go+.12*foot[boot,None])
    heel = abs(gap-(.18+.48*bass))
    tap = (heel<.09+.07*e.thump)&(v["face"]|(who==v["last"]))
    rgb[i[tap]] = c["call"]*(.24+.64*go)
    if v["toe"]<.95:
        step = abs(gap-1.14*v["toe"])<.17
        rgb[i[step & ((who//2)==v["last"]//2)]] = c["bone"]*(.27+.61*go)
    # The toss flattens four disconnected arcs into one lid of blue,
    # then the two sides break apart like partners in the dance.
    i,a,front = v["top"],v["span"],v["front"]
    fold = abs(a) if not v["split"] else abs(a-.58*np.sin(age*1.57))
    sky = (fold>.78-.25*bass-.63*airborne) & (front|v["trim"]|bool(launch))
    if age<1 or catch>.1:
        sky = front | v["trim"]
    rgb[i[sky]] = c["sky"]*(.43+.4*go+.24*launch)
    stars = (v["dust"]>.99-(.025+.18*airborne)*f.knob["stars"]) & (front|sky)
    glint = np.sin(31*v["dust"][stars]+t*(2+5*airborne))**2
    rgb[i[stars]] = c["star"]*(.27+.73*glint[:,None])
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    # In the verse a single rear partner answers the front pair.
    # Leave the others in silhouette so the catch reads as all four.
    if not launch:
        rear = (u%2==1)
        rgb[i[~front & ~stars]] *= .075
        rgb[v["post"][rear & ((u!=1+2*mirror) | (go<.45))]] *= .04
        rgb[v["foot"][~v["face"] & (who!=v["last"])]] *= .04
        if go<.45:
            rgb[v["foot"][~v["lace"]]] *= .14
            rgb[v["post"][lid]] *= .13
    # The singer calls four positions across the audience's side.
    spot = ((v["calls"]%4)-1.5)*.39*(1-2*mirror)
    dist = abs(a-spot)
    if launch and v["split"]:
        dist = abs(abs(a)-abs(spot))
    word = front & (dist<.12+.16*voice)
    rgb[i[word]] = c["call"]*(.42+.65*voice)*s.hero_light
    rgb[i[front & (dist<.07)]] = c["star"]*voice*s.hero_light
    rgb *= min(1.,.13+f.energy*3)
