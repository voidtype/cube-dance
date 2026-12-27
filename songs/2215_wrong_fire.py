"""BUSY. A bucket brigade in a terrible hurry. On the clipped vocal the
blue pails pass hand to hand along the roof. Water slops down a post,
always behind the little orange fire dodging along the bottom.
They finally dump the lot down one corner and the other three catch fire.
Next time the water runs uphill. On the last throw the fire swaps sides."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "BUSY", "artist": "AYYBO", "bpm": 124.0, "seconds": 186}
SWATCHES = {"water": "#0064ff", "spray": "#70edff", "fire": "#ff5000",
            "coal": "#da1900", "spark": "#ffb629"}
KNOBS = {"slosh": Knob(1.,.25,1.8), "heat": Knob(1.,.4,1.55)}
PADS = {"throw": Pad("fire","water"), "backwards": Pad("toggle","fire")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    ax = np.clip(x/.77,-1,1)
    az = np.clip(z/.77,-1,1)
    # Four stations along the roof, starting on the left facing the crowd.
    lap = np.where(az>=abs(ax),.5+.5*ax,np.where(ax>=abs(az),1.5-.5*az,
                   np.where(az<=-abs(ax),2.5-.5*ax,3.5+.5*az)))
    return dict(score=Score(),hero=Hero("voice",280,760),x=x,y=y,z=z,
                lap=lap,station=np.rint(lap).astype(int)%4,
                roof=np.flatnonzero(cube.rails & (y>0)),
                floor=np.flatnonzero(cube.rails & (y<0)),
                post=np.flatnonzero(cube.posts),corner=np.flatnonzero(cube.corners),
                diag=cube.diagonals,
                kick=9.,clap=9.,word=9.,throw=99.,t=0.,round=0,start=0,
                hand=0.,target=0.,lean=0.,drip=np.full(4,9.),burn=.26,
                push=0.,side=0,low=0.,pitch=.5,passage=0)


def paint(rgb,i,col,w):
    j = np.flatnonzero(w>.01)
    rgb[i[j]] += col*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,clap=9.,word=9.,throw=99.,round=0,start=0,
                 hero=Hero("voice",280,760),lean=0.,push=0.,low=0.)
        v["drip"][:] = 9.
        v["target"] = v["hand"]
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["throw"].pressed:
        if s.drop:
            v.update(start=e.beats,round=s.drops)
            if f.track and f.track.phrase:
                v["round"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.18*s.span)
        v.update(throw=0.,side=int(v["round"]==2),hand=0.,target=0.)
        v["drip"][:] = 9.
    age = v["throw"]
    v["throw"] += b
    v["word"] += b
    v["t"] += b
    v["drip"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    k,snap,t = v["kick"],v["clap"],v["t"]
    n = e.beats-v["start"]
    swap,mirror = n//8%2,n//16%2
    scene = (s.scene+v["round"])%3
    way = -1 if bool(swap)!=f.pad["backwards"].active else 1
    rush = min(1.,max(0.,(10-age)*.5))
    go = max(s.drive,rush)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.11))
    low = v["low"]
    flood = v["side"] ^ int(v["round"]>=3 and int(age/2)%2 and age<10)
    upside = v["round"]==2 and age<10
    # A word snatches the handle, a clap tips the lip, the kick
    # steps in when the vocals are out. Each transfer spills water.
    pass_it = h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["word"]>.34)
    if pass_it or (e.kick and v["word"]>.74):
        v["passage"] += 1
        v["word"],v["pitch"] = 0.,h.pitch
        v["target"] += way*(.50 if h.pitch>.45 else .25)
        v["lean"] = way*(.45+.55*h.level)
        which = v["passage"]%2 if not rush else flood
        v["drip"][which] = 0.
    if e.snap:
        v["lean"] = -way
        v["drip"][flood if rush else (1-v["passage"]%2)] = 0.
    v["hand"] += (v["target"]-v["hand"])*(1-np.exp(-b/.115))
    v["lean"] *= np.exp(-b/.33)
    note = max(h.level,np.exp(-v["word"]/.36))
    if e.kick:
        v["push"] += .18+.14*low
    jump = v["push"]*(1-np.exp(-b/.14))
    v["push"] -= jump
    v["burn"] += way*(jump+b*(.056+.21*low))
    # The runaway flame doubles back before it can disappear backstage.
    i = v["floor"]
    lap = v["lap"][i]
    fire = .5+.72*np.sin(2.25*v["burn"])
    d = abs((lap-fire+2)%4-2)
    back = abs((lap+fire+2)%4-2)
    if mirror or rush:
        d = np.minimum(d,back)
    heat = f.knob["heat"]
    width = (.105+.17*low+.063*e.thump)*heat
    tail = np.clip((width-d)*19,0.,1.)
    paint(rgb,i,c["coal"],tail*(.49+.44*go))
    paint(rgb,i,c["fire"],(d<width*.6)*(.6+.35*low))
    paint(rgb,i,c["spark"],(d<.073*heat)*(.64+.36*e.thump))
    # Kick sends two low sparks racing out to the next pair of feet.
    feet = abs(lap-np.rint(lap))
    paint(rgb,i,c["fire"],(abs(feet-.48+.92*k)<.11)*go*(lap<2.))
    # One unlucky station gets the whole load. Three dry posts
    # ignite independently, answering the bass in staggered tongues.
    i = v["post"]
    station = v["station"][i]
    front = station<2
    wet = station==flood
    u = np.clip(.5+.64*v["y"][i],0.,1.)
    if upside:
        u = 1-u
    near = abs((station-fire+2)%4-2)
    wick = np.maximum(rush*(~wet), (1-rush)*np.clip((.54-near)*3,0,1))
    flame = (.21+.33*low+.37*e.thump+.12*rush)*heat
    flick = .12*np.sin(7.1*t+station*5+v["x"][i]*11)+.05*np.sin(u*16+t*4)
    reach = flame*wick+flick
    body = np.clip((reach-u)*19,0.,1.)*np.clip(5*wick,0.,1.)
    paint(rgb,i,c["fire"],body*(.37+.55*go)*(.6+.4*front))
    paint(rgb,i,c["spark"],body*(abs(reach-u-.09)<.067)*(.55+.44*go))
    # The spill has a round leading bead and a comb of shorter tails.
    fall = v["drip"][station]
    leading = .85*fall**2
    behind = leading-(1-u)
    slosh = f.knob["slosh"]
    drops = (behind>-.046)&(behind<(.18+.21*abs(v["lean"]))*slosh)
    paint(rgb,i,c["water"],drops*(.66+.33*go))
    paint(rgb,i,c["spray"],(abs(behind)<.063)*(.5+.47*go))
    # The bucket bangs the floor. The recoil sends a smaller inverted
    # splash up the post opposite the fire, then it falls back in drops.
    if not rush:
        recoil = (.35+.48*low)*max(0.,4*k*(1-k))
        puddle = abs(u-recoil-.08*v["x"][i])
        bounce = front*(near>.40)*(k<1.)*go
        paint(rgb,i,c["water"],(puddle<.20)*bounce*.92)
        paint(rgb,i,c["spray"],(puddle<.06)*bounce*.73)
    if rush:
        # A broken column of water, arriving at the floor in a beat.
        level = min(1.,age*1.45)
        gaps = (u*2.4+age*1.56+.32*v["x"][i])%1
        pour = wet & (1-u<level+.19)
        paint(rgb,i,c["water"],pour*(gaps<.79)*rush)
        paint(rgb,i,c["spray"],pour*(gaps<.18)*rush)
    # Three small fires at the feet, and a splash at the fourth foot.
    j = v["corner"]
    station = v["station"][j]
    high = v["y"][j]>0
    if upside:
        high = ~high
    diag = v["diag"][j]
    rim = abs(v["z"][j])>.94
    hot = abs((station-fire+2)%4-2)<.35
    dry = (station!=flood)
    paint(rgb,j,c["fire"],(~high)*((hot & (rush<.1)) | (dry & (rush>.1)))*(diag | (rim & (e.thump>.35)))*(.51+.47*go))
    if not rush:
        # The handles follow the kick, even when the singer leaves a gap.
        grip = (station<2)&(~high)&(~hot)&rim&(~diag)
        paint(rgb,j,c["water"],grip*go*(.32+.48*e.thump))
        paint(rgb,j,c["spark"],(~high)*hot*rim*go*low*.54)
    if rush:
        paint(rgb,j,c["water"],(~dry)*(~diag)*rush)
        paint(rgb,j,c["spray"],(~dry)*diag*rush*(.43+.56*e.crack))
    # The hands yank towards the stricken corner over the last bar.
    hand = v["hand"]
    tighten = max(0.,1-max(0.,s.togo)/6.)
    hand += (round(hand)-hand)*tighten
    caught = abs(hand-round(hand))
    paint(rgb,j,c["water"],high*rim*(~diag)*(station<2)*max(0.,1-3*caught))
    paint(rgb,j,c["spray"],high*diag*(station==v["passage"]%2)*e.crack)
    rgb *= s.light*min(1.,.16+.105*max(0.,s.togo))
    # A blue belly on the bottom pair of rods, foam on the upper ones.
    # On the throw the spacing collapses towards a single post.
    i = v["roof"]
    lap = v["lap"][i]
    high = v["y"][i]>.94
    tilt = v["lean"]*slosh
    d = (lap-hand+.5)%1-.5
    if rush:
        goal = abs((lap-flood+2)%4-2)
        d = (goal+age*.76+.29)%.58-.29
    front = (lap<1.03)
    active = front | ((lap<2.0) if way==1 else (lap>3.)) | (rush>.5)
    if scene==2 and go>.5:
        active |= lap>2.8
    lip = abs(d-.09*tilt)
    bucket = (abs(d)<.151+.046*low+.04*rush)&(~high)
    foam = high&(lip<.106+.065*note)
    paint(rgb,i,c["water"],bucket*active*(.68+.32*note)*s.hero_light)
    paint(rgb,i,c["spray"],foam*active*(.39+.6*note)*s.hero_light)
    # Claps fling a detached drop across the front beam.
    edge = abs(lap-(snap*1.54 if swap else 1-snap*1.54))
    paint(rgb,i,c["spray"],(edge<.092)*front*go*s.hero_light)
    rgb *= min(1.,.2+3.4*f.energy)
