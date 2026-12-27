"""Both Of Us ride a railway handcar. A mustard handle and a petrol-blue
one seesaw on either side of a little brass pivot. Each piano attack
catches one in a lavender glove. The wheels advance on alternating
pushes until one rider flags and the beam hangs low. Downhill the
wheels run away with it, the gloves fly up and the sleepers race by.
On the next hill the riders swap and put their feet on the handlebars."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Both Of Us", "artist": "Jayda G", "bpm": 123.99, "seconds": 352}
SWATCHES = {"mustard": "#ffbd04", "petrol": "#009fbc", "glove": "#efd5ff", "rail": "#5534ba"}
KNOBS = {"stroke": Knob(1., .3, 1.32), "gearing": Knob(1., .4, 2.)}
PADS = {"coast": Pad("fire","glove"), "swap": Pad("toggle","petrol")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # The two ends of the lever each turn a drum on the floor.
    # Measure angle around its axle, inset from the corner of the truss.
    post = np.flatnonzero(cube.posts)
    wheel = np.flatnonzero((y<-.28)&(abs(x)>.35)&(z>.98))
    dx,dy = abs(x[wheel])-.68, y[wheel]+.70
    top = np.flatnonzero((y>.98)&(z>.98)&~cube.posts)
    rails = np.flatnonzero(cube.rails & (abs(x)>1.01))
    return dict(hero=Hero("stab",300,1180),score=Score(),x=x,y=y,z=z,
                post=post,wheel=wheel,top=top,rails=rails,diag=cube.diagonals,
                angle=np.arctan2(dy,dx), tyre=np.hypot(dx,dy), front=z>0,
                left=x<0, axle=np.flatnonzero((abs(x)<.38)&(y<-1)&(z>0)),
                clock=0.,kick=9.,snap=9.,glide=99.,start=0,hand=1,
                piston=0., pushes=np.full(2,9.), motor=0.,speed=0.,roll=0.,
                gloves=np.full(2,8.),low=0.,hill=0)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",300,1180), clock=0.,kick=9.,snap=9.,glide=99.,
                 start=0, motor=0., speed=0., roll=0., piston=0., low=0., hill=0)
        v["gloves"].fill(8.)
        v["pushes"].fill(9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["glide"] += dt
    v["clock"] += dt
    v["gloves"] += dt
    v["pushes"] += dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["kick"] += dt
    if s.drop or f.pad["coast"].pressed:
        v.update(start=e.beats,glide=0.,hill=v["hill"]+1, motor=0.,speed=1.)
        if s.drop and f.track and f.track.phrase:
            seq = f.track.phrases
            v["hill"] = sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                            for j,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)+s.span*.2)
        v["gloves"].fill(0.)
    n = e.beats-v["start"]
    turn = (n//8)%2
    act = (n//32+v["hill"])%3
    swap = bool(v["hill"]%2) ^ f.pad["swap"].active
    downhill = min(1.,max(0.,(12-v["glide"])/4))
    go = max(downhill,s.drive)
    sprint = v["hill"]>=3 and (downhill or s.storm>.56)
    if h.note:
        v["hand"] = 1-v["hand"]
        v["gloves"][v["hand"]] = 0.
    if e.kick or s.drop:
        v["kick"] = 0.
        v["motor"] = 1-v["motor"]
        v["pushes"][int(v["motor"])] = 0.
    # Only a second push on the opposite handle turns the crank.
    both = max(0.,min(1.,(2.7-max(v["pushes"]))*1.5))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.11))
    low = v["low"]
    speed = max(downhill*1.25, both*(.23+.4*low+.32*e.thump)*go)
    v["speed"] += (speed-v["speed"])*(1-np.exp(-dt/.35))
    v["roll"] += dt*v["speed"]*f.knob["gearing"]
    roll = v["roll"]
    tired = min(1.,s.calm/7)
    # A push travels through the linkage with a small overshoot.
    k = v["kick"]
    push = (2*v["motor"]-1)*(1+.17*np.sin(8*k)-.48*min(1.,k))
    if downhill:
        push = push*(1-downhill)+downhill*np.cos(np.pi*v["glide"]*(1.5 if sprint else 1))
    v["piston"] += (push-v["piston"])*(1-np.exp(-dt/.155))
    beam = (.30-.12*tired)+.07*np.sin(v["clock"]*.79)
    tilt = .57*f.knob["stroke"]*v["piston"]*(1-.69*tired)
    hands = np.clip([beam+tilt-.32*tired,beam-tilt],-.48,.96)
    t = v["snap"]
    def lay(i, mask, tone, level):
        q = np.flatnonzero(mask)
        if q.size:
            rgb[i[q]] += c[tone]*(level if np.ndim(level)==0 else level[q,None])
    for side,name in enumerate(("petrol","mustard") if swap else ("mustard","petrol")):
        left = side==0
        height = hands[side]
        age = v["gloves"][side]
        i = v["post"]
        y = v["y"][i]
        here = (v["left"][i]==left)
        near = v["front"][i]
        # One thin rod ties each grip to the pivot over the DJ.
        rod = here & near & (abs(v["x"][i])>1.2) & (v["z"][i]>1.2)
        lay(i,rod & (y>height),name,.56+.36*go)
        gap = abs(y-height)
        lay(i,here & near & (gap<.165+.095*go+.09*e.thump),name,.93)
        lay(i,here & ~near & (abs(y+height)<.14+.08*low),name,.13+.46*go)
        # White cuffs lift clear. On later descents they kick up from
        # the floor instead, one after the other.
        flight = downhill*(.65+.26*np.sin(v["glide"]*2.+side*np.pi))
        glove = height-.12+.27*min(age,.85)+flight
        if sprint and downhill:
            glove = (1-downhill)*glove+downhill*(-.85+1.62*abs(np.sin(roll*2.5+side*1.57)))
        power = max(.22*h.level, np.exp(-age/.64),downhill)
        lay(i,here & near & (abs(y-min(.89,glove))<.13+.08*power),"glove",power*s.hero_light)
        if age<.66:
            # A quick double cuff on each attack, directed away from
            # the hinge so even the highest grip gets a visible hit.
            cuff = height-.22-.93*age
            lay(i,here & near & (abs(y-cuff)<.115),"glove",max(0.,1-age/.66))
        if downhill:
            lay(i,here & near & (abs(y+height)<.26),name,downhill*.82)
        i = v["top"]
        xx = abs(v["x"][i])
        arm = (v["left"][i]==left)
        grip = v["z"][i]>1.2 if not turn else v["y"][i]>1.2
        lay(i,arm & grip & (xx<.68+.52*height),name,.62+.29*go)
        lay(i,arm & (xx>.99) & v["diag"][i],name,.28+.67*max(e.thump,downhill))
        # The two halves pivot on opposite chords. At speed the raised
        # lever takes the full weight of both feet on the last descent.
        if downhill:
            foot = .22+.67*abs(np.sin(roll*2.6+side*1.57))
            lay(i,arm & (abs(xx-foot)<.19),"glove",downhill)
            lay(i,arm & (xx>.97)& ~v["diag"][i],name,downhill*max(0.,height+.18))
        # The snare sends two hands clapping together above the hinge.
        lay(i,arm & (abs(xx-1.12+min(t*1.9,1.05))<.18),"glove",max(0.,1.-t)*.9)
        # Wide spokes change gear every four bars. Bass swells the tyre.
        i = v["wheel"]
        angle = v["angle"]
        teeth = 3 if sprint else (4,6,3)[act] + 2*(n//16%2)
        phase = teeth*angle-6.283*roll*(1 if left or not turn else -1)
        segment = np.cos(phase)
        rim = (abs(v["tyre"]-.62)<.055+.16*low)
        wheel = (v["left"][i]==left)
        lay(i,wheel & rim & (segment<-.2),"rail",.28+.72*go)
        lay(i,wheel & (segment>.56-.43*low-.24*downhill),name,.25+.68*go)
        lay(i,wheel & rim & (segment>.84),"glove",.92*downhill+.50*e.thump)
    # Brass hinge, crank pin and railway ties passing below the wheels.
    i = v["top"]
    lay(i,abs(v["x"][i])<.12+.12*h.level,"glove",.58+.42*h.level)
    i = v["axle"]
    lay(i,abs(v["x"][i]-.21*np.sin(roll*3.14))<.13,"mustard",.28+.71*go)
    i = v["rails"]
    z = v["z"][i]
    ties = np.cos(8*z-6.283*roll)
    lay(i,(v["y"][i]<0)&(ties>.43-.26*low),"rail",.22+.76*go)
    lay(i,(v["y"][i]<0)&(ties>.88),"glove",.76*go)
    lay(i,(v["y"][i]>0)&(ties<-.43),"petrol",downhill)
    rgb *= min(1.,.18+f.energy*3.6)*s.light*min(1.,.23+.77*max(0.,s.togo)/8)
