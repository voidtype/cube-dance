"""Make It Pump. A red walking beam rocks on a brass pin. Each bite of the
bass lowers one grip and pulls up a piston of black-green water across from it.
The snare splits the floorboards. At the drop the sea punches through and hits
the roof, running down four scuppers while the pumps work it back to the floor.
Second breach, twin pumps on the same stroke and a double jet over the bows."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Make It Pump", "artist": "Culture Shock/Grafix", "bpm": 174.0, "seconds": 226}
SWATCHES = {"iron":"#d31009", "grip":"#ff4620", "pin":"#ffc066", "sea":"#006d68",
            "water":"#00deac", "foam":"#b1ffed"}
KNOBS = {"stroke":Knob(1,.4,1.42), "bore":Knob(1,.5,1.5)}
PADS = {"breach":Pad("fire","water"), "both":Pad("hold","grip")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    horiz = cube.rails & (np.abs(x)<np.abs(z))
    return dict(g=g, hero=Hero("bass",52,234), score=Score(),
                beam=np.flatnonzero((z>.76)&((y>0)&~cube.posts | (cube.posts&(y>.06)))),
                post=np.flatnonzero(g.post), floor=np.flatnonzero((y<0)&(horiz|g.corner)),
                spout=np.flatnonzero(cube.rails&~horiz), roof=np.flatnonzero(horiz&(y>0)),
                u=np.where(g.post,1.8-y,np.where(g.corner,.89+.5*(np.abs(x)-y),np.abs(x))),
                sign=np.sign(x), timber=(g.lane>.4), t=0., up=1, shift=0., clock=0, breach=0,
                blast=99., kick=9., snap=9., pull=9., salvos=[], low=0., level=.06, hole=1)


def light(rgb,led,tone,power):
    i = np.flatnonzero(power>.01)
    rgb[led[i]] += power[i,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",52,234), t=0., up=1, shift=0., clock=0, breach=0, blast=99., kick=9.,
                  snap=9., pull=9., salvos=[], low=0., level=.06, hole=1)
    h,g = st["hero"],st["g"]
    s = st["score"].follow(f,h)
    dt,e = f.dt/s.span,s.ear
    st["t"] += dt
    st["pull"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    if e.snap:
        st["hole"] *= -1
    if e.beat:
        st["clock"] += 1
    burst = s.drop or f.pad["breach"].pressed
    if burst:
        st.update(blast=0.,clock=0, breach=s.drops,salvos=[])
        if f.track and f.track.phrase:
            st["breach"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.22*s.span))
    else:
        st["blast"] += dt
    t,n,b = st["t"],st["clock"],st["blast"]
    surge = min(1.,max(0.,(11-b)*.5))
    hard = max(s.drive,surge)
    full = max(surge,s.storm if s.drops else 0.)
    pair = f.pad["both"].held or (full>.5 and (n//16+st["breach"])%2==0)
    cross = n//8%2
    act = (s.scene+st["breach"])%3
    st["low"] += (max(e.rumble,h.level)-st["low"])*(1-np.exp(-dt/.18))
    low = st["low"]
    # A stroke starts at every distinct bass attack. Pick up isolated kicks
    # too, so a drum-only intro can work the mechanism.
    if burst or h.note or (e.kick and st["pull"]>.46) or (e.beat and st["pull"]>1.6):
        st["up"] *= -1
        st["pull"] = 0.
        st["salvos"] = st["salvos"][-3:]+[[0.,st["up"],pair,.74+.42*h.pitch+.22*full]]
    stroke = st["up"]*(.56+.44*np.exp(-st["pull"]/.48))
    st["shift"] += (stroke-st["shift"])*(1-np.exp(-dt/.125))
    rock = st["shift"]*f.knob["stroke"]
    # Before the breach the bilge gradually fills. The pumps then win a
    # little on every downstroke, exposing the planks one by one.
    if b<40:
        st["level"] = min(.97,.13+2.4*b)*max(.06,1-b/38)
    else:
        goal = .09+.44*min(1.,s.opened/96)*(1-full)+.15*e.lift
        st["level"] += (goal-st["level"])*(1-np.exp(-dt/8))
    i = st["post"]
    face = g.z[i]>0
    side = st["sign"][i]
    up = g.up[i]
    line = st["level"]+.06*np.sin(1.52*t+3.4*g.x[i]+g.z[i])+.047*e.thump*side
    wet = line-up
    gain = np.where(face,1.,.25+.49*full)
    light(rgb,i,c["sea"], (wet>0)*(wet<.14+.07*low)*gain)
    light(rgb,i,c["water"], (np.abs(wet)<.024)*gain*(.6+.4*low))
    # The floorboard snaps apart and the two broken ends recoil.
    i = st["floor"]
    gap = g.x[i]-.28*st["hole"]*(1-surge)
    distance = np.abs(gap)
    split = .05+.48*e.crack
    timber = (distance>split)&(distance<split+.28+.24*low)
    weight = np.where(g.z[i]>0,1.,.06+.41*hard)
    light(rgb,i,c["iron"], timber*weight*(.39+.57*hard)*(1-surge))
    light(rgb,i,c["foam"], (np.abs(distance-split)<.063)*weight*(.24+.88*e.crack))
    light(rgb,i,c["water"], (distance<split-.07)*weight*(.12+.84*e.crack))
    if surge:
        foam = np.abs(distance-.43-.23*rock)
        light(rgb,i,c["water"],(foam<.24)*weight*.81*surge)
    if 26<b<43:
        light(rgb,i,c["water"], st["timber"][i]*weight*min(1.,(b-26)/5,(43-b)/3)*.74)
    # A real kick sends pressure out along the keel, a snare vents the roof.
    i = st["spout"]
    deck = g.y[i]>0
    along = (1-g.z[i])*.5
    k = st["kick"]
    spray = st["snap"]
    pulse = np.abs(along-1.26*k)<.086+.10*low
    vent = np.abs(along-1.52*spray)<.16
    light(rgb,i,c["grip"],pulse*(~deck)*(.32+.61*hard))
    light(rgb,i,c["foam"],vent*deck*(.24+.46*hard)*(.42+.58*(g.grain[i]<.7)))
    # Overspill. A column hits first, then a broken curl runs over the roof.
    for shot in st["salvos"]:
        age,hand,both,rate = shot
        shot[0] += dt
        i = st["post"]
        active = (side==hand) | both
        if cross:
            active = np.where(face,active,~active | both)
        power = active*np.where(face,1.,max(.06*hard,.71*full))
        d = age*rate+.06-up
        length = (.21+.20*low+.06*surge)*f.knob["bore"]
        body = np.clip(1-d/length,0,1)*(d>=0)
        light(rgb,i,c["water"],body*power*(.64+.27*hard))
        light(rgb,i,c["foam"],(np.abs(d)<.041)*power*.76)
        if age*rate>.72:
            i = st["spout"]
            wake = age*rate-.92-along*.76
            sidejet = deck*((st["sign"][i]==hand)|both)
            light(rgb,i,c["water"],sidejet*(wake>0)*(wake<.21)*(.38+.53*hard))
            light(rgb,i,c["foam"],sidejet*(np.abs(wake)<.09)*(g.grain[i]<.25+.55*e.air)*.84)
    st["salvos"] = [a for a in st["salvos"] if a[0]*a[3]<2.]
    if b<12:
        i = st["post"]
        front = np.minimum(1.,.15+1.94*b)-up
        light(rgb,i,c["foam"],(np.abs(front)<.105)*max(0.,1-b/1.4))
        i = st["roof"]
        d = np.abs(g.x[i]) if st["breach"]%2 else 1-np.abs(g.x[i])
        crest = np.abs(d-.52-.39*np.cos(3.14*b))
        light(rgb,i,c["water"],(crest<.31)*surge*.91)
        light(rgb,i,c["foam"],(crest<.085)*surge*.88)
    # Keep piled-up spray from turning three adjoining faces white.
    np.minimum(rgb, (.90,.60,.56), out=rgb)
    rgb *= s.light*(.29+.71*min(1.,max(0.,s.togo/8)))*(.77+.14*surge)
    # From straight ahead the grip travels round the elbow and down
    # the post. A fixed brass fulcrum makes the seesaw movement legible.
    i = st["beam"]
    u = st["u"][i]
    end = .93-.70*rock*st["sign"][i]
    if pair:
        end = 1.01-.49*rock
    grip = np.abs(u-end)<.12+.068*h.level
    shaft = (u<end-.16)&(u>.095)
    if act==2 and full>.48:
        shaft &= (u*4%1<.65)
    rgb[i] *= (1-.88*grip)[:,None]
    light(rgb,i,c["iron"],shaft*(.38+.47*hard)*s.light)
    light(rgb,i,c["grip"],grip*(.73+.53*np.exp(-st["pull"]/.39))*s.hero_light)
    light(rgb,i,c["pin"],((u<.068)|(np.abs(u-end)<.041))*s.hero_light*(.55+.31*h.level))
    rgb *= .13+.87*min(1.,f.energy*3.)
