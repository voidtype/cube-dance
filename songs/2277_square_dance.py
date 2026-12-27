"""A sunny square learning to dance. In the verse he topples over one
corner per kick along the front sill. Pink hands clap overhead and each
syllable of encouragement skips up a post. The floor grows little arches
that catch his corners, so in the chorus he glides. On the second pass
he dances on the ceiling too. For the last refrain he spins on one toe."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Let's Hear It For The Boy", "artist":"Deniece Williams", "bpm":122.57, "seconds":261}
SWATCHES = {"boy":"#ffdf04", "shoe":"#ff8a00", "floor":"#ff087c",
            "ribbon":"#ff5caa", "smile":"#fff8b0"}
KNOBS = {"stride":Knob(1.,.4,1.8), "bounce":Knob(1.,.2,1.65)}
PADS = {"twirl":Pad("fire","boy"), "duet":Pad("hold","ribbon")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    sides = cube.rails & (np.abs(z)<np.abs(x))
    rail = np.flatnonzero(~sides & ~cube.posts)
    legs = np.flatnonzero(cube.posts)
    wings = np.flatnonzero(sides)
    # The three horizontal strips are three heights of a little dance floor.
    return dict(hero=Hero("voice",330,1120), score=Score(), rail=rail, x=x[rail],
                high=y[rail]>0, front=z[rail]>0, lace=cube.diagonals[rail],
                row=(1-np.abs(y[rail]))*4.4, legs=legs, side=np.sign(x[legs]),
                height=y[legs], near=z[legs]>0, wings=wings, d=z[wings],
                up=y[wings]>0, left=x[wings]<0, t=0., step=0., roll=0., pos=0.,
                foot=9., hands=9., spin=9., toe=1, low=0., call=9., note=.5, answer=1,
                ribbons=[], glide=0., act=0, first=0)


def paint(rgb,i,col,a):
    q = np.flatnonzero(a>.012)
    rgb[i[q]] += col*a[q,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",330,1120),t=0.,step=0.,roll=0.,foot=9.,hands=9.,
                 spin=9.,low=0.,call=9.,glide=0.,act=0,first=0)
        v["ribbons"].clear()
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(first=e.beats,act=s.drops,glide=1.,step=0.,roll=0.,pos=0.)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["act"] = max(1,sum(p.kind=="chorus" and (j==0 or seq[j-1].kind!="chorus")
                                for j,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.18*s.span))
    n,act = e.beats-v["first"],v["act"]
    flip, high, scene = n//8%2,n//16%2,(n//32+act)%3
    burst = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,burst)
    v["glide"] += (float(s.storm>.66 and act>0)-v["glide"])*(1-np.exp(-b/2.5))
    glide = max(v["glide"],burst)
    duet = f.pad["duet"].held or (act==2 and glide>.45) or (act>=3 and high and glide>.35)
    v["t"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    v["hands"] = 0. if e.snap else v["hands"]+b
    v["foot"] += b
    v["spin"] += b
    v["call"] += b
    if h.note or (h.on and abs(h.pitch-v["note"])>.2 and v["call"]>.3):
        v.update(note=h.pitch,answer=-v["answer"],call=0.)
        v["ribbons"] = v["ribbons"][-3:]+[[0.,v["answer"],h.pitch]]
    if f.pad["twirl"].pressed or (act>=3 and 4<=s.since<4.2 and v["spin"]>4):
        v.update(spin=0.,toe=1 if v["pos"]>=0 else -1)
    # One foot nailed to the ground at a time, then a continuous wheel.
    direction = 0 if f.freeze else -1 if f.reverse else 1
    stride = f.knob["stride"]*direction
    if e.kick or s.drop:
        v["foot"] = 0.
        v["step"] += (.38+.12*high)*stride*(1-glide)
    v["step"] += b*stride*(glide*(.50+.16*flip)+.075*(1-go))
    v["roll"] += (v["step"]-v["roll"])*(1-np.exp(-b/(.22-.13*glide)))
    linear = 1-abs(v["roll"]%4-2)
    v["pos"] = pos = linear + (np.sin(linear*np.pi/2)-linear)*(.78-.64*glide)
    kick,clap,low = v["foot"],v["hands"],v["low"]
    thud = np.exp(-kick/.32)
    hop = f.knob["bounce"]*(1-glide)*max(0.,np.sin(np.pi*min(1.,kick/.84)))
    turning = v["spin"]<3.
    if turning:
        pos = v["toe"]*(.89+.11*np.cos(v["spin"]*np.pi*2))
    # Scallops grow underneath him. One arch has the width of his stride.
    i,x,top,front = v["rail"],v["x"],v["high"],v["front"]
    near = np.where(front,1.,.32*burst)
    groove = np.cos((x-pos)*np.pi*(4 if high else 5))
    learn = max(glide,min(1.,max(0.,1-s.togo/32)))
    arch = (.25+.22*low)+.47*learn*groove
    bank = np.abs(v["row"]-arch)
    boards = (bank<.235+.13*go) & ~top & ~v["lace"]
    paint(rgb,i,c["floor"],boards*near*(.49+.25*low+.21*thud))
    paint(rgb,i,c["ribbon"],(groove>.53)*~top*near*learn*.74)
    # Bass ripples go from the landing to the other feet of the stage.
    j,d = v["wings"],v["d"]
    off = d*(1-2*flip)+(v["left"]-.5)*(.42 if scene==2 else 0.)
    ripple = np.abs(off-(1-2.8*kick))
    paint(rgb,j,c["floor"],(ripple<.36+.18*thud)*~v["up"]*go*.94)
    paint(rgb,j,c["ribbon"],(np.abs(off+.64-.95*low)<.15+.38*low)*~v["up"]*go*.62)
    # The audience brings two hands together on the snare and opens them again.
    gap = abs(x)-(.07+.66*min(1.,clap/.63)**.6)
    palms = (abs(gap)<.158+.11*e.crack)*top*near
    paint(rgb,i,c["floor"],palms*(.39+.54*go+.24*burst))
    paint(rgb,i,c["ribbon"],(abs(gap)<.092)*top*near*max(0.,1-clap))
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    paint(rgb,j,c["ribbon"],(abs(3*d-np.rint(3*d))<.16)*v["up"]*hat)
    if burst:
        paint(rgb,j,c["boy"],(abs(d-.24*np.sin(s.since*np.pi))<.54)*v["up"]*burst*.82)
    # The floor actually rises up the posts. On kicks its two ends jump.
    l,y,side,close = v["legs"],v["height"],v["side"],v["near"]
    leg = np.where(close,1.,.36*go*(side==v["answer"])*(high or burst))
    rise = -.79+.47*low+.17*learn*np.cos(5*np.pi*(side-pos))
    if scene==1:
        rise += .16*side*(1-2*flip)
    paint(rgb,l,c["floor"],(y<rise)*leg*(.5+.3*go))
    travel = y+.8-1.92*kick
    paint(rgb,l,c["ribbon"],(abs(travel)<.24)*leg*max(0.,1-kick)*(.45+.55*go))
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))

    # Each sung syllable ties a bright bow. Its tails part as it floats up.
    power = s.hero_light*(.34+.66*min(1.,max(0.,s.togo/5)))
    for one in v["ribbons"]:
        one[0] += b
        age,hand,pitch = one
        at = -.73+(1.12+.76*pitch)*(1-(1-min(1.,age/1.65))**2)
        dist = np.abs(y-at)
        which = (side==hand) | (burst>.1)
        ribbon = np.clip(1.65-age,0,1)*leg*which*power
        paint(rgb,l,c["ribbon"],(dist<.195+.11*h.level)*ribbon)
        paint(rgb,l,c["smile"],(dist<.10)*ribbon*.83)
    v["ribbons"] = [q for q in v["ribbons"] if q[0]<1.65]
    # Face, toe and heel. The middle goes dark as the square leans
    # across an edge. His hollow outline fits the real corner when he lands.
    for upper in range(1+int(duet)):
        place = -pos if upper else pos
        rim = (top==bool(upper)) & front
        width = .185+.069*go+.075*burst+.065*thud
        r = abs(x-place+.16*(v["row"]-.36)*hop)
        # A thin black keyline separates his yellow outline from the pink stage.
        rgb[i[rim & (r<width+.136)]] = 0.
        box = rim & (r<width)
        toe = v["lace"] if turning and int(v["spin"]*4)%2 else ~v["lace"]
        paint(rgb,i,c["boy"],box*toe*power)
        paint(rgb,i,c["shoe"],(abs(r-width-.045)<.03)*rim*power*.96)
        paint(rgb,i,c["smile"],(r<.054)*box*power*(.55+.36*h.level))
        pivot = (side*place>.52) & close
        ankle = y*(-1 if upper else 1)+.78
        reach = (.27+.32*hop+.38*burst)*min(1.,max(0.,(abs(place)-.52)*2.6))
        if turning:
            reach = .54+.4*np.sin(np.pi*2*v["spin"])
        rgb[l[(ankle<reach+.065) & pivot]] *= .08
        paint(rgb,l,c["boy"],(ankle<reach)*pivot*power)
    rgb *= min(1.,.18+3*f.energy)
