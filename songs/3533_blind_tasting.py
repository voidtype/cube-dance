"""Cola, the blind tasting. Two matching tumblers of burnt sugar and ivory foam.
The red and white capsule from the original sinks a notch on every syllable,
skates under the bar and bobs up the other side. The levels start disagreeing.
At the drop one glass drains while the other fires ultraviolet from its foot
to its rim. Each return tilts the reflections further. The two glasses change
places on the backbeat and eventually pour into each other over the ceiling."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Cola - Club Mix","artist":"CAMELPHAT, Elderbrook","bpm":122.0,"seconds":415}
SWATCHES = {"syrup":"#bb3906","amber":"#ff800c","froth":"#ffdb9b","cap":"#ff162b",
            "cream":"#fff6e5","uv":"#5614ff","lilac":"#cb82ff"}
KNOBS = {"slosh":Knob(1,0,1.6),"fizz":Knob(1,.1,2)}
PADS = {"swap":Pad("toggle","amber"),"spill":Pad("fire","uv")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    runs = np.zeros(cube.n,np.float32)
    for r in cube.runs:
        runs[r] = cube.rng.random()
    # Two glasses and a continuous path from one rim to the other via the bar.
    columns = []
    for a in (1,5):
        i,u = cube.route(a,a+2)
        columns.append((i,np.clip((u-.07)/.86,0,1),runs[i],cube.diagonals[i]))
    def rail(a):
        i,u = cube.route(a,a+4)
        q = cube.rails[i]
        return i[q],(u[q]-u[q].min())/np.ptp(u[q]),runs[i[q]]
    floor,roof = rail(1),rail(3)
    front = np.concatenate([g[0] for g in (*columns,floor,roof)])
    # Reflections only catch the polished strips, with black glass between.
    side = np.setdiff1d(np.flatnonzero((runs<.57)&(~cube.corners)),front)
    return dict(score=Score(),hero=Hero("voice",260,1300),columns=columns,floor=floor,roof=roof,
                side=side,x=x[side],y=y[side],z=z[side],
                travel=np.concatenate((columns[0][0],floor[0],columns[1][0])),
                way=np.concatenate((1-columns[0][1],1+floor[1],2+columns[1][1])),
                tick=0.,pace=0.,slug=.2,step=0.,sip=0.,visits=0,foam=0.,
                drop=0,start=0,spill=99.,clap=9.,kick=9.,low=0.,tip=0.,tilt=0.)


def paint(rgb,i,c,amount):
    q = np.flatnonzero(amount>.012)
    if q.size:
        rgb[i[q]] += c*amount[q,None]


def edge(x,r):
    return np.clip((r-np.abs(x))*40+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",260,1300),spill=99.,drop=0,start=0,clap=9.,kick=9.,low=0.,
                 tip=0.,tilt=0.,slug=.2,step=0.,sip=0.,visits=0,foam=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,step=0.,slug=.13,visits=0)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["drop"] = max(1,sum(p.kind=="chorus" and (i==0 or ps[i-1].kind!="chorus")
                                  for i,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)))
    v["spill"] = 0. if s.drop or f.pad["spill"].pressed else v["spill"]+b
    t = v["spill"]
    blast = min(1.,max(0.,9-t))
    go = max(s.drive,.58*e.drive,blast)
    dance = max(blast,s.storm if v["drop"] else 0.)
    wild = dance>.6
    n = e.beats-v["start"]
    act = (max(1,v["drop"])-1+s.scene)%4
    swap = n//8%2
    front = int((v["drop"]+n//(8 if act==0 else 4))%2)^int(f.pad["swap"].active)
    finale = wild and v["drop"]>=5
    if act==3 and wild:
        front ^= (n//2)%2
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low,k,cl = v["low"],v["kick"],v["clap"]
    v["tick"] += b
    v["pace"] += b*(.22+.35*low+.28*dance)
    phase = v["tick"]*np.pi
    push = np.sin(min(1.,k*1.6)*np.pi)
    # The bar lurches on the kick, then rocks back against the next one.
    if e.kick or s.drop:
        v["tip"] = (1 if n%2 else -1)*(.25+.32*low+.61*dance)
    v["tilt"] += (v["tip"]-v["tilt"])*(1-np.exp(-b/.32))
    lean = f.knob["slosh"]*(v["tilt"]+.22*np.sin(phase/3))
    # Slower on each crossing. A vowel holds the capsule, a new syllable
    # knocks it down a step. The two halves swap when it changes direction.
    if h.note:
        v["step"] += .14+.15*h.pitch
        v["sip"] = 1.
    v["sip"] *= np.exp(-b/.38)
    motion = v["step"]*(1-np.exp(-b/.12))
    v["step"] -= motion
    v["slug"] += (motion+b*(.054+.096*go+.1*dance))/(1+.16*min(5,v["visits"]))
    if v["slug"]>=3:
        v["slug"] %= 3
        v["visits"] += 1
        v["foam"] = 1.
    v["foam"] *= np.exp(-b/.78)
    pos = v["slug"] if v["visits"]%2==0 else 3-v["slug"]
    # Two reflections, bent differently in the facets of the glass.
    i,x,y,z = v["side"],v["x"],v["y"],v["z"]
    angle = lean+.21*swap
    plane = (.65*y+.62*z)*np.cos(angle)+(.79*x-.23*z)*np.sin(angle)
    layer = plane-.28*np.sin(phase*.25)
    rim = edge(layer,.083+.074*low)
    body = np.clip(1+layer/(.27+.27*go),0,1)*(layer<-.09)
    paint(rgb,i,c["uv"] if wild else c["syrup"],body*(.27+.36*go))
    paint(rgb,i,c["lilac"] if wild else c["amber"],rim*(.17+.47*go))
    if wild:
        double = y*.69-z*.52+(.28+.18*act)*x*np.cos(phase*.5)-.33*np.sin(phase*.5)
        paint(rgb,i,c["uv"],edge(double,.13+.09*blast)*dance*.76)
    # On the drop the black glass leaves only the etched line on its base.
    pour = .5-.5*np.cos(t*np.pi*.5) if finale else 0.
    for j,(i,u,lane,diag) in enumerate(v["columns"]):
        sign = 2*j-1
        lit = j==front
        drink = wild and lit
        dark = wild and not lit
        bubble = (u*(4.4+lane)-v["pace"]*(1+.68*lane)+lane*4)%1.
        meniscus = .49+.17*low+.14*push+.065*np.sin(phase*.5)+.05*v["foam"]
        meniscus += sign*lean*(.15 if v["drop"] else .052)
        if wild:
            meniscus = min(.96,max(.32,meniscus+.16))
            if dark:
                meniscus = max(.026,meniscus-1.8*t)
            elif t<.87:
                meniscus = min(meniscus,.23+1.22*t)
        if finale:
            drink,dark = True,False
            fraction = pour if j else 1-pour
            meniscus = .055+fraction*(.78+.12*push)
        depth = meniscus-u
        if dark and t>.58:
            paint(rgb,i,c["amber"],(u<.065)*(.28+.57*e.thump)*(~diag))
            continue
        liquid = c["uv"] if drink else c["syrup"]
        cream = c["lilac"] if drink else c["froth"]
        syrup = np.clip(1-depth*.64,.32,1)*(depth>.05)
        power = (.51+.22*go+.16*low+.23*blast)
        if dark:
            power *= max(0.,1-t*2)
        paint(rgb,i,liquid,syrup*power)
        head = edge(depth,.043+.047*e.crack+.024*v["foam"])
        paint(rgb,i,cream,head*(.56+.28*h.level+.25*blast))
        fizz = (bubble<(.04+.059*e.air)*f.knob["fizz"])&(depth>.07)
        paint(rgb,i,cream,fizz*(.41+.33*e.air))
        # Gas released at the foot rises through the column on the kick.
        gas = edge(u-1.3*k,.078+.07*low)*(depth>.04)
        paint(rgb,i,cream,gas*go*.69)

    # Bar top. Each clap lifts a pair of arcs from the rims, and the kick
    # sends two concentric rings from the glass that just took a sip.
    i,u,lane = v["roof"]
    d = np.abs(u-.5) if not wild else (u if front else 1-u)
    tip = min(1.,cl*1.46)
    splash = edge(d-(.5-.49*tip if not wild else tip),.087+.049*e.air)
    paint(rgb,i,c["lilac"] if wild else c["froth"],splash*max(0.,1-cl)*(.46+.52*go))
    if wild:
        if finale:
            d = u if int(t/2)%2==0 else 1-u
            arc = (d-t*.5+.13*lane)%1.
            paint(rgb,i,c["cream"],edge(arc-.13,.055)*.8)
        else:
            arc = (d+.18*lane+.23*np.cos(phase*.5))%1.
        paint(rgb,i,c["uv"],(arc<.32+.14*blast)*dance*.85)
    i,u,lane = v["floor"]
    d = u if not front else 1-u
    if n//16%2:
        d = np.minimum(u,1-u)*2
    wave = d-1.36*k
    echo = np.maximum(edge(wave,.105+.075*low),edge(wave+.32,.063)*.76)
    paint(rgb,i,c["uv"] if wild else c["amber"],echo*(.44+.48*go))
    refract = edge(d-.26-.48*low,.075+.045*go)
    paint(rgb,i,c["lilac"] if wild else c["syrup"],refract*(.43+.33*low))
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    # A crisp dark outline keeps the singer legible against the foam.
    i = v["travel"]
    gap = (v["way"]-pos)*(1 if v["visits"]%2==0 else -1)
    width = .086+.05*v["sip"]
    rgb[i[abs(gap)<width+.044]] *= .07
    power = (.66+.38*h.level+.28*v["sip"])*s.hero_light
    paint(rgb,i,c["cream"],((gap>=0)&(gap<width))*power)
    paint(rgb,i,c["cap"],((gap<0)&(gap>-width))*power)
    rgb *= min(1.,.13+3.6*f.energy)
