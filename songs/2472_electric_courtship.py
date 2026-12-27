"""I Feel Love. Two electric knifefish in dark water. One moves under the
surface, one along the bottom. Dark backs, luminous chins and long ticked
fins. Their different clocks beat against each other under the singer.
The bass steps through the fin rays. Each vocal attack sends a bright eye
down the next turn. First chorus they tune to unison, nose to nose on the
posts. Next time they swim as one, end for end across the dance floor.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Feel Love", "artist": "Sam Smith", "bpm": 126.0, "seconds": 254}
SWATCHES = {"volt":"#9e24ff","eel":"#f2e6ff","deep":"#3113aa",
            "spark":"#b0f6ff","water":"#2449da"}
KNOBS = {"fin":Knob(1,.52,1.33), "detune":Knob(1,0,2.1)}
PADS = {"unison":Pad("hold","eel"), "dart":Pad("fire","volt")}


def setup(cube):
    x,y,z = cube.xyz.T
    # The surface centre is zero. Project the corner cages onto the
    # perimeter too so that the noses turn continuously through them.
    m = np.maximum(abs(x),abs(y))
    a,b = x/m,y/m
    path = np.where(b>=abs(a),a,np.where(a>=abs(b),2-b,np.where(b<=-abs(a),4-a,6+b)))
    i = np.flatnonzero(z>=1.)
    j = np.flatnonzero((abs(z)<1.) & cube.rails)
    k = np.flatnonzero(z<=-1.)
    return dict(score=Score(), hero=Hero("voice",370,1090), sub=Hero("bass",53,240),
                face=i, u=path[i], cheek=(m[i]>1.22), braid=cube.diagonals[i],
                sides=j, depth=1-z[j], right=x[j]>0, above=y[j]>0,
                rear=k, echo=path[k], rim=m[k]>1.24,
                count=0,  phase=0., detune=0., swim=0., push=0., dart=9.,
                flip=1, snap=9., kick=9., bass=0., tick=0., target=0., last=-1,
                lock=0., pair=0, voice=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",370,1090),sub=Hero("bass",53,240),count=0,
                 phase=0.,detune=0.,swim=0.,push=0.,dart=9.,flip=1,
                 snap=9.,kick=9.,bass=0.,tick=0.,target=0.,last=-1,lock=0.,
                 pair=0,voice=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    sub = v["sub"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(count=0,phase=0.,detune=0.,swim=0.,lock=1.,push=0.,tick=0.,target=0.)
        v["pair"] = s.drops
        if f.track and f.track.phrase:
            v["pair"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12)
    elif e.beat:
        v["count"] += 1
    n = v["count"]
    act = (n//32)%4
    answer = n//8%2
    second = v["pair"]>1
    flood = min(1.,max(0.,(14-s.since)/5))
    go = max(s.drive,flood)
    strong = min(1.,.12+3*f.energy)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    if e.snap:
        v["flip"] *= -1
    if h.note or f.pad["dart"].pressed:
        v["dart"] = 0.
        v["push"] += .29+.31*h.pitch
    else:
        v["dart"] += db
    v["voice"] += (h.level-v["voice"])*(1-np.exp(-db/.21))
    call = max(v["voice"],np.exp(-v["dart"]/.39))
    # The sequenced bass plucks individual rays. Listen again between
    # onsets for a low pulse on each subdivision of a sustained run.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["kick"]%1
    slot = int(phase*4)
    if sub.note or (slot!=v["last"] and sub.level>.32 and e.rumble>.18):
        v["target"] += (.17+.21*sub.level)*(-1 if answer else 1)
    v["last"] = slot
    v["tick"] += (v["target"]-v["tick"])*(1-np.exp(-db/.075))
    v["bass"] += (sub.level-v["bass"])*(1-np.exp(-db/.12))
    bass = v["bass"]
    pull = max(flood, float(f.pad["unison"].held), min(1.,max(0.,1-s.togo/26)))
    v["lock"] += (pull-v["lock"])*(1-np.exp(-db/.8))
    sync = v["lock"]
    lunge = v["push"]*(1-np.exp(-db/.22))
    v["push"] -= lunge
    v["swim"] += db*(.13+.31*go+.1*(act==1))+lunge
    v["phase"] += db*(.61+.38*go)
    v["detune"] += db*(.127+.047*h.pitch)*f.knob["detune"]*(1-sync)
    drift = np.sin(v["detune"]*np.pi)*(1-sync)
    # In the build their noses find each other. After the second drop
    # one fish turns about. Its belly now faces its partner across the cube.
    opposite = second ^ (act==2 or (act==3 and n//16%2==1))
    travel = v["swim"]
    lead = 1.15+1.03*np.sin(travel)+.21*call
    if opposite:
        lead = (travel*1.41+1.2)%8
    if flood and s.since<1.5:
        lead = 1.95+(lead-1.95)*s.since/1.5
    heads = (lead, (4+lead if opposite else 4-lead)+.62*drift)
    i = v['face']
    u = -v['u'] if answer and not opposite else v['u']
    light = np.zeros((len(i),3),np.float32)
    beat = np.exp(-v["kick"]/.36)
    clap = np.exp(-v["snap"]/.34)
    # Black ribbon between the undulating outer fin and electric underside.
    for fish,head in enumerate(heads):
        sign = -1 if fish and not opposite else 1
        tail = (sign*(head-u)+1)%8-1
        long = (1.48+.58*go+.59*flood+.39*bass)*f.knob["fin"]
        back = np.clip(1-tail/long,0,1)
        body = (tail>=0)&(tail<long)
        comb = tail*(3.1+.45*(act%2)) - v["tick"] + fish*drift*.85
        wave = np.cos(6*tail+v["phase"]*4+fish*drift*2)
        bars = abs(comb-np.rint(comb))<.102+.066*bass+.056*flood
        chin = (v["cheek"] ^ (wave>.32)) & ~v["braid"]
        fin = body & (bars | (chin & (wave>-.55)))
        tone = c["eel"] if fish else c["volt"]
        shine = (.31+.28*go+.26*flood+.15*beat)*(.48+.52*back)
        gleam = fin*shine*(.72+.28*bars)
        light += gleam[:,None]*tone
        # A clean black gill separates the luminous eye from the fin.
        eye = abs(tail)<.139+.105*call
        gill = (tail>.25)&(tail<.35)
        light[gill] *= .07
        light[eye] = (c["spark"] if fish else c["volt"]*1.28)*(.77+.46*call)
        light[abs(tail)<.065+.035*call] = c["eel"]*(.73+.53*call)
        if flood:
            light += (body*bars*flood*(.49 if fish else .23))[:,None]*c["spark"]
    # Clap sends a pair of curved field lines out from the meeting point.
    dist = abs((u-2*v["flip"]+4)%8-4)
    field = np.clip(1.1-abs(dist-.21-2.4*v["snap"])*3,0,1)
    light += (field*clap*(.27+.65*go))[:,None]*c["spark"]
    rgb[i] = light
    # Four ripples in depth. Kick pushes water back, the octave pulses
    # squeeze the wake and the mismatch makes a slow knot travel through it.
    j,z = v["sides"],v["depth"]
    near = v["right"]==bool(answer)
    offset = np.where(v["above"],1.,-1.)*drift
    knot = abs(z-1-.65*offset)
    trough = np.cos(8*z+offset*2.3-v["tick"]*3.14)
    ripple = (trough>.52-.38*bass)&(near | (v["above"] & (flood>.5)))
    kick = np.clip(1.6-abs(z-.1-2.38*v["kick"])*4.,0,1)
    side = (ripple*(.19+.54*go)*(.52+.48*knot))[:,None]*c["deep"]
    side += (kick*(.14+.66*go))[:,None]*c["water"]
    side += ((knot<.14+.14*flood)*(.23+.45*sync+.18*e.air))[:,None]*c["volt"]
    rgb[j] = side
    k = v["rear"]
    if go>.35:
        echo = abs((v["echo"]-lead+2)%4-2)
        return_wave = v["rim"] & (echo<.23+.44*flood)
        rgb[k] += (return_wave*go*(.31+.42*flood))[:,None]*c["water"]
    rgb *= strong*s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
