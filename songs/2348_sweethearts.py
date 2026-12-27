"""Make Love in a seaside sweet shop. The kick rolls a fat coral stick
along the counter. Bass pulls its striped ends up the sides and a sung
syllable leaves a little two-lobed crimson stamp. At the drop a blade
chops it into spinning sweets, all with the same heart. The second batch
falls out of the ceiling, turned over, scattering sugar on the snare."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Make Love", "artist": "Joe Stone", "bpm": 124.0, "seconds": 176}
SWATCHES = {"coral":"#ff3854", "cream":"#fff0cf", "heart":"#ff0027", "berry":"#be0065"}
KNOBS = {"twist": Knob(1.,.4,1.7), "slice": Knob(1.,.55,1.45)}
PADS = {"chop": Pad("fire","cream"), "toss": Pad("toggle","coral")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Distance along each of two curling sticks from the middle of
    # the counter, up a post, then back to the centre of the roof.
    i = np.flatnonzero(cube.posts | (cube.rails & (abs(z)>1.01)))
    j = np.flatnonzero(cube.corners & (z>0))
    k = np.flatnonzero(cube.rails & (abs(x)>1.01))
    d = np.where(cube.posts[i],2+y[i],np.where(y[i]<0,abs(x[i]),4-abs(x[i])))
    # Unroll four chords into a spiral.
    outer = np.where(cube.posts[i],abs(x[i]),abs(y[i]))>1.17
    wrap = np.where(outer,np.where(abs(z[i])>1.17,0.,.25),
                    np.where(abs(z[i])>1.17,.75,.5)).astype(np.float32)
    # Just the upper V of the cross and two lobes on the rim.
    local = y[j]-np.sign(y[j])*1.15
    lobes = (local>.097)&(abs(abs(x[j])-1.15)>.023)
    v = cube.diagonals[j] & (local>.012)
    heart = (z[j]>1.28) & (lobes | v)
    return dict(score=Score(),hero=Hero("voice",295,810),i=i,j=j,k=k,
                d=d,wrap=wrap,near=z[i]>0,hand=(x[i]>0).astype(int),
                rim=(abs(z[i])>1.17), heart=heart, glint=heart & (local>.14), corner=2*(y[j]>0)+(x[j]>0),
                outline=~cube.diagonals[j] & (z[j]<1.22) & (local<.11), lane=z[k], lid=y[k]>0,
                grain=cube.rng.random(len(k)).astype(np.float32),
                time=0.,twist=0.,kick=9.,blade=9.,note=9.,low=0.,pitch=.4,
                pieces=99., stamp=np.full(4,9.), side=0,cut=0,start=0,batch=0,
                tumble=0.,length=1.1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",295,810),time=0.,twist=0.,kick=9.,blade=9.,
                  note=9.,low=0.,pieces=99.,side=0,cut=0,start=0,batch=0,tumble=0.,length=1.1)
        st["stamp"].fill(9.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["time"] += dt
    st["stamp"] += dt
    st["pieces"] += dt
    st["note"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["blade"] += dt
    if s.drop or f.pad["chop"].pressed:
        st.update(start=e.beats,batch=st["batch"]+1,pieces=0.,tumble=0.,blade=0.)
        st["stamp"].fill(0.)
        if s.drop and f.track and f.track.phrase:
            seq = f.track.phrases
            st["batch"] = sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                              for j,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)+.18*s.span)
    n = e.beats-st["start"]
    fall = (st["batch"]>=2) ^ f.pad["toss"].active
    pair = n//8%2
    surge = max(0.,min(1.,(10-st["pieces"])/2))
    cut = surge>0 or (s.storm>.57 and s.drops and s.drive>.32)
    go = max(s.drive,surge)
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.2 and st["note"]>.38):
        st.update(side=1-st["side"],note=0.,pitch=h.pitch)
        st["stamp"][st["side"]+2*int((h.pitch>.51) ^ fall)] = 0.
    if e.snap:
        st.update(blade=0.,cut=st["cut"]+1)
        if cut:
            st["stamp"][(st["cut"]*3)%4] = 0.
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.12))
    low,k,a = st["low"],st["kick"],st["blade"]
    push = max(0.,1-k)**2
    st["twist"] += dt*f.knob["twist"]*(.16+.95*push+.33*low)
    st["tumble"] += dt*(.33+.51*low+.54*push)
    draw = min(1.,max(0.,(20-s.togo)/20))
    st["length"] += (1.18+.62*go+.96*low+.48*h.shine+.64*draw-st["length"])*(1-np.exp(-dt/.35))
    i,near,r = st["i"],st["near"],st["rim"]
    hand = st["hand"]
    d = 4-st["d"] if fall else st["d"]
    if cut and s.scene%2:
        d = np.where(hand==0,4-d,d)
    def lay(idx,where,tone,level):
        q = np.flatnonzero(where)
        if q.size:
            rgb[idx[q]] += c[tone]*(level if np.ndim(level)==0 else level[q,None])
    # The stripe wraps all the way round the rod. The inner sugar
    # becomes visible as the hands stretch the two ends apart.
    direction = np.where((hand==1)&bool(pair),-1.,1.).astype(np.float32)
    stripes = np.cos(6.283*(d*(1.25-.4*draw)+st["wrap"]-st["twist"]*direction))
    if not cut:
        end = st["length"]+.25*np.sin(1.4*st["time"]+hand*3.14)
        width = r | (d<.87+.5*low) | ((stripes>.13)&(draw<.62))
        rod = (d<end)&near&width
        lay(i,rod,"coral",.59+.26*low)
        lay(i,rod & (stripes>.44),"cream",.82)
        lay(i,near & (abs(d-end)<.135),"heart",.96)
        lay(i,~near & r & (d<end)&(stripes>.37),"berry",.23+.45*go)
    else:
        # The candy breaks along black seams. As each piece turns we
        # see its cream cut face and a red middle, then the spiral again.
        count = ((1.82,1.22,1.55,1.) if fall else (1.08,1.55,1.,1.35))[n//16%4]
        slip = d*count-st["tumble"]+.28*pair*hand
        if fall:
            slip += .22*np.sin(2.5*st["time"]+d*3.14)+.5*hand
        dist = abs(slip-np.rint(slip))
        width = (.21+.064*low+.045*surge)*f.knob["slice"]
        sweet = (dist<width)&(near | (r & (stripes>-.12)))
        lay(i,sweet,"coral",.92)
        lay(i,sweet & (stripes>.54),"cream",.65)
        lay(i,sweet & (dist<width*.42),"heart",.98)
        lay(i,sweet & (dist>width*.80),"cream",.64)
    # Roller throws two broad folds into the sugar on every kick.
    fold = abs(d-.11-2.48*k)
    lay(i,near & (fold<.33),"berry",max(0.,1.-k)*1.1)
    lay(i,near & (fold<.15),"cream",max(0.,1.-k)*.85)
    # A fast blade stroke from the roof. The offbeat rattles loose
    # crystals on the depth rails, with a second tray on the descent.
    knife = abs(4-d-4.3*a)
    lay(i,near & (knife<.26) & ((hand==st["cut"]%2) | bool(cut)),"cream",max(0.,1.-a)*.9)
    tray = st["lid"]==fall
    z = st["lane"]
    run = np.cos(8*z+st["twist"]*4)
    lay(st["k"],tray & (run>.66-.48*low),"berry",.34+.57*go)
    sugar = st["grain"]>.94-.15*e.air-.16*surge
    lay(st["k"],sugar & ((run<-.15) | (abs(z-1+2.7*a)<.65)),"cream",.22+.69*go)
    rgb *= s.light*(1-.7*draw)
    # Each syllable prints twice, a heartbeat and its softer echo.
    age = st["stamp"][st["corner"]]
    throb = np.maximum(np.exp(-age/.67), .69*np.exp(-abs(age-.56)/.21))
    j = st["j"]
    lay(j,st["outline"] & ~st["heart"],"coral",(.02+.28*surge+.13*throb)*s.light*(1-draw))
    lay(j,st["heart"],"heart",(.035+1.2*throb+.68*surge+.14*go*bool(cut))*s.hero_light)
    # The pointed end is the centre of the X. Keep the lower arms
    # black and put a glint on each of the lobes.
    gleam = st["glint"]
    lay(j,gleam,"cream",throb*.34*s.hero_light)
    # A pair of lipstick-red lobes with pale rims follows the singer.
    centre = .64+2.76*st["pitch"]
    delta = abs(abs(d-centre)-.18)
    bright = max(h.level,np.exp(-st["note"]/.56))
    mark = near & (hand==st["side"]) & (delta<.132)
    rgb[i[mark]] *= .08
    lay(i,mark,"heart",(.74+.48*bright)*s.hero_light)
    lay(i,near & (hand==st["side"]) & (abs(delta-.152)<.025),"cream",bright*s.hero_light)
    rgb *= min(1.,.2+3.2*f.energy)
