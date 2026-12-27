"""Come Out Swinging. A red cotton strip winds over the thumb, across the
fingers and three times around the wrist. The guitar bares four knuckles.
Every kick braces the feet and the snare tugs the loose end. On the chorus
the entire wrap shoots across the ring, buckling the ropes behind it. The
second round is an uppercut and the last is a left and right combination."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Come Out Swinging", "artist": "The Offspring", "bpm": 180.2, "seconds": 167}
SWATCHES = {"cotton":"#fe1014", "cut":"#ff4922", "claret":"#ac0014", "bone":"#ffe1c6"}
KNOBS = {"Binding": Knob(1.,.58,1.45), "Reach": Knob(1.,.55,1.6)}
PADS = {"Cross": Pad("fire","cut"), "Southpaw": Pad("toggle","bone")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Each hand has three branches. Rotate the seam through the individual
    # truss tubes, so the binding actually walks round the wrist.
    hands = {}
    for corner in (3,7,1,5):
        delta = (cube.corner_xyz[corner]-cube.xyz)*np.sign(cube.corner_xyz[corner])
        i = np.flatnonzero((g.near==corner)&(g.gaps[:,corner]<.48))
        p = delta[i]
        axis = p.argmax(1)
        b = np.arange(len(i))
        theta = np.arctan2(p[b,(axis+1)%3]-.095,p[b,(axis+2)%3]-.095)
        hands[corner] = i,g.gaps[i,corner],axis,theta.astype(np.float32)/6.283,cube.diagonals[i]
    back = np.flatnonzero(z<-.78)
    low = np.flatnonzero(cube.rails & (y<0))
    return dict(hero=Hero("stab",370,1290),score=Score(),hands=hands,
                routes={(k,b):cube.route(k,k^b) for k in hands for b in (2,4)},
                back=back, high=y[back], across=x[back], low=low,
                toe=np.where(abs(x)<abs(z),x,z)[low], side=z[low],
                clock=0., kick=9., pull=9., note=9., tap=0, round=0, base=0,
                blow=99., start=3, bit=4, combo=0, wind=0., turn=0., weight=0.)


def ink(rgb,i,c,a):
    j = np.flatnonzero(a>.01)
    if j.size:
        rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(kick=9., pull=9., note=9., blow=99., round=0, base=0,
                  wind=0., turn=0., weight=0., hero=Hero("stab",370,1290))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st.update(base=e.beats,round=s.drops,combo=0)
        if f.track and f.track.phrase:
            st["round"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                              for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-st["base"]
    rnd = st["round"]
    south = bool(n//16%2) ^ f.pad["Southpaw"].active
    hand = 7 if south else 3
    st["clock"] += dt
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["pull"] = 0. if e.snap else st["pull"]+dt
    st["note"] += dt
    st["blow"] += dt
    if h.note:
        st.update(note=0., tap=st["tap"]+1)
    if e.beat and n%4==0:
        st["turn"] += 1.
    st["wind"] += (st["turn"]-st["wind"])*(1-np.exp(-dt/.48))
    st["weight"] += (e.rumble-st["weight"])*(1-np.exp(-dt/.22))
    bass = st["weight"]
    peak = min(1.,max(0.,(11-s.since)/3))
    go = max(peak,s.drive)
    tension = min(1.,max(0.,(10-s.togo)/8))
    size = f.knob["Binding"]
    guard = s.storm>.61 and rnd>0
    # Combos change lead hand every eight beats. A single shot must
    # connect before a second can leave, even over rolling fills.
    cross = guard and st["blow"]>1.38 and (e.snap or (e.beat and n%4==0))
    if s.drop or cross or f.pad["Cross"].pressed:
        swing = st["combo"]
        bit = 2 if (rnd+swing//2+s.scene)%3==2 else 4
        start = hand^(4 if swing%2 else 0)
        if bit==2 or (n//8%2 and swing%2):
            start ^= 2
        st.update(blow=0.,start=start,bit=bit,combo=swing+1)
    k,a,b = st["kick"],st["pull"],st["blow"]
    hit = np.exp(-st["note"]/.38)
    # The crouch. A pair of broad soles spring apart from centre on
    # the kick. Footwork switches from sidesteps to a forward lunge.
    toe = st["toe"]
    i = st["low"]
    gap = abs(toe-.21*np.sin(1.14*st["clock"])*(1 if n//8%2 else -1))
    position = .24+.46*min(1.,k*1.65)
    sole = np.clip((.09+.11*bass-abs(gap-position))*31,0,1)
    ink(rgb,i,c["claret"],sole*(.15+.62*go))
    ink(rgb,i,c["cut"],sole*max(0.,1-k)*go*(st["side"]>0))
    # One hand wraps, the other guards. When the rolls change hands a
    # third turn appears on the far side of the thumb.
    duck = n//8%2 and not guard
    order = (hand,hand^6,hand^2,hand^4) if duck else (hand,hand^4,hand^6,hand^2)
    for j,corner in enumerate(order):
        i,d,axis,angle,lace = st["hands"][corner]
        lead = j==0
        if j==3 and not guard:
            continue
        extra = (n//8+j)%3
        extent = (.32 if lead else .09)+.095*bass+.047*extra+.085*peak
        width = (.25 if lead else .18)*size+.06*tension
        seam = d*(8+extra)-angle*.58+axis*.32-st["wind"]*(1 if j%2 else -1)
        roll = abs(seam-np.rint(seam))<width
        cloth = (roll | ((d<(.118 if lead else .079))&~lace)) & (d<extent)
        power = (.82+.17*peak if lead else .19+.27*go) if j<2 else .39*go
        ink(rgb,i,c["cotton"] if j<2 else c["claret"],cloth*power)
        # Snare yanks an entire band away from the hand. In the build
        # it winds back in, leaving the torn seam hanging from the teeth.
        edge = .09+.42*min(1.,a*1.36)
        if tension>.4:
            edge = .58-edge
        tear = (abs(d-edge)<.069)*(axis!=extra)*max(0.,1-a)
        ink(rgb,i,c["cut"],tear*(.21+.67*go)*(1 if j<2 else .4))
        if j<2:
            # Four bright bones with black between. Each new chord hits
            # the other thumb then rolls over the back of the fingers.
            bone = (d-.092)*12.5
            finger = (bone>=0)&(bone<4)&(bone%1<.55)
            ring = (axis==(st["tap"]+j)%2)&finger
            spark = max(hit,.58*h.level)*(1.17 if st["tap"]%2==j else .34)
            ink(rgb,i,c["bone"],(ring | (lace & lead))*spark)
    # A punch sets the back ropes oscillating. Both horizontal runs
    # jump in sympathy with the impact then settle back into two lines.
    i,y,x = st["back"],st["high"],st["across"]
    after = max(0.,b-.73)
    recoil = np.exp(-after/1.35)*(b>=.73)
    offset = .46*np.sin(after*6.4)*recoil
    taut = abs(abs(y-offset-.09*x)-(.27+.32*bass))
    ink(rgb,i,c["claret"],(taut<.12+.09*go)*go*.72)
    ink(rgb,i,c["cut"],(abs(y)>.77)*(abs(x+offset)<.29+.61*recoil)*recoil*.89)
    rgb *= s.light*(1-.74*tension)*(1-.15*hit)
    if b<2.6:
        # Fully extend in three quarters of a beat, stop dead, retract.
        p = min(1.,b/.75)
        fist = .05+.92*(1-(1-p)**1.5)-.88*min(1.,max(0.,b-1.)/1.5)**2
        blows = [st["start"]]
        if rnd>=3 and peak:
            blows.append(st["start"]^(st["bit"]^6))
        for start in blows:
            i,u = st["routes"][start,st["bit"]]
            behind = fist-u
            tail = np.clip(1-behind/(1.17*f.knob["Reach"]),0,1)*(behind>0)
            glove = np.clip((.18-abs(behind))*45,0,1)
            bone = (abs(behind+.05)<.077) | ((behind>.08)&(behind<.14))
            power = min(1.,(2.6-b)*2)*s.hero_light
            rgb[i] *= (1-np.clip((.25-abs(behind))*35,0,1)*power)[:,None]
            ink(rgb,i,c["cotton"],np.maximum(glove,tail)*power)
            ink(rgb,i,c["bone"],bone*power*(.66+.34*recoil))
            i,d,axis,angle,lace = st["hands"][start^st["bit"]]
            ink(rgb,i,c["cut"],(abs(d-after*.56)<.15)*recoil*s.light)
    rgb *= min(1.,.14+3*f.energy)
