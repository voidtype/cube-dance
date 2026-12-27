"""The Bassline Kickin roos in a festival ring. Pink and acid green, taking
turns to tail-stand and snap two pale heels at the other's chin. The snare
twangs the ropes. They sink back on their tails as the beat recedes.
First drop, the kicked roo goes right over the ropes and lands head down.
Second drop, both leap, trade places overhead and carry on boxing upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bassline Kickin (Dzeko & Torres Remix)", "artist": "Pegboard Nerds", "bpm": 128.0, "seconds": 202}
SWATCHES = {"red": "#ff095d", "green": "#a6ff09", "laces": "#ffeecf", "rope": "#8221f5"}
KNOBS = {"jump": Knob(1.,.3,1.45), "tail": Knob(1.,.35,1.6)}
PADS = {"fly kick": Pad("fire","laces"), "inverted": Pad("toggle","rope")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(x)>abs(z))
    front = z>0
    return dict(score=Score(), hero=Hero("bass",48,240),
                post=np.flatnonzero(cube.posts & front),
                rope=np.flatnonzero(cube.posts & ~front),
                arms=np.flatnonzero(cube.rails & ~side & front),
                tails=np.flatnonzero(side), corners=np.flatnonzero(cube.corners & front),
                x=x, y=y, z=z, hand=np.sign(x), outer=abs(x)>.89,
                lane=abs(y)>.89, grain=cube.rng.random(cube.n).astype(np.float32),
                clock=0., foot=9., punch=9., slap=9., flip=99., flipspan=2.,
                handoff=0, hat=False, attacker=-1, round=0, base=0, leap=1,
                exchange=1, upside=1, both=False, jab=1, flick=9.)


def ink(rgb, i, col, a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += col*a[j,None]


def render(f, rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",48,240), foot=9., punch=9., slap=9., flip=99.,
                  clock=0., handoff=0, base=0, round=0, exchange=1, upside=1, flick=9., both=False)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for key in ("clock","foot","punch","slap","flip","flick"):
        st[key] += dt
    if s.drop:
        r = s.drops
        if f.track and f.track.phrases and f.track.elapsed is not None:
            ps = f.track.phrases
            r = max(r,sum(p.kind=="chorus" and (not k or ps[k-1].kind!="chorus")
                          for k,p in enumerate(ps) if p.time<=f.track.elapsed+.16*s.span))
        st.update(round=r,base=e.beats,exchange=1,upside=1,flip=99.,handoff=0)
    n = e.beats-st["base"]
    act = (s.scene+st["round"])%3
    boom = np.clip((10-s.since)/2,0,1)
    go = max(boom,s.drive)
    pull = np.clip((14-s.togo)/12,0,1)
    manual = f.pad["fly kick"].pressed
    if manual:
        st["flick"] = 0.
    if s.drop or manual or e.kick or (h.note and st["foot"]>.56):
        st["foot"] = 0.
        st["attacker"] = (1 if n//8%2 else -1)*(-1 if (n//(2 if act==2 else 1))%2 else 1)
        st["both"] = manual or (st["round"]>=2 and n%4<2) or (n//16%2 and n%8==7)
    if e.snap and st["slap"]>.56:
        st["slap"] = 0.
    hat = .36<f.audio.beat<.69 and e.air>.07
    if hat and not st["hat"] or e.snap:
        st["jab"] *= -1
        st["punch"] = 0.
    st["hat"] = hat
    # One vault, not a repeating chase. Swap colours only when the bodies cross.
    if manual or s.drop or (e.beat and go>.5 and n>0 and n%(8 if act==2 else 16)==0 and st["flip"]>4):
        st.update(flip=0.,leap=-st["attacker"],handoff=1,flipspan=1.65 if manual else 2.4,
                  double=bool(manual or st["round"]>=2 or n//16%2))
    a = min(1., st["flip"]/st["flipspan"])
    if a>=.52 and st["handoff"]:
        st["handoff"] = 0
        st["upside"] *= -1
        if st["double"]:
            st["exchange"] *= -1
    vertical = st["upside"]*(-1 if f.pad["inverted"].active else 1)
    jump = np.sin(np.pi*a)**2*f.knob["jump"]
    k,cl,jab = st["foot"],st["slap"],st["punch"]
    hit = max(0.,1-k/.93)
    mass = min(1.,.6*h.level+.62*e.rumble)
    force = max(go, float(st["flick"]<1.3))
    reach = min(1.,k*2.7)*np.clip((.94-k)*2.3,0,1)
    swing = max(0.,1-jab*1.9)
    direction = st["attacker"]
    crouch = max(1-go,pull)
    # Two silhouettes. Weight changes bend the spine across the two truss
    # chords. A recoil starts at the hips and travels to the tips of the ears.
    for side in (-1,1):
        coat = c["red" if side==st["exchange"] else "green"]
        active = side==direction or st["both"]
        lifted = jump if st.get("double",False) or side==st["leap"] else 0.
        rock = .10*np.sin(np.pi*st["clock"]*(.25+.75*go)+side)
        hip = -.42-.19*mass+.24*active*hit+.83*lifted-.09*crouch+rock
        chin = .43-.42*crouch+.19*hit*(not active)+rock+.59*lifted
        i = st["post"]
        i = i[st["hand"][i]==side]
        y = st["y"][i]*vertical
        out = st["outer"][i]
        shock = np.abs(y+.73-2.42*max(0.,k-.22))
        bow = (.24+.44*mass)*np.cos(3.3*y+side*st["clock"]*.4) + .65*reach*active
        spine = (y>hip)&(y<chin)&(out==(y>bow))
        trunk = (abs(y-hip)<.14+.11*mass) | spine | (abs(y-chin)<.135)
        ink(rgb,i,coat,trunk*(.57+.39*mass+.22*boom))
        ink(rgb,i,c["laces"],(~out)*(abs(y-chin-.03)<.055)*(.66+.4*swing))
        if not active or st["both"]:
            ink(rgb,i,c["rope"],(shock<.26)*(k<1.1)*force)
            ink(rgb,i,c["laces"],(shock<.091)*(k<1.1)*force)
        i = st["corners"]
        i = i[st["hand"][i]==side]
        high = st["y"][i]*vertical>0
        ears = high & (f.cube.diagonals[i] ^ (side==st["jab"] and swing>.3))
        ink(rgb,i,coat,ears*(.21+.34*e.air+.43*go)*(1-.8*crouch))
        ink(rgb,i,coat,~high*active*(.24+.45*hit+.24*boom)*(1-min(1.,lifted)))
        # Tails press the side beams flat. Snare stretches two violet ropes
        # from the ring posts, releasing a scatter into the opposing corner.
        i = st["tails"]
        i = i[st["hand"][i]==side]
        low = st["y"][i]*vertical<0
        d = (1-st["z"][i])*.5
        tip = (.12+.17*mass+.28*active*hit+.09*pull+.15*boom)*f.knob["tail"]
        ink(rgb,i,coat,low*(d<tip)*(.46+.42*active+.16*boom))
        ink(rgb,i,c["laces"],low*(abs(d-tip)<.049)*(.3+.64*force))
        wave = abs(d-.05-1.27*cl)
        ink(rgb,i,c["rope"],(~low)*(wave<.16+.105*boom)*force)
        ink(rgb,i,coat,(~low)*(wave<.15)*(st["grain"][i]>.51)*force)
        # A hinged pair of hind feet, one leading slightly, on parallel
        # strips of the front beam. In the air they sweep across the roof.
        i = st["arms"]
        u = side*st["x"][i]
        top = st["y"][i]*vertical>0
        if active:
            toe = .81-(.85 if st["both"] else 1.58)*reach*(.41+.59*force)
            gap = u-toe-.26*st["lane"][i]
            ink(rgb,i,coat,(~top)*(gap>-.15)*(gap<.55)*(.51+.47*force))
            ink(rgb,i,c["laces"],(~top)*(abs(gap)<.14)*(.58+.62*force))
        glove = abs(u-.77+1.24*4*swing*(1-swing)*(1 if side==st["jab"] else .43))
        ink(rgb,i,coat,top*(glove<.175)*(.51+.45*go)*(1-crouch))
        ink(rgb,i,c["laces"],top*(glove<.09)*swing*(1-crouch))
        if lifted>.01:
            arc = u-.88*np.cos(a*np.pi)*(1 if st["handoff"] else -1)
            ink(rgb,i,coat,top*(abs(arc)<.61)*min(1.,lifted*2))
            ink(rgb,i,c["laces"],top*(abs(arc)<.21)*lifted)
    i = st["rope"]
    y = st["y"][i]*vertical
    wave = abs(abs(y)-min(.8,1.34*cl))
    ink(rgb,i,c["rope"],(wave<.104+.10*boom)*(cl<.91)*go*.52)
    ink(rgb,i,c["laces"],(wave<.12)*(cl<.85)*(st["grain"][i]>.71)*go*.64)
    rgb *= s.light*(1-.79*pull)*(.76+.21*boom)*min(1.,.18+3*f.energy)
