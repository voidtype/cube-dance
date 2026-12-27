"""Talkbox at the weigh-in. Brick and Blue crowd in along the lintel,
trading lines through square jaws with luminous teeth. The sub winds their
gloves up, the kick throws a punch and the snare whips a head round.
On the shout both faces squash back against the side walls, then spring in.
After the long silence the two try to talk over one another in double time."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Talkbox - Original Mix", "artist":"DJ Fresh", "bpm":177.0, "seconds":281}
SWATCHES = {"brick":"#ff3906","blue":"#006aff","left":"#ffb044","right":"#00e8ff","teeth":"#fff8d8"}
KNOBS = {"mouth":Knob(1,.35,1.45),"reach":Knob(1,.45,1.35)}
PADS = {"shout":Pad("fire","teeth"),"heckle":Pad("hold","brick")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    front = (z>.73)
    rail = abs(x)<abs(y)
    fighters = []
    for sign in (-1,1):
        mine = sign*x>=0
        i = np.flatnonzero(mine & front & rail & (y>0))
        j = np.flatnonzero(mine & front & ~rail)
        k = np.flatnonzero(mine & front & rail & (y<0))
        m = np.flatnonzero(mine & ~front & (abs(z)<abs(x)) & (abs(z)<abs(y)))
        fighters.append((i,1-abs(x[i]),j,y[j],k,1-abs(x[k]),m,(.78-z[m])*.59,y[m]>0))
    return dict(back=np.flatnonzero(cube.posts & (z<0)),x=x,y=y,fighters=fighters,score=Score(),voice=Hero("voice",310,1140),
                turn=0,line=0,quiet=0.,rounds=0,clock=0.,syllable=9.,pitch=.5,
                shout=99.,punch=9.,slap=9.,hook=0,target=0,words=np.zeros(2),
                jaw=np.zeros(2),start=0,air=0.,hush=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",310,1140),quiet=0.,rounds=0,clock=0.,syllable=9.,
                 shout=99.,punch=9.,slap=9.,words=np.zeros(2),jaw=np.zeros(2),start=0)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    for name in ("syllable","shout","punch","slap"):
        v[name] += b
    # The deck calls much of the fight a verse. Listen for the bell coming
    # back after a genuine rest, even with no phrase information.
    if s.drive<.36:
        v["quiet"] += b
    bell = v["quiet"]>13 and s.drive>.63 and e.beat and v["shout"]>24
    if s.drive>.63 and e.beat:
        v["quiet"] = 0.
    if s.drop or bell or f.pad["shout"].pressed:
        v.update(shout=0.,start=e.beats,punch=0.,slap=0.)
        v["rounds"] += 1
        v["words"][:] = 1.
    n = e.beats-v["start"]
    act = n//32%4
    t = v["shout"]
    wide = max(0,min(1,(10-t)*.5))
    go = max(wide,s.drive)
    v["hush"] += (float(s.calm>4 and not wide)-v["hush"])*(1-np.exp(-b/.8))
    hush = v["hush"]
    # In the first argument each finishing phrase hands the mic across.
    # In the last, high and low vowels belong to different mouths.
    fast = v["rounds"]>=2
    if e.kick:
        v["punch"] = 0.
        v["hook"] ^= 1
    if e.snap:
        v["slap"] = 0.
        v["target"] = 1-v["turn"]
    v["words"] *= np.exp(-b/.32)
    new = h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["syllable"]>.23)
    if new:
        if fast and act%2:
            v["turn"] = int(h.pitch>.47)
        elif v["syllable"]>.95 or v["line"]>= (2 if fast or n//8%2 else 4):
            v["line"] = 0
            v["turn"] ^= 1
        v["syllable"],v["pitch"] = 0.,h.pitch
        v["line"] += 1
        v["words"][v["turn"]] = 1.
    both = t<2 or f.pad["heckle"].held or (go>.65 and act==3 and n%8>=6)
    if both and new:
        v["words"][:] = 1.
    jab = min(1.,v["punch"]/.22)*max(0.,1-(v["punch"]-.22)/.56)
    recoil = np.exp(-v["slap"]/.46)
    squash = max(0.,1-t/3)**2
    bass = min(1.,e.rumble)
    build = np.clip(1-s.togo/12,0,1)
    v["air"] += (e.air-v["air"])*(1-np.exp(-b/.17))
    for a,(i,brow,j,y,k,fist,m,wall,high) in enumerate(v["fighters"]):
        suit,trim = (c["brick"],c["left"]) if not a else (c["blue"],c["right"])
        talking = a==v["turn"] or both
        volume = max(v["words"][a], h.level*talking, float(t<.85), .84*f.pad["heckle"].held)
        v["jaw"][a] += (volume-v["jaw"][a])*(1-np.exp(-b/(.044 if volume>v["jaw"][a] else .16)))
        word = v["jaw"][a]
        hit = recoil if a==v["target"] else 0.
        power = .38+.16*go+.22*word+.15*wide
        # Forehead against forehead. Brows retreat towards the temples,
        # revealing an angry slit of light following the opposite fighter.
        reach = .42+.145*(n//8%4)+.25*build+.13*word-.18*hush
        reach = np.clip(reach*f.knob["reach"]-.46*squash-.33*hit,.14,.99)
        eye = abs(brow-reach+.17)
        blink = .05+.105*word+.04*go
        power *= 1-.77*hush
        rgb[i] = ((brow<reach)&(eye>blink+.045))[:,None]*suit*power
        rgb[i[eye<blink]] = trim*(.57+.36*word)
        rgb[i[abs(brow-reach)<.04]] = c["teeth"]*(.22+.6*hit)
        # Open a black mouth, teeth travelling with the chin. The speaker's
        # upper lip rises with pitch while the listener recoils on the crack.
        hinge = .28+.21*(v["pitch"]-.5)*talking+.23*hit-.13*e.thump
        chin = max(-.69,hinge-.11-(.68*word+.22*squash)*f.knob["mouth"])
        skull = (y>hinge+.095)&(y<.96-.45*hush)
        if act in (1,3) and go>.5:
            # Segmented metal cheeks buckle inward at the impact.
            skull &= abs(y-hinge-.38-.17*hit)>.045+.12*hit
        jaw = (y<chin)&(y>chin-.29-.12*bass)
        teeth = ((y>=chin)&(y<chin+.074))|((y<=hinge+.095)&(y>hinge))
        rgb[j] = (skull|jaw)[:,None]*suit*power
        rgb[j[teeth]] = (trim*(1-word)+c["teeth"]*word)*(.56+.42*volume)
        rgb[j[abs(y-chin+.135)<.061]] = trim*(.45+.52*word)
        # Different hands throw a hook and a counterpunch. Sub rolls back
        # the glove and the kick drives it right to the centre line.
        active = a==v["hook"] or n//16%2 or wide
        knuckle = .34-.21*bass+.55*jab*bool(active)+.18*hit
        glove = abs(fist-knuckle)<.16+.15*bass
        if act==2 and go>.5:
            # Uppercut. The glove leaps off the rail to the other jaw.
            glove &= fist<.72-.54*jab
            rgb[j[abs(y+.82-.83*jab)<.14]] = trim*(.3+.55*jab)
        rgb[k] = glove[:,None]*suit*(.22+.4*go+.25*jab)
        rgb[k[abs(fist-knuckle-.13)<.066]] = trim*(.25+.59*jab)*(.35+.65*go)
        rgb[k] *= 1-hush
        # On impact flatten against the two walls. Sound leaves the mouth
        # in a row of diminishing blocks, with a second row on the shout.
        age = v["slap"] if a==v["target"] else v["punch"]
        shock = abs(wall-1.34*age)<.20
        echo = abs((wall*3.4-v["clock"]*.68)%1-.5)<.21
        show = (high if a==v["target"] else ~high)
        panel = (wall<.17+.39*go+.4*squash)&(show|bool(wide))&echo
        rgb[m] = panel[:,None]*suit*(.23+.33*go+.25*wide)
        rgb[m[shock & show]] = trim*(.27+.45*go)
        rgb[m[(wall<.88*squash)&~show]] = suit*.76
        rgb[m[high & (abs(wall-.74)<.045)]] = trim*v["air"]*go
        rgb[m] *= 1-hush
    if wide>0:
        # Their profiles strike the far uprights and ricochet in opposite directions.
        r = v["back"]
        z = v["y"][r]*np.sign(v["x"][r])
        rim = (abs(z-.54*np.sin(t*2.5))<.26+.25*squash)
        rgb[r[rim]] = np.where(v["x"][r[rim],None]>0,c["right"],c["left"])*wide*.53
    rgb *= min(1,.16+f.energy*3)*s.light*(1-.68*build)*(.89+.35*wide)
