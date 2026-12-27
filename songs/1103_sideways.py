"""A sideways smile typed in sky blue and tangerine. Two eyes blink to the break,
then the bass tips the punctuation upright and the grin curls up both posts.
The melody knocks a glint from tooth to tooth. On the next return the face
takes the long way round, its dimples pulling two smaller smiles out of the sides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "Smile", "artist": "Netsky", "bpm": 175.0, "seconds": 330}
SWATCHES = {"sky": "#009cff", "glint": "#cbfaff", "peel": "#ff5003",
            "pulp": "#ffac14", "blush": "#ff2510"}
KNOBS = {"grin": Knob(1., .66, 1.25), "eyes": Knob(1., .55, 1.4)}
PADS = {"wink": Pad("fire", "sky"), "tumble": Pad("fire", "peel")}


def setup(cube):
    at = Place(cube)
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Clockwise square arc length in edges, zero at the middle of the brow.
    loop = np.where(abs(y) > abs(x), np.where(y > 0, x*.5, 2-x*.5),
                    np.sign(x)*(1-y*.5))
    face = np.flatnonzero((abs(z) > .78) & (np.maximum(abs(x),abs(y)) > .78))
    side = np.flatnonzero((abs(z) <= .78) & ~at.post)
    return dict(score=Score(), hero=Hero("lead", 300, 1180), face=face,
                front=z[face]>0, u=loop[face], side=side, v=z[side]*.5,
                brow=y[side]>0, right=x[side]>0, clock=0., kick=9., blink=9.,
                wink=1, t=99., turned=False, turns=0, note=9., tooth=0, pitch=.5,
                fast=0., slow=0., start=0, low=0., tumble=9.)


def arc(d):
    return d-4*np.rint(d*.25)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(clock=0., kick=9., blink=9., t=99., turned=False, turns=0,
                  note=9., fast=0., slow=0., start=0, low=0., tumble=9.,
                  hero=Hero("lead", 300, 1180))
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    for key in ("clock", "kick", "blink", "t", "note", "tumble"):
        st[key] += dt
    if e.kick:
        st["kick"] = 0.
    if e.snap or f.pad["wink"].pressed:
        st["wink"] *= -1
        st["blink"] = 0.
    if f.pad["tumble"].pressed:
        st["tumble"] = 0.
    # The quiet pickup and the mid-song pause have no deck cues. Listen for
    # the first sustained jump in the unnormalised signal, even without a grid.
    wave = f.audio.wave
    power = float(np.mean(np.abs(wave))) if wave is not None and len(wave) else f.energy
    st["fast"] += (power-st["fast"])*(1-np.exp(-dt/.65))
    st["slow"] += (power-st["slow"])*(1-np.exp(-dt/12))
    surge = st["clock"] > 16 and st["fast"] > max(.065, 1.65*st["slow"])
    if s.calm > 6 and st["t"] > 16:
        st["turned"] = False
    if (s.drop and st["t"] > 20) or (st["t"] > 24 and not st["turned"] and (surge or e.drop)):
        st.update(t=0., turned=True, turns=st["turns"]+1, start=e.beats, kick=0.)
    n = e.beats-st["start"]
    act = n//32 % 4
    age = st["t"]
    big = max(0., min(1., (12-age)/3))
    # Re-type the two dots in the pause. Each eight beats of the break
    # a new echo reaches the side rails, then the eyes come to life.
    build = min(1., max(0., (s.calm-24)/32)) if not st["turned"] else 0.
    weight = min(1., max(0., (st["fast"]-.025)*6))
    go = max(big, s.drive*(.35+.65*weight))
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.14))
    bass = st["low"]
    kick = np.exp(-st["kick"]/.48)
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.17 and st["note"]>.24):
        st.update(note=0., pitch=h.pitch, tooth=st["tooth"]+1)
    shine = max(h.level*.65, np.exp(-st["note"]/.53))

    # Swing the whole glyph round the bezel. A small overshoot gives it weight.
    upright = st["turned"]
    extra = st["turns"] % 2 == 0
    swivel = min(1., age/(1.35 if extra else .83))
    turn = (3 if extra else -1)*(1-swivel)**3 if upright else -1.
    turn += 4*min(1.,st["tumble"]/2)**2
    sway = np.sin(st["clock"]*np.pi/4)*(.035+.065*(act==1))
    u = st["u"]-turn-sway*(1-big)
    front = st["front"]
    i = st["face"]
    rear = (.09+.11*go+.35*big+.26*build) if upright or s.opened >= 16 else .06
    edge = np.where(front, 1., rear).astype(np.float32)
    if upright and age > 12:
        edge *= front | (abs(arc(u))<.5) | ((abs(arc(u))>1.55) & (act==1))
    blink = max(0., 1-abs(st["blink"]-.14)/.24)
    look = (.18+.10*st["pitch"]+.035*(n//8%2))
    # Eyelids shut down to a hairline on the snare. The other eye pops open.
    wink = st["wink"]*(1 if n//16%2 else -1)
    lid = blink*np.where(u*wink>0, 1., -.42) if upright else blink
    eye = abs(abs(arc(u))-look)
    width = (.098+.035*go+.032*kick)*f.knob["eyes"]*(1-.82*lid)
    eyes = np.clip((width-eye)*64+.5, 0, 1)
    iris = (eye < .038+.032*e.air)*(1-np.maximum(0,lid))
    eyes_rgb = eyes[:,None]*(c["sky"] + c["glint"]*(.24+.56*shine)*iris[:,None])

    # The bass curls the mouth up the cheeks. Kick throws its two corners
    # out, then a pair of tangerine ripples comes back towards the middle.
    lip = arc(u-2)
    d = abs(lip)
    spread = (.58+.10*go+.30*bass+.21*kick+.14*big+.14*build)*f.knob["grin"]
    if act == 2:
        spread += .15*np.sign(lip)*(1 if n//8%2 else -1)
    smile = np.clip((spread-d)*60, 0, 1)
    teeth = (lip*(6 if act in (1,3) else 4)+.5)
    cuts = abs(teeth-np.rint(teeth))<.08+.09*kick
    body = smile*(1-cuts*(.98 if upright and age>3 else .13))
    roll = np.clip(1-abs(d-(1.15-1.4*st["kick"]))*6,0,1)
    tips = np.clip(1-abs(d-spread+.08)*8,0,1)
    smile_rgb = c["peel"]*(body*(.52+.22*go+.29*big))[:,None]
    smile_rgb += c["pulp"]*((.25+.58*go)*roll*smile+tips*(.38+.62*e.crack))[:,None]
    smile_rgb += c["blush"]*((d>spread+.045)&(d<spread+.14))[:,None]*go
    rgb[i] += (eyes_rgb+smile_rgb)*edge[:,None]

    # Depth rails carry a snare out of the two dimples. In full flight
    # they become a second pair of eyes and a short grin on either side.
    v, brow = st["v"], st["brow"]
    echo = min(1., .13+.34*go+.4*big+.15*(act==3)+.4*build)
    winkside = st["right"] == (wink>0)
    pair = brow & (abs(abs(v)-.20)<.075+.055*kick)
    curve = ~brow & (abs(v)<.08+.24*bass+.065*big)
    wave_out = np.clip(1-abs(v-.42+1.25*st["blink"])*7,0,1)
    j = st["side"]
    rgb[j] += c["sky"]*(pair*echo*(1-.8*blink*winkside))[:,None]
    rgb[j] += c["peel"]*(curve*echo*(.6+.4*e.thump))[:,None]
    rgb[j] += c["pulp"]*(wave_out*go*(.5+.45*winkside))[:,None]
    rgb *= (1-.20*shine)*s.light*min(1.,.28+s.togo/10)

    # Each lead attack picks a different tooth. Double glints after the long turn.
    tooth = (.12+.16*round(st["pitch"]*3))*(-1 if st["tooth"]%2 else 1)
    gap = abs(d-abs(tooth)) if upright and extra else abs(lip-tooth)
    star = np.clip((.124-gap)*38,0,1)*shine
    rgb[i] += (star*edge*s.hero_light)[:,None]*c["glint"]
    rgb *= (.18+.82*min(1.,f.energy*3))*(.63+.37*go+.19*big+.25*build)*(.48+.52*max(big,weight,build))
