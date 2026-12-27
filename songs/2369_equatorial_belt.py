"""Saturn wears a carnival belt. Turquoise bands rock in a figure eight around
the posts with a gold buckle following the vocal. The bass whips the fringe
sideways and the snare tosses loose beads over the top. In the break one
slow ring floats free. On the drop it hits the floor, flares flat and leaps
back twice as fast. On the return it splits into counter-tilting rings."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Saturn", "artist": "Kill The Noise, Brillz, Minxx", "bpm": 128.0, "seconds": 332}
SWATCHES = {"beads": "#00ffbb", "pool": "#00848f", "gold": "#ffae09", "glint": "#fff29d"}
KNOBS = {"hip swing": Knob(1.,.3,1.36), "fringe": Knob(1.,.35,1.65)}
PADS = {"dip": Pad("fire","beads"), "twin": Pad("hold","gold")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # The lengths differ slightly between strands, like the rows of a skirt.
    rod = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(~cube.posts & (y<0))
    roof = np.flatnonzero(~cube.posts & (y>0))
    a = np.arctan2(x,z)
    return dict(hero=Hero("voice",310,850),score=Score(),x=x,y=y,z=z,
                rod=rod,floor=floor,roof=roof,angle=a,returning=False,
                strand=np.sign(x[rod])*(abs(z[rod])-.88)*1.8,
                t=0., swing=0., flow=0., dip=99., kick=9., snap=9.,
                last=9., low=0., tone=.5, hand=1, beat=0, force=0., sit=0.)


def light(rgb,i,col,mask):
    j = np.flatnonzero(mask>.013)
    rgb[i[j]] += col*mask[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(dip=99.,kick=9.,snap=9.,returning=False,last=9.,low=0.,hand=1,beat=0,force=0.,sit=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["beat"] = 0 if s.drop else v["beat"]+int(e.beat)
    v["dip"] = 0. if s.drop or f.pad["dip"].pressed else v["dip"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["last"] += b
    v["t"] += b
    n = v["beat"]
    reverse = 1-2*(n//8%2)
    split = n//16%2
    act = (s.scene+s.drops)%3
    dip = v["dip"]
    flare = min(1.,max(0.,(12-dip)/3))
    go = max(s.drive,flare)
    if s.drop:
        v["returning"] = s.drops>=2
        track = f.track
        if track and getattr(track, "phrases", None) and track.elapsed is not None:
            v["returning"] |= any(q.kind=="chorus" and q.time<track.elapsed-16*s.span
                                  for q in track.phrases)
    second = v["returning"]
    twin = f.pad["twin"].held or (second and s.storm>.56 and (not split or act==2))
    # A sung syllable changes the hip that bears the buckle. Sustained
    # bends lift it. A displaced belt springs back after the bass drum.
    if h.note or (h.on and abs(h.pitch-v["tone"])>.18 and v["last"]>.27):
        v.update(hand=-v["hand"],tone=h.pitch,last=0.)
    if e.kick:
        v["force"] -= .57
    if e.snap:
        v["force"] += .48
    v["force"] += b*(-17*v["sit"]-5*v["force"])
    v["sit"] = np.clip(v["sit"]+v["force"]*b,-.23,.23)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.08))
    low = v["low"]
    k,p = v["kick"],v["snap"]
    v["swing"] += b*np.pi*(.11+.14*go+.25*max(flare,s.storm if s.drops else 0.))
    v["flow"] += b*reverse*(.23+go*(.64+low)+.5*flare)
    a = v["swing"]
    down = 0.
    if dip<1.45:
        down = .5+.5*np.cos(np.pi*dip/1.45)
    center = -.83*down + (.12+.11*split)*np.sin(2*a)+v["sit"]+.11*(h.level-.5)
    tilt = f.knob["hip swing"]*(.26+.19*go+.09*low)*(1-.68*down)
    lean = tilt*np.sin(a)
    twist = .24*np.cos(2*a+.7*act)
    i = v["rod"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    front = np.where(z>0,1.,.42)
    seat = np.clip(center+lean*x+twist*z,-.76,.76)
    delta = y-seat
    waist = .153+.088*low+.044*flare
    bead = np.clip((waist-abs(delta))*40,0,1)
    light(rgb,i,c["beads"],bead*front*(.68+.33*go))
    # Scalloped fringe is late to follow the turn. Each row has a gap
    # of darkness before its heavy gold terminal bead.
    length = (.31+.28*low+.14*go)*f.knob["fringe"]
    fringe = length*(.87+v["strand"]*np.sin(a*2)+.16*np.sin(4*a-x))
    skirt = -delta-waist-.05
    rows = np.sin(27*skirt+v["strand"]*4+1.7*np.sin(a))>-.18
    light(rgb,i,c["pool"],(skirt>0)*(skirt<fringe)*rows*(z>0)*(.49+.61*go))
    light(rgb,i,c["gold"],(abs(skirt-fringe)<.049)*(z>0)*(.6+.33*e.thump))
    if twin:
        other = y-(.14-center*.53-lean*x-twist*z+.13*down)
        light(rgb,i,c["beads"],(abs(other)<.146)*front*.95)
        light(rgb,i,c["gold"],(abs(other-.13)<.056)*front*.96)
        light(rgb,i,c["glint"],(abs(other)<.17)*bead*.75)
    # A kick throws the tassels up, leaving a clean space behind them.
    leap = -1+min(1.,k*1.75)*(seat+1)
    light(rgb,i,c["beads"],(abs(y-leap)<.16)*(k<.57)*front*(.3+.69*go))
    # Projection of the flared fringe on the floor. Two lobes squeeze
    # towards the centre of the front rail and part on the bass.
    j = v["floor"]
    az = v["angle"][j]
    close = np.where(v["z"][j]>.55,1.,.45)
    xfloor = v["x"][j]
    width = .15+.19*low+.14*flare
    toe = .15+.51*min(1.,k*1.73)+.13*np.sin(2*a)
    toe = 1-toe if split else toe
    reach = abs(abs(xfloor-.13*lean)-toe)
    light(rgb,j,c["beads"],(reach<width)*close*(v["z"][j]>.6)*(.43+.52*go))
    ripple = np.cos((6+2*act)*az-v["flow"]*2)
    jets = ripple>(.9-.19*low-.17*flare)
    light(rgb,j,c["pool"],jets*close*(.18+.88*go))
    light(rgb,j,c["gold"],(ripple>.955)*(v['z'][j]>0)*(.18+.84*e.thump))
    if flare:
        # A flat disk skimming the floor. The bright seam turns through
        # the audience then climbs as the ring springs back.
        flat = np.sin(4*az-v["flow"]*2) > (.41-.92*down)
        light(rgb,j,c["beads"],flat*close*flare*.97)
        light(rgb,i,c["beads"],(abs(y+down)<.24)*flare*front*.69)
    # The clap flings two beads from a hip over the shoulders. High hats
    # pick out little sparkles in the airborne fringe, away from the belt.
    j = v["roof"]
    az = v["angle"][j]
    close = np.where(v["z"][j]>.55,1.,.38)
    cross = abs(az)-(.05+1.63*p) if not split else abs(az)-(.99-1.42*p)
    light(rgb,j,c["beads"],(abs(cross)<.211)*(p<.91)*(v['z'][j]>0)*(.42+.55*go))
    if second and flare:
        # At the return a second belt breaks away from the ceiling.
        arc = abs(az)-.76*(1-down)
        light(rgb,j,c["gold"],(abs(arc)<.31+.48*down)*close*flare*.94)
        light(rgb,j,c["beads"],(abs(arc)<.18)*close*flare)
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.5)*4.6)
    light(rgb,j,c["glint"],(np.sin(11*az+v["flow"])>.65)*close*hat)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(1-.21*h.shine)
    # Gold buckle, one side at a time. Each attack opens a bright new
    # centre in the band and sends its smaller clasp to the opposite hip.
    hit = max(np.exp(-v["last"]/.44),h.level)
    fasten = (x*v["hand"]>0)
    pin = abs(delta-.16*(v["tone"]-.5))
    clasp = (pin<.043+.12*fasten+.056*hit)*(z>0)
    rgb[i] *= (1-.93*clasp)[:,None]
    light(rgb,i,c["gold"],clasp*(.7+.37*fasten)*s.hero_light)
    light(rgb,i,c["glint"],(pin<.086)*fasten*(z>0)*hit*s.hero_light)
    rgb *= min(1.,.17+3.6*f.energy)
