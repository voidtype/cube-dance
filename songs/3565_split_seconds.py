"""A ruby stopwatch with a split hand in luminous radium paint. The vocal
pins the pale hand against the glass and the red hand goes on without it.
Each kick winds the spring. A clap stamps the split on the rear glass.
At the drop the hands whip together, shedding a trail of gold. Subsequent
splits run backwards, in half laps, then in four competing quarters."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "When's My Time - Original Mix", "artist": "DEL-30", "bpm": 121.59, "seconds": 429}
SWATCHES = {"ruby": "#fa0039", "gold": "#ffac17", "radium": "#fff7ac", "wine": "#a40027"}
KNOBS = {"laps": Knob(1., .35, 2.), "spring": Knob(1., .4, 1.5)}
PADS = {"split": Pad("hold","radium"), "flyback": Pad("fire","ruby")}


def setup(cube):
    x,y,z = cube.xyz.T
    # True angles, so the pointers accelerate through the corners.
    angle = (np.arctan2(x,y)/(2*np.pi))%1
    rim = cube.posts | cube.corners | (cube.rails & (abs(x)<abs(z)))
    front, back = (np.flatnonzero(rim & mask) for mask in (z>0,z<0))
    stem = np.flatnonzero(~rim)
    tick = angle[front]*48
    return dict(hero=Hero("voice",375,1060), score=Score(), front=front, back=back,
                a=angle[front], glass=angle[back], stem=stem, d=1-cube.xyz01[stem,2],
                top=y[stem]>0, right=x[stem]>0, ticks=abs(tick-np.rint(tick)),
                major=np.rint(tick).astype(int)%4==0,
                now=0., hand=0., split=0., strike=99., lock=0., kick=99., clap=99.,
                release=99., start=0, mark=0., low=0., count=0)


def draw(rgb,i,c,w):
    j = np.flatnonzero(w>.008)
    rgb[i[j]] += c*w[j,None]


def distance(x):
    return abs(x-np.rint(x))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",375,1060), now=0., hand=0., split=0., strike=99.,
                 lock=0., kick=99., clap=99., release=99., start=0, mark=0., low=0., count=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        v["count"] = s.drops
        if f.track and getattr(f.track,"phrases",None):
            phrases = f.track.phrases
            v["count"] = sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                             for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.1)
    n = e.beats-v["start"]
    lap = (v["count"]-1)%4
    reverse, echo = n//8%2, n//16%2
    scene = (s.scene+v["count"])%4
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["strike"] += b
    v["release"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    k,clap,bass = v["kick"],v["clap"],v["low"]
    if e.snap:
        v["mark"] = v["hand"]
    if s.drop or f.pad["flyback"].pressed:
        v.update(release=0., lock=0., hand=0., now=0., split=-.48, strike=0.)
    r = v["release"]
    rush = min(1.,max(0.,(12-r)*.25))
    intro = min(1.,.24+s.opened/55) if not s.drops else 1.
    go = max(s.drive*intro,rush)
    power = min(1.,.18+3*f.energy)
    # The escapement advances by teeth, the wheel behind it runs continuously.
    rate = (.027+.073*go+.033*(scene==2)+.052*rush)*f.knob["laps"]
    way = -1 if (lap==1 and rush) or (scene==3 and reverse) else 1
    v["now"] += b*rate*way
    target = round(v["now"]*48)/48 if scene!=1 else v["now"]
    v["hand"] += (target-v["hand"])*(1-np.exp(-b/.066))
    hand = v["hand"]
    v["lock"] -= b
    if h.note and r>.8:
        v.update(lock=.75+1.85*h.pitch, strike=0., split=hand)
    if 0<s.togo<6 and v["lock"]<=0:
        v["lock"] = s.togo
    held = v["lock"]>0 or f.pad["split"].held
    if not held:
        v["split"] += (hand-v["split"])*(1-np.exp(-b/(.41 if r<1 else .25)))
    split = v["split"]
    # Two counterweights on a common spindle. Later releases unfold
    # the scale into two half dials and finally four quarter dials.
    copies = (1,1,2,4)[lap] if rush else 2 if echo and go>.5 else 1
    i,angle = v["front"],v["a"]
    phase = (angle-hand)*copies
    behind = (-way*phase)%1
    span = (.086+.082*bass+.11*rush)*f.knob["spring"]
    velvet = np.clip(1.45-behind/max(span,.02),0,1)*(behind<span)
    if held:
        wait = (hand-split)*way
        arc = (behind<min(.28,abs(wait)*copies))*(.46+.28*h.level)
        velvet = np.maximum(velvet,arc)
    draw(rgb,i,c["ruby"],velvet*(.65+.33*go))
    # Raised gold indexes. Offbeat hats bring in the fine graduations.
    off = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3)
    ticks,major = v["ticks"],v["major"]
    scale = np.where(major,ticks<.15,(ticks<.06+.025*off)&(off>.16))
    draw(rgb,i,c["gold"],scale*(.39+.26*go+.25*off)*(1-.7*velvet))
    # The crown sinks and rebounds. As the kick hits, the counterweight
    # at the far end of the hand swings out into a broad ruby fan.
    recoil = .09*np.sin(7*k)*np.exp(-k*3)
    weight = distance(phase-.5-recoil)
    draw(rgb,i,c["ruby"],(weight<.023+.064*e.thump)*(.48+.42*go))
    crown = distance(angle-(.5 if reverse else 0.))
    draw(rgb,i,c["gold"],(crown<.017+.045*e.thump)*(.23+.67*e.thump))
    # A wound spring seen edge-on. The bass pulls the turns apart.
    j,d = v["stem"],v["d"]
    coil = (2.25+1.8*bass)*d+v["now"]*2*np.where(v["right"],1,-1)
    turns = distance(coil)<(.069+.051*bass)*f.knob["spring"]
    low = v["top"]==bool(echo)
    draw(rgb,j,c["ruby"],low*turns*(.22+.66*bass)*go)
    press = np.clip((.159-abs(d-1.45*k))*15,0,1)
    draw(rgb,j,c["gold"],press*(.07+.87*go))
    # The two halves of the clamp bite from the sides on the snare.
    jaws = distance(2*angle-.5)
    bite = np.clip((.089-abs(jaws-.49*min(1.,clap*1.6)))*23,0,1)
    draw(rgb,i,c["gold"],bite*max(0.,1-1.24*clap)*(.06+.85*go))
    j,a = v["back"],v["glass"]
    ghost = distance((a-v["mark"])*2)
    draw(rgb,j,c["wine"],(ghost<.064)*go*(.52+.42*e.crack))
    draw(rgb,j,c["gold"],(ghost<.039)*max(0.,1-clap)*go)
    if rush:
        draw(rgb,i,c["gold"],(behind<.23)*rush*(.84-.62*behind))
        draw(rgb,j,c["ruby"],(distance((a+hand)*copies)<.085)*rush*.65)
        draw(rgb,v["stem"],c["gold"],turns*(~low)*rush*.63)
    rgb *= s.light*(.20+.80*min(1.,max(0.,s.togo/8)))*(1-.15*h.shine)
    # The split pointer jumps to meet the ruby hand on every syllable.
    # The small hot tip continues to travel while the split is held.
    gap = distance((angle-split)*copies)
    attack = max(np.exp(-v["strike"]/.45),h.level)
    needle = gap<.032+.021*attack
    rgb[i[needle]] *= .1
    draw(rgb,i,c["radium"],needle*(.72+.47*attack)*s.hero_light)
    draw(rgb,i,c["radium"],(distance(phase)<.014)*s.hero_light*.70)
    rgb *= power
