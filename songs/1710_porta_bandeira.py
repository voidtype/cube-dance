"""LK's porta-bandeira. A blue and white sunburst unfurls from a pole that
changes hands between the two front posts. The top turns first, the skirt
half a beat later. Guitar plucks send her gold partner high round the front,
bowing down on a held chord. The kick lifts the hem, bass opens the pleats
and a snare whips the free end. They dance slowly face to face in the break.
At the drop she winds it tight, spins backwards and opens the rose reverse.
The next time the two halves peel off in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"LK (Full Length Instrumental Version)", "artist":"DJ Marky & XRS Featuring Stamina MC",
        "bpm":173.74, "seconds":359}
SWATCHES = {"sky":"#009bff", "silk":"#c3f5ff", "rose":"#ff1263", "gold":"#ff9400", "braid":"#ffe66c"}
KNOBS = {"twirl":Knob(1,.35,1.85), "pleats":Knob(1,.6,1.6)}
PADS = {"curtsy":Pad("fire","gold"), "reverse":Pad("toggle","rose")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Unroll the skirt in side lengths, zero in front, and the dance floor
    # in the plane facing the audience, zero at the foot of the stage.
    def roll(a,b):
        size = np.maximum(np.abs(a),np.abs(b))
        a,b = a/size,b/size
        return .5*np.where(b>=np.abs(a),a,np.where(a>=np.abs(b),2-b,
                         np.where(-b>=np.abs(a),4-a,6+b)))
    j = np.flatnonzero(z>.79)
    u = roll(x,z)
    return dict(score=Score(), hero=Hero("lead",285,710), u=u, y=y, x=x, z=z,
                face=j, dance=roll(x[j],-y[j]), wind=np.arctan2(y,x),
                outer=(np.abs(x)+np.abs(z)>1.87), front=(z>.74),
                hem=np.abs((u%1)-.5), high=(y>.77)&(z>-.6)&cube.rails, low=(y<-.77)&(z>-.6)&cube.rails, t=0., turn=0., spin=0., pulse=9.,
                flick=9., bow=9., step=0., feet=0., pitch=.5, pluck=9., hand=1,
                start=0, bass=0., count=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,710), pulse=9.,flick=9.,bow=9.,pluck=9.,
                 t=0.,turn=0.,step=0.,feet=0.,spin=0.,bass=0.,start=0,count=0,hand=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,turn=0.,spin=0.,hand=-v["hand"],count=s.drops)
        if f.track and f.track.phrase:
            v["count"] = max(s.drops,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                         for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12))
    n = e.beats-v["start"]
    second = v["count"]>0 and v["count"]%2==0
    burst = np.clip((10-s.since)/2,0,1)
    go = max(s.drive,burst)
    v["pulse"] = 0. if e.kick or s.drop else v["pulse"]+b
    v["flick"] = 0. if e.snap else v["flick"]+b
    v["pluck"] += b
    v["bow"] += b
    v["t"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.19))
    t,bass = v["t"],v["bass"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["pluck"]>.28):
        v.update(pluck=0.,pitch=h.pitch)
        v["step"] += (.22+.26*h.pitch)*(-1 if n//16%2 else 1)
        v["spin"] += .18
    if f.pad["curtsy"].pressed or (h.on and h.held>.46 and v["bow"]>4):
        v["bow"] = 0.
    if e.beat and n%8==0 and not s.drop and s.since>4:
        v["hand"] *= -1
    hand = v["hand"]
    v["feet"] += (v["step"]-v["feet"])*(1-np.exp(-b/.15))
    kick,flick = v["pulse"],v["flick"]
    act = (s.scene+v["count"])%4
    # A full turn projects to a sweep, with the loose corner dragging.
    # The bottom of the banner turns the other way after the second catch.
    push = v["spin"]*(1-np.exp(-b/.18))
    v["spin"] -= push
    speed = .033+(.105 if act in (0,3) else .07)*go+.16*burst
    rose = bool(v["count"]%2) ^ f.pad["reverse"].active
    v["turn"] += (-1 if rose else 1)*(speed*b+push*.22)*f.knob["twirl"]
    y,u,x = v["y"],v["u"],v["x"]
    split = second and s.storm>.5
    phi = TAU*(v["turn"]-(1-y)*.25*speed)
    if split:
        phi = np.where(y<0, -phi+np.pi, phi)
    wave = np.sin(phi)
    side = hand if not split else np.where(y<0,-hand,hand)
    # Distance along the cloth from the pole, curling round a side.
    along = (.5+side*u+.09)%4-.09
    ripple = .082*np.sin(8*along-3.4*t+y*2)*f.knob["pleats"]
    close = min(1.,s.togo/8)
    reach = (.37+.13*go+.26*bass+.39*wave+ripple+.22*e.crack)*(.48+.52*close)
    if burst:
        reach = reach*(1-burst)+burst*(1.31+.24*wave-1.06*max(0.,1-s.since/.85))
    cloth = (along>=0)&(along<reach)&(np.abs(y+.12*np.sin(phi+along*3))<1.08)
    # Wedges of satin with dark ribs and a rolled white selvedge.
    ribs = (v["wind"]*(1.91 if act!=2 else 2.55)+.34*wave+ripple+.09*t)%1
    shade = (.55+.38*go+.22*burst)*(.7+.3*np.cos(12*along-2*t))
    tone = c["rose"] if rose else c["sky"]
    ink = cloth&(ribs<.54)
    rgb[ink] = shade[ink,None]*tone
    rib = cloth&(ribs>.84)
    rgb[rib] = shade[rib,None]*c["silk"]*.87
    pole = v["front"]&(x*hand<-.8)&v["outer"]
    rgb[pole] = c["braid"]*(.38+.48*e.thump)
    edge = (np.abs(along-reach)<.056)&(along>0)
    rgb[edge] = c["silk"]*(.55+.45*e.crack)
    # The drumline under the dance. Kick scoops a scallop out of each
    # bottom corner. A snare snaps the same shape across the canopy.
    hem = v["hem"]
    foot = np.abs(hem-.49*min(1.,kick*1.55))
    weight = (.28+.72*go)*np.where(v["z"]>0,1.,.48)
    if kick < .78:
        i = np.flatnonzero(v["low"]&(foot<.094))
        rgb[i] += weight[i,None]*c["gold"]
    crest = np.abs(hem-.5*max(0.,1-1.4*flick))
    if flick < .75:
        i = np.flatnonzero(v["high"]&(crest<.088))
        rgb[i] += weight[i,None]*c["silk"]
    flute = np.abs(np.sin(3*np.pi*y+2*wave+np.sign(x)*t*.85))
    pleat = f.cube.posts & (flute<.12+.33*bass) & ~pole
    i = np.flatnonzero(pleat)
    rgb[i] += weight[i,None]*(.35+.62*bass)*tone
    if burst:
        # Rosettes on the two free corners of the unfurled flag.
        rosette = (np.abs(y)>.72)&(np.abs(x)>.73)&v["front"]
        rgb[rosette] = (c["rose"] if not rose else c["sky"])*burst
    rgb *= s.light*(.24+.76*close)*(1-.22*h.shine)
    # Gold courtier. The crest always points back at the pole.
    j = v["face"]
    bend = np.sin(np.pi*min(1.,v["bow"]/1.6))
    centre = v["feet"]+.13*np.sin(1.12*t)-hand*.4*bend
    gap = ((v["dance"]-centre+2)%4-2)*hand
    hit = max(np.exp(-v["pluck"]/.47),h.level)
    width = .108+.092*hit+.08*bend
    rgb[j[(gap>-width-.205-.1*hit)&(gap<width+.053)]] *= .04
    coat = np.abs(gap)<width
    plume = (gap<-width-.036)&(gap>-width-.16-.1*hit)
    rgb[j[coat]] = c["gold"]*(.67+.5*hit)*s.hero_light
    rgb[j[plume]] = c["braid"]*(.6+.54*hit)*s.hero_light
    rgb *= min(1.,.19+3.5*f.energy)
