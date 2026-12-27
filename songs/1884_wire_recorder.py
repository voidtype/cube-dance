"""Like A Memory. A silver recording wire unwinds from the right rear spool,
crosses the brass head above the crowd and winds up at the left. Each syllable
stains the wire honey gold. Worn patches come back with each revolution.
The kick yanks out slack under the reels. The snare springs the clamps apart.
At the drop the wire snarls into great loops, playing the last few words back
on the bends. The second tangle plays both ways at once, then rewinds."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Like A Memory feat. Pat Fulgoni", "artist": "Technimatic", "bpm": 175.0, "seconds": 333}
SWATCHES = {"steel": "#195fae", "silver": "#87dfff", "honey": "#ff7404",
            "voice": "#fff0a1", "oxide": "#cf4511"}
KNOBS = {"spool": Knob(1., .52, 1.48), "slack": Knob(1., .25, 1.7)}
PADS = {"snag": Pad("fire", "silver"), "rewind": Pad("hold", "honey")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Both lengths measured from the playback head, down to the middle
    # of the lower bar. The far wire takes two extra turns at the sides.
    side = np.abs(z) < np.minimum(np.abs(x), np.abs(y))
    vertical = np.abs(y) < np.minimum(np.abs(x), np.abs(z))
    u = np.where(vertical, 2-y, np.where(y > 0, abs(x), 4-abs(x)))
    u = np.where(side, np.where(y>0, 2-z, 6+z),
                 np.where(z>0, u, np.where(vertical, 4-y, 4+np.sign(y)*(1-abs(x)))))
    front = (z > .72) & ~side
    # A turn of the reel has four sides on the truss.
    spindle = np.arctan2(z-.92*np.sign(z), x-.92*np.sign(x))/(2*np.pi)
    return dict(hero=Hero("voice", 315, 930), score=Score(), x=x, y=y, z=z,
                u=u, front=front, posts=vertical, angle=spindle, sign=np.sign(x),
                face=front | side, axis=cube.edges, diag=cube.diagonals, blank=np.flatnonzero(cube.corners & ~cube.diagonals),
                playback=front & (y>.76),
                thread=(np.abs(cube.xyz) > 1.255).sum(axis=1)>=2,
                weight=np.where(front,1.,np.where(side,.62,.29)).astype(np.float32),
                tape=np.zeros(512,np.float32), cursor=0., turn=0., time=0.,
                kick=9., clap=9., snag=99., since=9., pitch=.5, origin=0, bass=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,930), origin=0, kick=9., clap=9., snag=99.,
                 since=9., time=0., bass=0., turn=0., cursor=0.)
        v["tape"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    if s.drop:
        v["origin"] = e.beats
    n = e.beats-v["origin"]
    v["snag"] = 0. if s.drop or f.pad["snag"].pressed else v["snag"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["since"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["since"]>.31):
        v.update(since=0., pitch=h.pitch)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.17))
    bass, t = v["bass"], v["time"]
    syllable = max(h.level, np.exp(-v["since"]/.30))
    snag = max(0., min(1., (11-v["snag"])/3))
    go = max(s.drive,snag)
    curl = max(snag, go*(.18+.82*s.storm) if s.drops else 0.)
    reverse = (s.drops>=2 and n//16%2) ^ bool(f.pad["rewind"].held)
    way = -1 if reverse else 1
    v["turn"] += b*way*f.knob["spool"]*(.19+.34*go+.21*bass+.25*e.thump)
    spin = np.float32(v["turn"])
    # Write a short history in beat units. A memory travels at the speed
    # of the wire and repeats on the next loop at lower intensity.
    old = int(v["cursor"])
    v["cursor"] += b*32*f.knob["spool"]
    now = int(v["cursor"])
    v["tape"][np.arange(old+1,now+1)%512] = syllable
    v["cursor"] %= 512
    x,y,z,u,w = v["x"],v["y"],v["z"],v["u"],v["weight"]
    front = v["front"]
    def lay(tone, light):
        light = light.astype(np.float32, copy=False)
        for channel in range(3):
            rgb[:,channel] += c[tone][channel]*light

    # Shiny flanges, slotted cores and a stack of turns changing hands.
    fill = .5-.46*np.cos(np.pi*t/32)
    full = np.float32(.5) + v["sign"]*np.float32(.5-fill)
    spindle = v["posts"] & ((z>0) | (x>0)) & v["axis"]
    radius = .10 + .37*full + .13*bass + .05*go
    axis = y - v["sign"]*np.float32(.19*np.sin(.21*t))
    rim = np.abs(abs(axis)-radius)
    winding = 5.4*axis+v["angle"]+spin*v["sign"]
    winding -= np.floor(winding)
    spool = spindle & (abs(axis)<radius) & (winding<.53)
    lay("steel",spool*(.48+.43*bass)*(1-.65*curl)*np.where(z>0,1.,.67))
    lay("silver",(rim<.047)*spindle*(.39+.37*e.thump)*(1-.49*curl))
    # Wire routed over the head. The scratches rotate with it.
    signed = v["sign"]*u*way
    scratch = np.sin(4.7*signed+spin*3)+.45*np.sin(11*signed+spin*7)
    route = ((y>.78) & (z>-.65)) | (v["posts"] & (axis>0) & ((x<0)==(z>0)))
    lay("silver",route*v["thread"]*(scratch>-.83)*(.32+.18*e.air)*(1-.55*curl))
    # Elastic bights. From a single kink to a second counter-wound
    # strand, then the knots bunch in the two upper corners.
    style = (s.scene + int(s.drops>=2)*2)%4
    reach = f.knob["slack"]*(.055+.079*go+.106*snag)
    bend = (.18+.22*curl)*np.sin(3.1*u+2.8*spin+1.7*v["sign"])
    tooth = (.74,.53,.87,.62)[style]
    loop = tooth*u + bend - spin*.69
    if n//8%2 and curl>.45:
        loop += .4*v["angle"]
    if style in (1,3):
        loop += .31*x*(1 if n//8%2 else -1)
    if s.drops>=2 or style==3:
        loop = np.where(x<0, tooth*u-bend+spin*.69, loop)
    d = abs(loop-np.rint(loop))
    tension = np.clip((reach*.53-d)*32,0,1)
    wire = (v["face"] | (snag>.1)) & (v["axis"] | v["diag"])
    level = (.56*go+.47*curl+.25*snag)*w*wire
    lay("steel", tension*level)
    lay("silver",(d<.024+.014*snag)*level*(.49+.4*e.air))
    # Lower slack pulled taut by the bass drum. The two stops bounce
    # apart on a snare, following the top bar round the shoulders.
    k, a = v["kick"],v["clap"]
    if k<1.18:
        pull = abs(u-(4.08-1.54*np.sin(min(1.,k)*np.pi*.74)))
        lay("honey",(pull<.09+.14*bass)*w*go*min(1.,(1.18-k)*2))
        lay("oxide",(pull<.16+.18*bass)*w*go*.67)
    if a<1.36:
        stop = abs(u-(.28+1.85*a))
        lay("silver",(stop<.205)*(.2+.59*go)*w*v["face"]*min(1.,1.36-a))
    if snag:
        # Snag runs out from the head, catches at the far reel.
        knot = abs(u-(.24+v["snag"]*1.38))
        lay("honey",(knot<.32)*snag*.78)
        lay("silver",(knot<.13)*snag*.7)
    shade = .22+.78*min(1.,max(0.,s.togo/8))
    rgb *= s.light*shade*(1-.27*syllable)
    # The word on the wire. First a single trail, then earlier words
    # appear in the curl on each side of the cube.
    lag = np.where(signed<0,u, u+3.5*(1-curl))
    word = v["tape"][(now-(lag*39).astype(int))%512]
    echo = (scratch>-.36)*word*w*(.47+.52*go)*((signed<0) | (curl>.4))
    echo *= (v["face"] & ((d<.13+.055*curl) | (route & v["thread"])))
    lay("honey", echo*(.42+.54*curl+.49*tension)*s.hero_light*shade)
    lay("voice", echo*(d<.095)*curl*s.hero_light)
    gap = abs(x-.24*(v["pitch"]-.5))
    head = v["playback"]
    lay("oxide",head*(gap<.34)*(.52+.41*syllable)*s.hero_light)
    lay("honey",head*(gap<.13+.16*syllable)*(.53+.77*syllable)*s.hero_light)
    lay("voice",head*(gap<.04+.08*syllable)*syllable*s.hero_light)
    # Only the crossing strands light in a corner, leaving a dark bobbin.
    rgb[v["blank"]] = 0
    rgb *= min(1., .23+f.energy*3.4)
