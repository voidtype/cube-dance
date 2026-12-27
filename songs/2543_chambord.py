"""Love My Way. Two people take different staircases inside the same tower.
Honey and lapis treads pass the windows at different heights. Each clear note
takes another step, and the climbers can see one another through the landings.
The chorus splits the tower down the front. The flights straighten, their feet
come together and from there they climb in unison. On the way out the tower
winds itself back up around them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Love My Way", "artist": "William Orbit", "bpm": 126.58, "seconds": 159}
SWATCHES = {"honey": "#ff9409", "lapis": "#1247ff", "lamp": "#fff1af", "sky": "#71dbff"}
KNOBS = {"twist": Knob(1, .35, 1.65), "tread": Knob(1, .55, 1.45)}
PADS = {"meet": Pad("hold", "lamp"), "step": Pad("fire", "sky")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.30).astype(np.float32).T
    # The front stair unfolds from the centre of the sill to the lintel.
    u = np.where(g.post, 2+y, np.where(y>0, 4-abs(x), abs(x)))
    wall = (z>.72) & (g.post | g.corner | (abs(x)<.79))
    tower = np.arctan2(x,z)/np.pi
    run = np.where(abs(z)>abs(x), x*np.sign(z), -z*np.sign(x))
    return dict(hero=Hero("lead",285,625), score=Score(), g=g, x=x,y=y,z=z, u=u,
                left=x<0, wall=wall, tower=tower, tread=np.abs(4.3*np.where(g.post,y,run)-np.rint(4.3*np.where(g.post,y,run))),
                face=np.where(z>.65,1.,.45).astype(np.float32), climb=0., turn=0., join=0.,
                high=.5, note=9., foot=0, kick=9., snap=9., clock=0., bass=0., origin=0)


def paint(rgb, tone, mask):
    mask = mask.astype(np.float32, copy=False)
    for j in range(3):
        rgb[:,j] += tone[j]*mask


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,625), climb=0.,turn=0.,join=0.,note=9.,
                 foot=0,kick=9.,snap=9.,clock=0.,bass=0.,origin=0)
    h,g = v["hero"],v["g"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    x,y,z,u = v["x"],v["y"],v["z"],v["u"]
    wall = v["wall"]
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.28))
    if s.drop:
        v.update(origin=e.beats, foot=0, note=0., high=.5)
    n = e.beats-v["origin"]
    flight = (s.scene+max(0,s.drops-1))%4
    burst = np.clip((10-s.since)/2,0,1)
    go = max(s.drive,.76*s.storm,burst)
    phrase = f.track.phrase if f.track else None
    together = (phrase.kind=="chorus" if phrase else s.storm>.57) or burst>0
    goal = float(together or f.pad["meet"].held)
    v["join"] += (goal-v["join"])*(1-np.exp(-b/(.48 if goal else 3)))
    join = v["join"]
    v["note"] += b
    if h.note or (h.on and abs(v["high"]-h.pitch)>.155 and v["note"]>.25) or f.pad["step"].pressed:
        v.update(note=0.,foot=v["foot"]+1,high=h.pitch)
    fire = max(np.exp(-v["note"]/.48), .72*h.level)
    v["climb"] += (v["foot"]-v["climb"])*(1-np.exp(-b/.11))
    v["turn"] += b*(.042+.095*go+.095*v["bass"]+.12*h.level)*f.knob["twist"]
    turn = v["turn"]+.084*v["climb"]
    rich = min(1.,.17+3.8*f.energy)
    power = (.55+.24*go+.18*e.thump+.21*burst)*rich
    width = f.knob["tread"]
    # Two interleaved helical cuts. A step has a narrow bright nosing and
    # a deep shadow under it. The bass widens each landing.
    winding = y*(1.25+.23*(flight%2)) - v["tower"] - turn
    tread = v['tread']
    cut = (.229+.058*v["bass"])*width
    shadow = np.clip((cut-tread)*14,0,1)
    back = v['face']
    blue = c["lapis"]
    gold = c["honey"]
    if join<.995:
        d = np.abs(winding-2*np.rint(winding*.5))
        edge = .216+.069*go+.041*v["bass"]
        shade = shadow*back*((z>.65) | ((x*y>0) & (z>-.72)) | ((z<-.72) & g.post & (x<0)))*(1-join)*power
        paint(rgb,gold,shade*(d<edge))
        paint(rgb,blue,shade*(d>1-edge))
    # When the well opens, a pair of gold/blue flights runs across the
    # front corners. Every other phrase they change sides or interlace.
    if join>.005:
        along = u if flight!=2 else np.abs(u-2)*2
        q = along*(3.25 if flight!=1 else 2.5)-v["climb"]*.46-v["turn"]
        delta = q-np.floor(q)
        left = (v["left"] ^ bool(n//16%2))
        if flight in (1,3):
            left = left ^ (np.floor(q).astype(int)%2==0)
        band = (delta<(.445+.17*burst)*width)*wall*join*power
        paint(rgb,gold,band*left)
        paint(rgb,blue,band*~left)
        paint(rgb,c["sky"],band*(delta<.13)*.55)
        # A second stair recedes into the open tower.
        side = g.post & (z<0) | (g.corner & (z<0)) | (g.edge==3) | (g.edge==9)
        paint(rgb,blue,side*(z>-.64)*shadow*(np.cos(y*4+turn*3+z*2)>.15)*join*power*.65)
    # Kicks run from the threshold up to both knees. The snap throws the
    # high windows wide. A line of small side lights catches the high end.
    lower = abs(u-2.8*min(1.,v["kick"]*1.55))
    paint(rgb,gold,(lower<.34)*wall*max(0.,1-v["kick"])*go)
    arch = (y>.69) & (z>.62) & (abs(abs(x)-.72*e.crack)<.26)
    paint(rgb,c["sky"],arch*max(0.,1-v["snap"]*1.55)*back*.81)
    paint(rgb,gold,g.corner*f.cube.diagonals*back*(z>0)*(x*y*(1-2*(n//8%2))>0)*(.14+.53*v["bass"])*(.4+.6*go))
    paint(rgb,c["sky"],g.corner*(z>0)*(g.grain>.91)*e.air*.65)
    # A shutter falls from the roof and splits at the threshold.
    if burst:
        opening = np.abs(u-4+min(4.,s.since*3))
        paint(rgb,c["lamp"],wall*(opening<.56)*burst*max(0.,1-s.since/2))
        paint(rgb,blue,(abs(z)<.73)*(~g.post)*(y<0)*shadow*.78*burst)
    dim = .27+.73*np.clip(s.togo/8,0,1)
    rgb *= s.light*dim*(1-.21*fire)
    # Two lanterns, each with a dark frame. In the quiet passages they
    # pass at opposite heights. The chorus puts them on the same tread.
    base = (v["climb"]*.29+.095*v["clock"]+.34*v["high"])%7.4
    pos = .15+min(base,7.4-base)
    other = 4-pos
    if flight==2 and together:
        pos = 4-pos
    if burst:
        pos = .12+min(1.,s.since/3)*pos
    center = np.where(v["left"],pos,other+(pos-other)*join)
    lamp = np.abs(u-center)
    who = v["left"]==bool(v["foot"]%2)
    bright = (.53+.62*fire+.21*h.level)*np.where(who,1.,.65+.35*join)
    border = (.235+.045*fire)*width
    rgb[wall & (lamp<border+.088)] *= .08
    halo = wall*(lamp<border)*bright*s.hero_light*rich*(.5+.5*dim)
    paint(rgb,c["honey"],halo*v["left"])
    paint(rgb,c["lapis"],halo*~v["left"])
    paint(rgb,c["lamp"],halo*(lamp<border*.58)*v["left"])
    paint(rgb,c["sky"],halo*(lamp<border*.58)*~v["left"])
