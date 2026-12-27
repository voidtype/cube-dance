"""Animals behind the speaker cloth. The pupils follow the knocks. A low
pounce folds two purple forelegs, a clap bristles the whiskers and each
wooden pluck rakes three lime claws down the front. In the break the eyes
peer through the tears. The first escape splits the bottom seam, the next
turns the cat upside down. Finally two cats claw their way out together.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Animals - Original Remix", "artist": "Martin Garrix", "bpm": 128.0, "seconds": 303}
SWATCHES = {"fur":"#7912ff", "tear":"#c30aff", "iris":"#baff00", "claw":"#f0ffb4"}
KNOBS = {"reach":Knob(1.,.4,1.45), "pupil":Knob(1.,.34,2.3)}
PADS = {"rake":Pad("fire","claw"), "ambush":Pad("hold","iris")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    legs = np.flatnonzero(cube.posts | cube.corners)
    beams = np.flatnonzero(cube.rails)
    # Split the four lengthwise strips on each front leg into three claws.
    rake = np.sign((abs(x[legs])+z[legs])-1.84)
    rake[abs(abs(x[legs])+z[legs]-1.84)<.075]=0
    return dict(score=Score(), hero=Hero("lead",336,1000),
                leg=legs, side=np.sign(x[legs]), y=y[legs], front=z[legs]>0, rake=rake,
                beams=beams, up=np.sign(y[beams]), face=z[beams]>.71, return_edge=abs(x[beams])>.78,
                u=np.where(abs(x[beams])<abs(z[beams]),x[beams],z[beams]),
                glint=np.zeros((cube.n,3),np.float32), clock=0., hit=9., snap=9., start=0, pounce=99., cats=0, last=.5,
                side_hit=1, eyes=0., scratches=[], since=9., peak=.01, prev=.0, weight=0.)


def draw(rgb, i, colour, level):
    j = np.flatnonzero(level>.01)
    rgb[i[j]] += colour*level[j,None]


def render(f, rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v["glint"].fill(0)
        v.update(clock=0., hit=9., snap=9., start=0, pounce=99., cats=0, scratches=[],
                 since=9., peak=.01, prev=0., weight=0., hero=Hero("lead",336,1000))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("clock","hit","snap","pounce","since"):
        v[key]+=b
    if e.kick:
        v["hit"]=0.
    if e.snap:
        v["snap"]=0.
    if s.drop:
        v.update(pounce=0., start=e.beats, hit=0., cats=s.drops)
        if f.track and f.track.phrase:
            v["cats"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.11)
    n=e.beats-v["start"]
    t,k,p=v["clock"],v["hit"],v["pounce"]
    flip = -1 if (v["cats"] in (2,4) and p<32) or (n//32%3==2 and p>=32) else 1
    both = f.pad["ambush"].held or (v["cats"]>=5 and p<32)
    rip=min(1.,max(0.,(13-p)/3))
    run=max(s.drive,rip,.75*both)
    build=max(0.,min(1.,1-s.togo/9))
    muscle = (.22+.55*run+.23*rip)*(1-.72*build)
    v["weight"] += (max(e.rumble, f.audio.bass)-v["weight"])*(1-np.exp(-b/.12))
    low=v["weight"]
    # The short hollow attack can arrive before the tonal detector lets go.
    # Catch a renewed mid-band attack or pitch jump inside a sustained note.
    mid=float(f.audio.mid)
    v["peak"]=max(mid,v["peak"]*np.exp(-b/4))
    attack = mid-v["prev"]>.22*v["peak"] and mid>.39*v["peak"] and h.level>.17
    v["prev"]=mid
    new = h.note or (v["since"]>.24 and (attack or (h.on and abs(h.pitch-v["last"])>.21)))
    if new or f.pad["rake"].pressed or s.drop:
        v.update(side_hit=-v["side_hit"],since=0.,last=h.pitch)
        pair=s.drop or f.pad["rake"].pressed or both or (n//8%2 and h.pitch>.58)
        v["scratches"]=v["scratches"][-4:]+[[0.,0 if pair else v["side_hit"],h.pitch,flip]]
    v["eyes"] += ((.11*v["side_hit"]+.06*np.sin(t*.56))-v["eyes"])*(1-np.exp(-b/.095))
    # A pair of eyes with black pupils cut clean through, even during a pounce.
    i,u,front=v["beams"],v["u"],v["face"]
    high=v["up"]==flip
    eye=front & (high | both)
    brow=abs(abs(u-v["eyes"])-(.39-.095*build+.05*np.cos(t*.43)))
    lid=.167+.042*run+.04*h.level
    pupil=(.054+.02*(1-run))*f.knob["pupil"]
    stare = eye & (brow<lid) & (brow>pupil)
    draw(rgb,i,c["iris"],stare*(.64+.34*h.level))
    draw(rgb,i,c["claw"],stare*(brow<pupil+.045)*np.exp(-v["since"]/.3))
    # Three stiff whiskers splay out along each return. Air lights the ends.
    q=v["snap"]
    tuft = abs(u-.52+.7*min(q*1.6,1))
    whiskers = v["return_edge"] & high & (tuft<.39) & (np.cos(19*tuft)>.0)
    draw(rgb,i,c["tear"],whiskers*max(0.,1-1.46*q)*muscle)
    draw(rgb,i,c["claw"],whiskers*(tuft>.28)*min(1.,2.3*e.air)*muscle)
    # Bottom seam stretches to the sub, then bursts outwards at the drop.
    seam = abs(u) if n//16%2==0 else abs(u-.24*np.sin(t*1.55))
    slit = .13+.43*low+.18*e.thump
    if p<3:
        slit=.77*min(1.,p*1.4)
    hem = (~high & ~eye) & (front | (v["return_edge"] & (rip>.1)))
    draw(rgb,i,c["fur"],hem*(abs(seam-slit)<.19)*(.42+.58*front)*muscle)
    draw(rgb,i,c["iris"],hem*(abs(seam-slit)<.098)*rip)
    # The elbow tucks up on the kick, then the pads slam down.
    i,y,side,near=v["leg"],v["y"]*flip,v["side"],v["front"]
    fall=min(1.,k*2.25)
    stance = 1 if n//8%2 else side
    bend = .43+stance*.22*np.sin(.79*t)+.30*low
    paw = .61-bend*run+.12*np.cos(t*.54)+run*(.61-1.14*fall)
    if p<2:
        paw=.86-1.68*min(1.,p*1.65)
    dy=y-paw
    if both:
        dy=abs(y)-abs(paw)
    forearm=(dy>-.06)&(dy<.19+.22*low)
    pad=abs(dy+.16)<.107+.065*e.thump
    weight=muscle*near
    draw(rgb,i,c["fur"],forearm*weight)
    draw(rgb,i,c["tear"],pad*weight)
    # Bass forces triangular tufts out of the seams in the cloth.
    fringe = abs(y+.44*side*np.sin(t*.5))<(.14+.77*low)
    weave = np.cos(12*y+side*(2.8*low+np.sin(t*1.5)))>.18
    draw(rgb,i,c["fur"],fringe*weave*weight*(np.abs(v["rake"])<.5)*(.36+.55*low))
    # Opening the torn flaps exposes the bright animal underneath.
    if rip:
        gape = abs(y-(.11+.68*np.cos(1.57*p))*side)
        draw(rgb,i,c["iris"],(gape<.31)*near*rip*.88)
        draw(rgb,i,c["tear"],(gape<.31)*(~near)*rip*.62)
    rgb *= s.light
    for mark in v["scratches"]:
        age,which,pitch,way=mark
        mark[0]+=b
        reach=(1.12+.72*pitch)*f.knob["reach"]
        end=.83-reach*(1-(1-min(1.,age/.54))**2)
        d=v["y"]*way+v["rake"]*.112-end
        shown=near & ((side==which) | (which==0))
        heat=max(0.,1-age/.86)*s.hero_light*(1-.52*build)
        draw(rgb,i,c["iris"],shown*(d>0)*(d<.40)*heat*.60)
        draw(rgb,i,c["claw"],shown*(abs(d)<.115)*heat*1.07)
    v["scratches"]=[m for m in v["scratches"] if m[0]<.86]
    rgb *= min(1.,.15+f.energy*4)
    # Keep a little violet afterimage between closely spaced scratches.
    v["glint"] += (rgb-v["glint"])*(1-np.exp(-b/.086))
    rgb[:] = v["glint"]
