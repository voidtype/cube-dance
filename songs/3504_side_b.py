"""Play Some Records. The kick nudges a split-colour twelve-inch out of a
black jacket, the clap rips its shrink wrap. The voice slaps cream stickers
onto the front. The first drop spins the two halves with the stickers on them.
Flip it over at the next drop for four wedges and a running backspin."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "PLAY SOME RECORDS", "artist": "AYYBO", "bpm": 127.0, "seconds": 169}
SWATCHES = {"grape":"#9b16ff","wax":"#ff5205","paper":"#ffe7ad","ink":"#5310ab"}
KNOBS = {"rpm":Knob(1.,.35,1.8),"split":Knob(.5,.23,.77)}
PADS = {"backspin":Pad("fire","wax"),"flip":Pad("toggle","grape")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    face = np.flatnonzero(z>.81)
    sleeve = np.flatnonzero((abs(z)<=.81) & cube.rails)
    rear = np.flatnonzero((z<-.81) & cube.posts)
    # Equal groove lengths on all four sides. The eight units count half edges.
    a,b = x[face],y[face]
    edge = np.maximum(abs(a),abs(b))
    a,b = a/edge,b/edge
    u = np.where(b>=abs(a),1+a,np.where(a>=abs(b),3-b,np.where(-b>=abs(a),5-a,7+b)))
    return dict(hero=Hero("voice",280,630),score=Score(),face=face,sleeve=sleeve,rear=rear,
                u=u,x=x[face],y=y[face],outer=edge>.94, z=z[sleeve],top=y[sleeve]>0,
                side=np.sign(x[sleeve]),ry=y[rear],rx=x[rear],clock=0.,turn=0.,speed=0.,
                kick=8.,tear=8.,spin=9.,tag=9.,low=0.,direction=1,labels=[],begin=0,
                beat=0.,second=False,pitch=.5,slip=0.,count=0)


def mark(rgb,i,mask,tone,amount):
    j = np.flatnonzero(mask)
    if j.size:
        rgb[i[j]] += tone*(amount[j,None] if np.ndim(amount) else amount)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",280,630),kick=8.,tear=8.,spin=9.,tag=9.,labels=[],
                 low=0.,second=False,turn=0.,speed=0.,begin=0,slip=0.,count=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["beat"] = 0. if e.beat else v["beat"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["tear"] = 0. if e.snap else v["tear"]+b
    v["tag"] += b
    v["spin"] = 0. if f.pad["backspin"].pressed else v["spin"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    if e.snap:
        v["direction"] *= -1
    if s.drop:
        v.update(begin=e.beats,turn=0.,second=s.drops%2==0,labels=[],count=0)
        if f.track and f.track.phrase:
            v["second"] |= any(p.kind=="chorus" and p.time<(f.track.elapsed or 0)-16*s.span
                               for p in f.track.phrases)
    n = e.beats-v["begin"]
    flip = v["second"] ^ f.pad["flip"].active
    act = (n//32+int(flip))%3
    fresh = np.clip((10-s.since)/2,0,1)
    go = max(fresh,s.drive)
    playing = bool((s.drops and s.storm>.61) or fresh>0 or v["spin"]<1.6)
    k,a,t,low = v["kick"],v["tear"],v["clock"],v["low"]
    beat = v["beat"]
    # A kick bumps the platter, bass drags the clutch and the last clap
    # before an eight reverses it for a backspin.
    if playing and n%8==7 and e.snap and v["spin"]>3 and n//8%2:
        v["spin"] = 0.
    pull = np.exp(-v["spin"]/.54)
    direction = (-1 if flip else 1)*(-1 if f.reverse else 1)
    pace = (1. if act!=2 else 1.5)*(.74+.48*low+.51*e.thump) if playing else .06+.21*low
    v["speed"] += (pace-5.4*pull-v["speed"])*(1-np.exp(-b/.13))
    v["turn"] += b*direction*v["speed"]*f.knob["rpm"]*(not f.freeze)
    turn = v["turn"]
    v["slip"] += ((.8*e.thump+.31*low)-v["slip"])*(1-np.exp(-b/.10))
    i,u = v["face"],v["u"]
    x,y = v["x"],v["y"]
    # The sleeve retracts across the face. Every other sixteen it opens
    # vertically instead, taking the previous price marks with it.
    slide = (x if n//16%2==0 else y)*(1 if n//8%2 else -1)
    line = .51-.68*v["slip"]-.38*(n%8)/8+.22*(1-go)
    if playing:
        line = -1.2
    exposed = slide>line
    # Two pours of coloured wax with dark gaps on both seams. Bright
    # scalloped edges travel with the bass, black lead-in grooves between.
    per = 4. if flip else 8.
    q = ((u-turn)/per)%1.
    split = f.knob["split"]+.055*(low-.5)
    seam = np.minimum(np.minimum(q,1-q),abs(q-split))*per
    open_wax = (.51 if flip else .94)-.105*low-.16*fresh
    wax = exposed & (seam>open_wax)
    groove = ((u-turn)*(1.5 if act==0 else 2.)+.25*(~v["outer"]))%1
    cut = (groove<.19+.12*(act==2)) & (fresh<.5)
    power = (.60+.24*go+.17*fresh)*(.65+.35*v["outer"])*(1-.95*cut)
    mark(rgb,i,wax & (q<split),c["wax"],power)
    mark(rgb,i,wax & (q>=split),c["grape"],power)
    mark(rgb,i,exposed & (abs(seam-open_wax)<.065),c["paper"],.48+.38*e.thump)
    if not playing:
        # Two parallel rules and the spine of the black jacket.
        rule = ((y if n//16%2==0 else x)+.63-.21*low)
        mark(rgb,i,(~exposed)&(abs(abs(rule)-.14)<.075),c["grape"],.8)
        mark(rgb,i,(abs(slide-line)<.067),c["paper"],.54+.38*e.thump)
        mark(rgb,i,(slide<-.87)&v["outer"]&(abs(rule)<1.06),c["ink"],.86)
    # Rip the film. At speed it peels back on a half-turn of the record.
    if a<1.2:
        rip = (v["direction"]*(u-1)+.42-3.6*a)%8
        mark(rgb,i,(rip<.63) | ((rip>4)&(rip<4.63)&playing),c["paper"],(.55-.4*a)*(.55+.45*go))
    # Shelf spines. The kick slides out a blank on the lower rails,
    # off-beat hats expose short foil tabs on the top row.
    j,z = v["sleeve"],v["z"]
    depth = (z+.81)/1.62
    above = v["top"]
    slot = depth*6+.16*v["side"]+.52*low
    tabs = slot%1
    hat = max(0.,1-abs(beat-.5)*5)*min(1.,e.air*3)
    selected = (v["side"]==1) ^ bool(n//8%2) ^ above
    mark(rgb,j,(tabs<.21+.11*low)&selected,c["grape"],.28+.55*go)
    mark(rgb,j,above & (tabs>.67),c["paper"],hat*.83)
    mark(rgb,j,~above & (abs(depth-1.47*k)<.23),c["wax"],.5+.47*go)
    if playing:
        mark(rgb,j,~selected & (tabs>.74-.12*fresh),c["wax"],(.36+.33*low)*go)
        mark(rgb,j,above & (abs(depth-1.3*a)<.14),c["paper"],.52*go)
    # Echo the two halves on the record rack behind the decks.
    if go>.35:
        r = v["ry"]+.5*v["rx"]*(1 if act==1 else -1)
        track = (r+.5*low+.25*int(n%4))%1
        mark(rgb,v["rear"],track<.12+.08*low,c["ink"],.67*go)
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))*(1-.24*h.shine)
    # Each syllable leaves a price sticker with a black barcode. The last
    # one holds for the length of the voice. All three ride the vinyl.
    if h.note or s.drop or (h.on and abs(h.pitch-v["pitch"])>.19 and v["tag"]>.27):
        v.update(tag=0.,pitch=h.pitch,count=v["count"]+1)
        pos = (1,5,3,7)[v["count"]%4]+.78*(h.pitch-.5)
        v["labels"] = v["labels"][-2:]+[[pos-turn,0.,h.pitch]]
    for label in v["labels"]:
        old = label is not v["labels"][-1]
        label[1] += b if old or not h.on else 0.
        fade = np.exp(-label[1]/(.77 if old else 1.55))
        if fade<.07:
            continue
        gap = (u-turn-label[0]+4)%8-4
        stamp = abs(gap)<(.25+.12*label[2]+.09*h.level)
        code = abs(gap-.09)<.066
        border = abs(gap)<(.35+.12*label[2]+.09*h.level)
        rgb[i[border]] *= 1-fade
        mark(rgb,i,stamp & ~code,c["paper"],fade*s.hero_light*(.65 if old else 1.1))
    rgb *= min(1.,.25+3.4*f.energy)
