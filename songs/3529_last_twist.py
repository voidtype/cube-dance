"""Two million ways of getting the last twist wrong. Piano chords turn real
three-by-three slices. The kick squeezes the bottom row, claps knock the side
tiles out and the bass shows the next row around the bend. A half turn hangs
in the air before the drop. One bar solved, then the hands scramble it again.
The second solution is bottle green and the hands turn backwards."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Topic - 2 Million Ways (Axwell Remix)", "artist": "C-Mos", "bpm": 128.0, "seconds": 415}
SWATCHES = {"ivory": "#fff1cd", "tangerine": "#ff5704", "bottle": "#00de62",
            "blue": "#0755ff", "cherry": "#ff1033", "lemon": "#ffd312"}
TURNS = ((1,1), (0,-1), (2,1), (1,1), (0,1), (1,-1), (2,1), (0,-1))


def sticker(p, normal):
    # Six faces of nine stickers stored on the boundary of a 5x5x5 array.
    q = np.rint(p*1.5).clip(-1,1).astype(np.int16)
    i = np.arange(len(q))
    q[i,normal] = np.where(p[i,normal]>0,2,-2)
    return 62+25*q[:,0]+5*q[:,1]+q[:,2]


def setup(cube):
    p = (cube.xyz/1.3).astype(np.float32)
    x,y,z = p.T
    front = z>.75
    keep = np.flatnonzero(front | (cube.rails & (abs(x)>.76)) | (cube.posts & (z<0)))
    p = p[keep]
    x,y,z = p.T
    normal = np.argmax(abs(p),axis=1)
    normal[z>.75] = 2
    normal[(z<=.75) & (abs(x)>.75)] = 0
    home = sticker(p,normal)
    coords = np.indices((5,5,5)).reshape(3,-1).T-2
    axis = abs(coords).argmax(1)
    solved = 2*axis+(coords[np.arange(125),axis]>0)
    # Rotate the sticker addresses, never the colours. For intermediate
    # angles project each moving cubie back out to the square perimeter.
    turns = {}
    for a,sign in set(TURNS):
        b,d = (a+1)%3,(a+2)%3
        where = np.flatnonzero(p[:,a]*sign>.333)
        face = normal[where]==a
        maps = []
        for phase in range(-8,9):
            angle = phase*np.pi/16
            cs, sn = np.cos(angle),np.sin(angle)
            q = p[where].copy()
            u,w = q[:,b]*cs+q[:,d]*sn, q[:,d]*cs-q[:,b]*sn
            scale = np.maximum(abs(u),abs(w))/np.maximum(abs(q[:,b]),abs(q[:,d])).clip(.01)
            q[:,b],q[:,d] = u/scale.clip(.01),w/scale.clip(.01)
            maps.append((sticker(q,np.where(face,a,np.where(abs(u)>abs(w),b,d))),
                         np.min(abs(abs(q)-1/3),axis=1).astype(np.float32)))
        old = coords.copy()
        moving = coords[:,a]*sign>=1
        old[moving,b],old[moving,d] = coords[moving,d],-coords[moving,b]
        order = 62+25*old[:,0]+5*old[:,1]+old[:,2]
        turns[a,sign] = where,maps,order,np.argsort(order)
    tiles = solved.copy()
    for move in TURNS[:6]:
        tiles = tiles[turns[move][2]]
    return dict(hero=Hero("stab",360,1250), score=Score(), keep=keep, x=x,y=y,z=z,
                home=home, seams=np.min(abs(abs(p)-1/3),axis=1), turns=turns, tiles=tiles,
                original=tiles.copy(), solved=solved, count=0, start=0, turn=None,
                age=9., kick=9., clap=9., note=9., hand=1, pitch=0, low=0.,
                duration=.4, direction=1, solution=0, diag=cube.diagonals[keep], corner=cube.corners[keep])


def render(f, rgb):
    v, c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",360,1250), tiles=v["original"].copy(), count=0,
                 start=0, solution=0, turn=None, kick=9.,clap=9.,note=9.,age=9.,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["age"] += dt
    v["note"] += dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.09))
    if s.drop:
        # A cue straight into a later chorus should find its own solution.
        v["solution"] = s.drops
        if f.track and f.track.phrase:
            v["solution"] = max(s.drops, sum(
                p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
        v.update(turn=None,tiles=v["solved"].copy(),start=e.beats,count=0,age=9.)
    n = e.beats-v["start"]
    reverse = bool(n//8%2) ^ (v["solution"]>=2)
    double = n//16%2
    act = s.scene%3
    fan = min(1., max(0., (11-s.since)/3))
    solved = s.since<4
    go = max(fan,s.drive)
    low = v["low"]
    if h.note:
        v.update(note=0.,pitch=min(2,int(h.pitch*3)),hand=-v["hand"])
    # On every attack finish the preceding move. During a piano rest the
    # kick takes over, changing from half time to a turn per beat.
    before = s.togo<2 and s.since>12
    tap = e.beat and go>.45 and (double or n%2==0)
    start = h.note or (tap and v["age"]>.56) or (before and v["turn"]!=(2,1))
    if v["turn"] and (start or v["age"]>=v["duration"]) and not (before and v["turn"]==(2,1)):
        move = v["turns"][v["turn"]]
        v.update(tiles=v["tiles"][move[2 if v["direction"]>0 else 3]],turn=None)
    if start and not solved and not v["turn"]:
        index = (v["count"]*(1 if act==0 else 3)+2*act+double+4*(v["solution"]>=2))%8
        which = (2,1) if before else TURNS[index]
        direction = -1 if reverse ^ (index in (1,5)) else 1
        v.update(turn=which,direction=direction,age=0.,count=v["count"]+1,
                 duration=.82-.45*go-.11*double)
    ids, seam = v["home"].copy(), v["seams"].copy()
    moving = np.zeros(len(ids),bool)
    if v["turn"]:
        where, maps, _, _ = v["turns"][v["turn"]]
        t = min(1.,v["age"]/v["duration"])
        step = 4 if before else round(8*t*t*(3-2*t))
        ids[where], seam[where] = maps[8+step*v["direction"]]
        moving[where] = True
    x,y,z = v["x"],v["y"],v["z"]
    front = z>.75
    post = (abs(x)>.75) & front
    floor = (y<-.75) & front
    clap = max(0.,1-v["clap"]*1.65)
    punch = max(0.,1-v["kick"]*1.6)
    shine = max(h.level*.55,np.exp(-v["note"]/.38))
    # Keep a black border around every sticker. Kicks compress the gaps
    # in the bottom row, the clap kicks an entire column loose.
    slap = post & (x*v["hand"]>0)
    gap = .093+.04*(1-go)-.06*punch*floor+.09*clap*slap
    bevel = np.clip((seam-gap)*48,0,1).astype(np.float32)
    depth = ((abs(x)>.75) & (z<=.75) & (x*(1-2*int(reverse))>0))
    row = np.where(double,abs(y)<.34,y*(1-2*(n//4%2))>.33)
    lit = front & (moving | row | (go>.3) | (y>.73) | v["diag"])
    # The second hand grips one side of the puzzle on bass notes.
    reach = .66-1.37*low-.26*fan
    grip = depth & (z>reach) & (row | moving | (fan>0))
    gain = lit*(.29+.18*go+.24*fan)+grip*(.24+.38*low)*go
    broad = v["turn"] == (2,1)
    gain += front*((.09 if broad else .26)*moving+.37*floor*punch*go+.43*slap*clap*go)
    if solved:
        gain = front*(.92+.08*punch)+depth*.56
    elif s.calm>4:
        gain *= np.where(moving | row,1.,.32)
    palette = [c["blue"],c["bottle"],c["cherry"],c["lemon"],c["ivory"],c["tangerine"]]
    if v["solution"]>=2:
        palette[1],palette[5] = palette[5],palette[1]
    colour = np.asarray(palette)[v["tiles"][ids]]
    key = (front & moving) if v["turn"] else (front & (abs(x-(v["pitch"]-1)*.67)<.32))
    if broad:
        key &= np.where(v["hand"]>0,x*y>0,x*y<0)
    # Piano hammers whiten just the leading strip. Hat ticks latch the
    # cross braces into the corners on the offbeat.
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3*e.air)
    glint = (key*shine*(.18+.60*(seam<gap+.085))*(.34 if solved else 1)
             + v["diag"]*front*hat*go*.48)
    level = s.light*(.28+.72*min(1.,s.togo/8))
    paint = colour*(gain*level)[:,None]+c["ivory"]*(glint*s.hero_light)[:,None]
    rgb[v["keep"]] += paint*(bevel*min(1.,.18+f.energy*3))[:,None]
