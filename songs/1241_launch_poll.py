"""Yeah Yeah as the go/no-go poll for a launch. A blue question sits at
the front of the room. Each syllable keys a raspberry reply at a different
desk and a matching shout across the front. The desk lights latch in pairs.
At GO twelve faders hit their stops, the clamps come off and white exhaust
kicks across the floor. The next launch splits the replies down the middle."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Yeah Yeah - D Ramirez Vocal Club Mix", "artist": "Bodyrox, Luciana, D. Ramirez", "bpm": 126.0, "seconds": 499}
SWATCHES = {"yeah": "#ff0059", "call": "#1742ff", "pilot": "#ff63ad", "flame": "#fff4db", "lock": "#b50046"}
POLL = (10, 3, 2, 7, 1, 6, 0, 9, 5, 11, 4, 8)
FRONT = ((2,0,10,1), (10,1,0,2), (0,2,1,10), (1,10,2,0))


def setup(cube):
    g = Place(cube)
    edge = np.flatnonzero(cube.edges)
    k = g.edge[edge]
    # Coordinates of the twelve strips of faders. Leave the corner boxes
    # black except for their separate tally lamps and mechanical clamps.
    axis = np.stack((g.x,g.y,g.z),axis=1)[edge]
    p = np.take_along_axis(axis, np.argmin(np.abs(axis),axis=1)[:,None], axis=1)[:,0]*1.30
    floor = np.isin(k,(1,7,8,9))
    front = np.isin(k,(0,1,2,10))
    post = np.isin(k,(0,2,4,6))
    corners = np.flatnonzero(cube.corners)
    return dict(score=Score(), voice=Hero("voice",320,930), synth=Hero("bass",65,265),
                edge=edge,k=k,p=p,mid=np.abs(p),floor=floor,front=front,post=post,
                outer=(np.abs(axis)>.94).sum(1)>0,grain=g.grain[edge],
                corners=corners,button=cube.diagonals[corners],close=g.z[corners]>0,
                bank=g.x[corners]*g.y[corners]>0,reply=np.zeros(12,np.float32),
                cursor=0,notes=0,t=0.,beat=0,kick=9.,clap=9.,hat=9.,low=0.,answer=0.,side=False)


def add(rgb,idx,which,colour):
    rgb[idx[which]] += colour


def render(f,rgb):
    d,c = f.state,f.colour
    h,b = d["voice"],d["synth"]
    s = d["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    b.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        d.update(cursor=0,notes=0,t=0.,beat=0,kick=9.,clap=9.,hat=9.,low=0.,answer=0.)
        d["reply"][:] = 0
    if s.drop:
        d.update(t=0.,beat=0,cursor=0)
        d["reply"][:] = 0
    elif e.beat:
        d["beat"] += 1
    d["t"] += dt
    n = d["beat"]
    flip,swap,scene = (n//8)%2,(n//16)%2,(n//32+s.drops)%4
    go = min(1.,max(0.,(10-s.since)/2))
    drive = max(s.drive,go)
    live = min(1.,3*f.energy)
    hold = .2+.8*min(1.,max(0.,s.togo/8))
    dim = live*s.light*hold
    intro = f.track and f.track.phrase and f.track.phrase.kind == "intro"
    loud = dim*drive*(.74 if intro else 1.)
    kick = d["kick"] = 0. if e.kick or s.drop else d["kick"]+dt
    clap = d["clap"] = 0. if e.snap else d["clap"]+dt
    if e.snap:
        d["side"] = not d["side"]
    d["low"] += (max(.85*e.rumble,b.level)-d["low"])*(1-np.exp(-dt*10))
    # Offbeat hat keys the short blue status lights, never the whole row.
    phase = f.audio.beat if f.audio.bpm else d["t"]%1
    if .44 <= phase < .61 and e.air>.16 and d["hat"]>.45:
        d["hat"] = 0.
    else:
        d["hat"] += dt
    desk,k,p,m = d["edge"],d["k"],d["p"],d["mid"]
    post,front,floor = d["post"],d["front"],d["floor"]
    sign = -1 if flip else 1
    # Half of the front header asks. The waiting desk has a dim blue stub.
    row = FRONT[scene]
    ask = row[(n//2)%4]
    q = POLL[d["cursor"]]
    length = .29+.28*(1-drive)+.15*np.sin(np.pi*d["t"]/2)
    add(rgb,desk,((k==ask) | (k==q)) & (p*sign<length-.98),c["call"]*dim*.87)
    if drive>.2:
        # The bass line slides a pair of rectangular clamps down the two
        # front pylons. On alternating phrases they move in contrary motion.
        low = d["low"]
        offset = (.68-1.27*low)*sign
        if swap:
            offset = offset*np.where((k==0)|(k==4),1.,-1.)
        dist = np.abs(p-offset) if scene!=3 else np.abs(m-np.abs(offset))
        clamp = post & (dist < .13+.175*low) & (front | ((scene==1) & (flip==1)))
        add(rgb,desk,clamp,c["yeah"]*loud*(.54+.46*low))
        add(rgb,desk,clamp & (dist < .072),c["pilot"]*loud*.72)
        # Kick drives opposed pistons under the desks. The white cores
        # withdraw on the upbeat, leaving two raspberry afterburners.
        if kick<1.05:
            piston = m if not swap else 1-m
            gap = piston-1.37*kick
            add(rgb,desk,floor & (front | (k!=8)) & (gap>-.32) & (gap<.23),c["yeah"]*loud*.94)
            add(rgb,desk,floor & (np.abs(gap)<.112) & (front | d["outer"]),c["flame"]*loud*.7)
        if d["hat"]<.32:
            hat = (1-d["hat"]/.32)*min(1.,e.air*2.7)
            add(rgb,desk,(~post & ~floor) & (np.abs(m-.75)<.108),c["pilot"]*loud*hat)
        if clap<.7:
            cut = np.abs(m-(.9-1.5*clap))
            add(rgb,desk,((k==10)|((k==5)&(swap==1))) & (cut<.275),c["call"]*loud*.96)
            lamps = (d["bank"]==d["side"]) & (d["button"] & d["close"] if intro else d["close"])
            add(rgb,d["corners"],lamps,c["pilot"]*loud*(1-clap/.7)*.76)

    # The vocal is a two-part switch. The first syllable catches, the next
    # latches its partner on the opposite side. Pitch determines the throw.
    d["reply"] *= np.exp(-dt/(1.08 if swap else .69))
    d["answer"] *= np.exp(-dt/.4)
    if h.note:
        d["cursor"] = (d["cursor"]+(5 if flip else 1))%12
        d["notes"] += 1
        d["reply"][q] = .72+.28*h.pitch
        d["answer"] = 1.
    strength = max(h.level,d["answer"])
    fader = d["reply"][k]
    pole = p*sign if not (s.drops==2 or scene==2) else 2*m-1
    lit = (pole < -1+1.82*fader) & (front | d["outer"])
    add(rgb,desk,lit & (fader>.16),c["yeah"]*dim*.88)
    if go:
        # All twelve meters bottom out on their outer chords. The hold
        # decays to a ladder of latches rather than lighting all the rails.
        extension = max(.28+.11*e.thump,1.-.66*s.since)
        fire = (pole < -1+2*extension) & (d["outer"] | front)
        add(rgb,desk,fire,c["yeah"]*(.85*go*dim))
        plume = (p+.14*sign) if s.drops==1 else m
        jets = floor & (np.abs(plume-.55*np.sin(np.pi*d["t"]))<.38)
        add(rgb,desk,jets,c["flame"][None,:]*((.32+.51*d["grain"][jets])*go*dim)[:,None])
        latch = d["close"] & d["button"]
        add(rgb,d["corners"],latch,c["flame"]*go*dim*.65)
    # Front repeats the reply even when the selected station is behind the DJ.
    mouth = row[(d["notes"]+swap*2)%4]
    if strength>.06:
        extent = -.57+1.23*strength
        # On the opening poll only the illuminated cap travels.
        shout = (k==mouth) & (pole<extent) & (pole>extent-(.45 if intro else 1.2))
        add(rgb,desk,shout,c["pilot"]*s.hero_light*live*strength*(.65 if intro else 1.))
        add(rgb,desk,shout & (pole>extent-.22),c["flame"]*live*s.hero_light*strength*.8)
