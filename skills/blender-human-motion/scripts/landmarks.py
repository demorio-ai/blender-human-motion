"""Infer landmarks from bilateral cross sections and distal surface branches.
Coordinates are world-space, Z up. Only a single complete, open A/T pose.
"""
import numpy as np


def unit(v):
    size=np.linalg.norm(v)
    if size<1e-7:raise ValueError("左右や指の方向を分離できません")
    return v/size


def loops(p,e,axis,z):
    """Interpolate actual section points, ignoring vertex density."""
    d=p@axis-z
    a,b=e[(d[e[:,0]]>0)!=(d[e[:,1]]>0)].T
    return p[a]+(p[b]-p[a])*(d[a]/(d[a]-d[b]))[:,None]


def center(q):
    if len(q)<3:raise ValueError("関節の断面が不足しています")
    return (q.min(0)+q.max(0))*.5


def tips(p,e,mask,ref):
    # Components of successively more distant branches, merged at saddles.
    ids=np.flatnonzero(mask)
    d=np.linalg.norm(p-ref,axis=1)
    graph={i:[] for i in ids}
    for a,b in e[mask[e].all(axis=1)]:
        graph[a].append(b)
        graph[b].append(a)
    groups={}
    peaks=[]
    for i in ids[np.argsort(-d[ids])]:
        neighbors={groups[j][0] for j in graph[i] if j in groups}
        groups[i]=[i,[i]]
        neighbors.add(i)
        top=max(neighbors,key=d.__getitem__)
        for root in neighbors-{top}:
            nodes=groups[root][1]
            if len(nodes)>=6 and d[root]-d[i]>.009:
                peaks.append((root,nodes.copy(),d[root]-d[i]))
            groups[top][1].extend(nodes)
            for j in nodes:groups[j]=groups[top]
    peaks.extend((j,v[1],d[j]) for j,v in groups.items() if j==v[0] and len(v[1])>=20)
    return sorted(peaks,key=lambda v:-d[v[0]]),d

X,Y,Z=np.eye(3)
def landmarks(world,e):
    height=float(np.ptp(world[:,2]))
    if height<=1e-5 or len(world)<250 or len(world)>250000 or not np.isfinite(world).all():
        raise ValueError("単一の全身メッシュと縮尺を確認してください")
    origin=np.array([np.mean([world[:,0].min(),world[:,0].max()]),0.,world[:,2].min()])
    p=(world-origin)/height
    p[:,1]-=np.median(p[p[:,2]<.2,1])
    origin[1]=(world[0,1]-p[0,1]*height)
    if not (.26<np.ptp(p[:,0])<1.28 and .045<np.ptp(p[:,1])<.40):
        raise ValueError("Z上、正面−Y、腕を離した立位の全身を指定してください")
    def section(z):
        return loops(p,e,Z,z)
    def trunk(z,w):
        q=section(z)
        return center(q[abs(q[:,0])<w])*[0,1,0]+Z*z
    def width(z):
        q=section(z)
        return np.ptp(q[:,0]) if len(q)>4 else 10.
    # Neck valley and crotch detected from independent sections.
    neck=min(np.arange(.733,.887,.004),key=width)
    crotch=next((z for z in np.arange(.30,.55,.003)
                 if np.min(abs(section(z)[:,0]),initial=1.)<.002),None)
    if crotch is None or neck-crotch<.21:
        raise ValueError("脚の分離と首の位置を測定できません")
    hip=crotch+.046
    shoulder=neck-.052
    if abs(center(section(.16))[0])>.023:raise ValueError("左右非対称な立ち姿のため中心を確認してください")
    table={}
    def bone(n,a,b,parent):
        if not .002<np.linalg.norm(b-a)<.40:raise ValueError("骨の長さを確認してください "+n)
        table[n]=(a*height,b*height,parent)
    pelvis=trunk(hip,.12)
    lumbar=trunk(hip+.048,.12)
    chest=trunk(shoulder-.095,.103)
    cervical=trunk(neck-.023,.066)
    skull=trunk(neck+.023,.070)
    bone('hips',pelvis,lumbar,None)
    bone('spine_01',lumbar,chest,'hips')
    bone('chest',chest,cervical,'spine_01')
    bone('neck',cervical,skull,'chest')
    bone('Head',skull,skull+Z*(.985-skull[2]),'neck')
    for s,sign in (('L',1),('R',-1)):
        def put(n,a,b,parent):
            bone(n+'.'+s,a,b,parent if parent in ('hips','chest') else parent+'.'+s)
        def leg(z):
            q=section(z)
            return center(q[(q[:,0]*sign>.002)&(q[:,0]*sign<.136)])
        hipjoint=leg(crotch-.025)
        hipjoint[2]=hip
        knee=leg(hip*.51)
        ankle=leg(.046)
        foot=p[(p[:,2]<.065)&(p[:,0]*sign>0)]
        if len(foot)<5:raise ValueError("接地する両足を分離できません")
        tip=foot[:,1].min()
        if ankle[1]-tip<.069 or (ankle[1]-tip)<1.15*(foot[:,1].max()-ankle[1]):
            raise ValueError("足先が−Yを向いたモデルを指定してください")
        ball=ankle.copy()
        ball[1]=tip*.69+ankle[1]*.31
        ball[2]=.018
        put('thigh',hipjoint,knee,'hips')
        put('shin',knee,ankle,'thigh')
        put('foot',ankle,ball,'shin')
        put('ball',ball,ball+Y*(tip-ball[1]),'foot')
        out=X*sign
        cut=section(shoulder)
        xx=min(.146,max(.070,np.max(abs(cut[:,0]))-.035))
        sidewall=cut[cut@out>xx*.84]
        start=out*xx+Z*shoulder+Y*center(sidewall)[1]
        mask=(p@out>.129)&(p[:,2]>.32)&(p[:,2]<max(.91,neck+.05))
        peaks,d=tips(p,e,mask,start)
        peaks=[q for q in peaks if d[q[0]]>.23 and d[q[0]]>d[peaks[0][0]]*.69]
        if len(peaks)!=5:raise ValueError(s+" 手の独立した5指が見つかりません。指を広げた姿勢を使ってください")
        digits=np.array([p[j] for j,_,_ in peaks])
        length=d[peaks[0][0]]
        if not .235<length<.55:raise ValueError("腕の長さを確認してください")
        towards=unit(digits[:4].mean(0)-start)
        def arm(t):
            q=loops(p,e,towards,np.dot(towards,start)+length*t)
            return center(q[(q@out>.10)&(np.linalg.norm(q-start-towards*(length*t),axis=1)<.101)])
        elbow=arm(.381)
        wrist=arm(.737)
        put('clavicle',trunk(shoulder,.065)+out*.019,start,'chest')
        put('upper_arm',start,elbow,'clavicle')
        put('forearm',elbow,wrist,'upper_arm')
        # The first four rays form a row. Identify the thumb using its offset
        # and shorter reach, not a fixed finger ordering in the mesh.
        row=np.linalg.svd(digits[:4]-digits[:4].mean(0),full_matrices=False)[2][0]
        if np.dot(row,digits[4]-digits[:4].mean(0))<0:row=-row
        order=np.argsort(-(digits[:4]@row))
        if np.min(abs(np.diff(digits[order]@row)))<.004 or d[peaks[4][0]]>length*.959:
            raise ValueError("親指と指先の並びを確認してください")
        long=unit(digits[order[:3]].mean(0)-wrist)
        radial=unit(row-long*(long@row))
        bases={}
        for name,i in zip(('index','middle','ring','pinky','thumb'),[*order,4]):
            top=digits[i]
            if name=='thumb':
                ray=unit(top-wrist)
                origin0=wrist+.025*length*ray+.035*length*radial
                a=origin0+.08*(top-origin0)
            else:
                tail=top-long*((top-wrist)@long-length*(.122 if name!='pinky' else .113))
                a=(tail*.64+(wrist+long*(length*.128)+radial*((top-wrist)@radial))*.36)
            bases[name]=a
            base=name+'_0'
            b=a+(top-a)*.445
            c=a+(top-a)*.748
            put(base+'1',a,b,'hand')
            put(base+'2',b,c,base+'1')
            put(base+'3',c,top,base+'2')
        put('hand',wrist,bases['middle'],'forearm')
    return origin,table
