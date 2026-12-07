"""Straight insertion replay. All geometry stays in assembled world coordinates (mm)."""

import hashlib
import json
import math
import os
from pathlib import Path

import manifold3d as m3
import numpy as np

ROOT = Path(__file__).resolve().parent
# 开发用回放样例网格目录（--sample 演示用），可用环境变量 PEGCHECK_REPLAY_SAMPLES 指定
CACHE = Path(os.environ.get("PEGCHECK_REPLAY_SAMPLES", ROOT / "samples" / "replay"))
BOW = CACHE / "peg/cache/p_蝴蝶结.npz"
BACK = CACHE / "peg/cache/p_houfa2.npz"
HAND = CACHE / "cache/m_UMesh_youshou_fixed1_fix_peg.npz"
NAMES = {BOW: "蝴蝶结", BACK: "后发 houfa2", HAND: "右手 UMesh_youshou_fixed1_fix_peg"}
AXIS = [0.964697471470369, -0.12296608185845143, -0.23289081401175352]


def sample_parts(blocked):
    # Exact installed set preceding the bow in final_assy3.ORDER.
    parts = [BACK] + ([HAND] if blocked else [])
    for name in ["UMesh_xiong3_fix_peg", "face1", "front_hair", "side_hair1",
                 "side_hair2", "ear1", "ear2", "头冠", "UMesh_youmawei5"]:
        parts.append(CACHE / f"peg/cache/p_{name}.npz")
    parts.extend(CACHE / ("cache/"+s+".npz") for s in
                 ["m_UMesh_yao_fix_peg","m_UMesh_zuoshou2_2_fix_peg","r_UMesh_fadai"])
    return parts


def checked(s):
    if s.status() != m3.Error.NoError:
        raise ValueError(f"实体布尔失败：{s.status()}")
    return s


def preview(v, t):
    # Cluster vertices on a coarse grid for display only.
    grid = np.floor((v-v.min(0)) / (np.ptp(v, axis=0).max()/82)).astype(np.int32)
    key = np.ravel_multi_index(grid.T, grid.max(0)+1)
    count = np.bincount(key)
    used = count > 0
    points = np.column_stack([np.bincount(key, weights=c, minlength=len(count))[used]/count[used] for c in v.T])
    faces = (np.cumsum(used, dtype=np.int32)-1)[key][t]
    faces = faces[(faces[:,0]!=faces[:,1]) & (faces[:,1]!=faces[:,2]) & (faces[:,2]!=faces[:,0])]
    return dict(v=points.round(3).tolist(), f=faces.tolist())


def load(part):
    v = np.ascontiguousarray(part.mesh.vertices, dtype=np.float32)
    t = np.ascontiguousarray(part.mesh.faces, dtype=np.uint32)
    solid = m3.Manifold(m3.Mesh(v,t))
    if solid.status() != m3.Error.NoError or solid.is_empty() or solid.volume() <= 0:
        raise ValueError(f"{part.name}：需要闭合且朝外的实体（{solid.status()}）")
    digest = hashlib.sha256()
    digest.update(v)
    digest.update(t)
    name = NAMES.get(Path(part.source), part.name) if Path(part.source).stem == part.name else part.name
    meta = dict(name=name, loaded_name=part.name, path=part.source, mesh_sha256=digest.hexdigest(), triangles=len(t))
    return solid, preview(v,t), meta


def run(moving, fixed, direction, travel, step, tol, output, progress):
    selected = [moving, *fixed]
    direction = np.asarray(direction,float)
    if (not fixed or len({id(part) for part in selected})!=len(selected) or direction.shape!=(3,) or
        not np.isfinite([*direction,travel,step,tol]).all() or np.linalg.norm(direction)==0 or
        min(travel,step,tol)<=0):
        raise ValueError("请选择不同零件、非零方向及有效的正数参数。")
    direction /= np.linalg.norm(direction)
    count = math.ceil(travel/step)
    if count>10000:
        raise ValueError("超过 10000 步，请增大步长。")
    progress("正在转换移动件 " + moving.name)
    a,mesh,meta = load(moving)
    models,parts,obstacles = [mesh],[meta],[]
    bb = np.array(a.bounding_box())
    shift = -direction*travel
    lo = bb[:3]+np.minimum(shift,0)-0.1
    hi = bb[3:]+np.maximum(shift,0)+0.1
    box = m3.Manifold.cube(hi-lo).translate(lo)
    for part in fixed:
        progress("正在准备 " + part.name)
        b,mesh,meta = load(part)
        # Same swept-box crop as final_assy3, preserving pair identity.
        obstacles.append(checked(b ^ box))
        parts.append(meta)
        models.append(mesh)
        del b
    def intersection(s,i):
        return checked(a.translate(direction*(s-travel)) ^ obstacles[i])
    def volume(s,i):
        return max(0.,intersection(s,i).volume())
    frames = []
    events = []
    for j in range(count+1):
        s = min(j*step,travel)
        values = [volume(s,i) for i in range(len(obstacles))]
        if j % 5 == 0: progress(f"检测行程 {s:g} / {travel:g} mm")
        for i,val in enumerate(values):
            if val<=tol or any(e["i"]==i for e in events):
                continue
            low,high = (frames[-1]["s"] if frames else s),s
            while high-low>0.01:
                mid=(low+high)/2
                if volume(mid,i)>tol: high=mid
                else: low=mid
            hit = intersection(high,i)
            component = max(hit.decompose(),key=lambda p:p.volume())
            vertices = component.to_mesh().vert_properties[:,:3]
            idx = np.argmin(np.linalg.norm(vertices-vertices.mean(0),axis=1))
            events.append(dict(i=i,lo=low,hi=high,xyz=vertices[idx].tolist(),
                               volume=hit.volume(),bounds=component.bounding_box()))
        frames.append(dict(s=s,vol=values))
    for s in sorted({e["hi"] for e in events} - {f["s"] for f in frames}):
        frames.append(dict(s=s,vol=[volume(s,i) for i in range(len(obstacles))]))
    frames.sort(key=lambda f:f["s"])
    seat = [dict(volume=frames[-1]["vol"][i],gap=(None if b.is_empty() else a.min_gap(b,0.05))) for i,b in enumerate(obstacles)]
    events.sort(key=lambda e:e["hi"])
    result = dict(parts=parts,direction=direction.tolist(),travel=travel,step=step,tol=tol,
                  resolution=0.01,frames=frames,events=events,seat=seat)
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    template=(ROOT/"viewer.tpl").read_text(encoding="utf-8")
    payload=json.dumps(dict(**result,models=models),ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    output.with_suffix(".html").write_text(template.replace("__PAYLOAD__",payload),encoding="utf-8")

    return output.with_suffix(".html")


