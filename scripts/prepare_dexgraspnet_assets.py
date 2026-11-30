"""Build a five-tool benchmark from installed SimToolReal and official Isaac YCB meshes."""
import hashlib,json,os,urllib.request,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,trimesh
from pxr import Usd,UsdGeom
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/dexgraspnet/assets'
BASE='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Props/YCB/Axis_Aligned/'
TOOLS=[('hammer','simtoolreal','hammer/claw_hammer/claw_hammer',.2),
       ('screwdriver','simtoolreal','screwdriver/long_screwdriver/long_screwdriver',.1),
       ('drill','isaac','035_power_drill',.8),('clamp','isaac','051_large_clamp',.2),('scissors','isaac','037_scissors',.1)]

def usd_mesh(path):
    stage=Usd.Stage.Open(str(path));cache=UsdGeom.XformCache();meshes=[]
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):continue
        m=UsdGeom.Mesh(prim);vertices=np.asarray(m.GetPointsAttr().Get(),dtype=float)
        transform=np.array(cache.GetLocalToWorldTransform(prim))
        vertices=(np.c_[vertices,np.ones(len(vertices))]@transform)[:,:3]*UsdGeom.GetStageMetersPerUnit(stage)
        indices=np.asarray(m.GetFaceVertexIndicesAttr().Get());counts=np.asarray(m.GetFaceVertexCountsAttr().Get());faces=[];start=0
        for count in counts:
            for j in range(1,count-1):faces.append(indices[start+np.array([0,j,j+1])])
            start+=count
        meshes.append(trimesh.Trimesh(vertices,faces,process=True))
    return trimesh.util.concatenate(meshes)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);manifest=[]
    for name,source,code,mass in TOOLS:
        destination=OUT/name;destination.mkdir(exist_ok=True)
        if (destination/'asset.json').exists():
            manifest.append(json.loads((destination/'asset.json').read_text()));continue
        if source=='isaac':
            file=OUT/(code+'.usd');url=BASE+code+'.usd'
            if not file.exists():file.write_bytes(urllib.request.urlopen(url,timeout=60).read())
            visual=usd_mesh(file);parts=None;provenance=url
        else:
            file=ROOT/'vendor/simtoolreal/assets/urdf/dextoolbench'/(code+'.obj')
            visual=trimesh.load(file,force='mesh',process=True)
            collision=file.parent/(file.stem+'_collision');parts=[trimesh.load(p,force='mesh') for p in sorted(collision.glob('decomp_*.obj'))]
            provenance=str(file.relative_to(ROOT))
        center=visual.bounds.mean(0);visual.apply_translation(-center);visual.fix_normals()
        # Preserve physical dimensions; this benchmark does not shrink tools to fit the hand.
        visual.export(destination/'visual.obj')
        if parts is None:
            import coacd
            coacd.set_log_level('warn')
            decomposition=coacd.run_coacd(coacd.Mesh(np.asarray(visual.vertices),np.asarray(visual.faces)),
                threshold=.04,max_convex_hull=16,preprocess_resolution=40,resolution=1000,
                mcts_nodes=12,mcts_iterations=50,mcts_max_depth=3,merge=True,seed=1)
            parts=[trimesh.Trimesh(v,f,process=True) for v,f in decomposition]
        else:
            for part in parts:part.apply_translation(-center)
        robot=ET.Element('robot',name=name);link=ET.SubElement(robot,'link',name=name)
        visual_node=ET.SubElement(link,'visual');geometry=ET.SubElement(visual_node,'geometry');ET.SubElement(geometry,'mesh',filename='visual.obj')
        for i,part in enumerate(parts):
            part=part.convex_hull;part.export(destination/f'collision-{i}.obj')
            collision=ET.SubElement(link,'collision');geo=ET.SubElement(collision,'geometry');ET.SubElement(geo,'mesh',filename=f'collision-{i}.obj')
        inertial=ET.SubElement(link,'inertial');ET.SubElement(inertial,'mass',value=str(mass))
        extents=visual.extents;inertia=mass/12*np.array([extents[1]**2+extents[2]**2,extents[0]**2+extents[2]**2,extents[0]**2+extents[1]**2])
        ET.SubElement(inertial,'inertia',ixx=str(inertia[0]),iyy=str(inertia[1]),izz=str(inertia[2]),ixy='0',ixz='0',iyz='0')
        ET.ElementTree(robot).write(destination/'tool.urdf',encoding='unicode',xml_declaration=True)
        combined=trimesh.util.concatenate(parts);combined.export(destination/'collision.obj')
        record=dict(name=name,source=source,source_identifier=provenance,original_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    visual=str(destination/'visual.obj'),urdf=str(destination/'tool.urdf'),collision=str(destination/'collision.obj'),
                    collision_parts=[str(destination/f'collision-{i}.obj') for i in range(len(parts))],
                    mesh_origin_offset=center.tolist(),bounds_m=combined.bounds.tolist(),extents_m=extents.tolist(),
                    mass_kg=mass,mass_is_benchmark_assumption=True,friction=.8,geometry_scale=1.,
                    articulated=False,notes='Rigid grasping asset; scissors/clamp are not actuated. Uniform density and fixed benchmark masses are assumptions.')
        (destination/'asset.json').write_text(json.dumps(record,indent=2)+'\n');manifest.append(record)
        print('Prepared',name,'extent',extents,'convex parts',len(parts),flush=True)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':prepare()
