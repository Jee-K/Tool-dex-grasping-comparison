"""Separate non-tool YCB assets for Ability adaptation; no evaluation tools."""
import hashlib,json,urllib.request,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,trimesh
from prepare_dexgraspnet_assets import usd_mesh,BASE

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/dro-grasp/general-assets'
OBJECTS=['002_master_chef_can','004_sugar_box','005_tomato_soup_can','007_tuna_fish_can',
         '008_pudding_box','009_gelatin_box','010_potted_meat_can','011_banana',
         '024_bowl','025_mug','036_wood_block','061_foam_brick']
OUT.mkdir(parents=True,exist_ok=True);assets=[]
for code in OBJECTS:
    name=code[4:];dest=OUT/name;dest.mkdir(exist_ok=True)
    if (dest/'asset.json').exists():assets.append(json.loads((dest/'asset.json').read_text()));continue
    file=OUT/(code+'.usd');url=BASE+code+'.usd'
    if not file.exists():file.write_bytes(urllib.request.urlopen(url,timeout=90).read())
    visual=usd_mesh(file);center=visual.bounds.mean(0);visual.apply_translation(-center);visual.fix_normals();visual.export(dest/'visual.obj')
    # Convex decomposition preserves the bent banana; use the same collision
    # preparation family as the tool benchmark, with at most eight pieces.
    import coacd
    coacd.set_log_level('warn')
    pieces=coacd.run_coacd(coacd.Mesh(np.asarray(visual.vertices),np.asarray(visual.faces)),threshold=.05,max_convex_hull=8,
                          preprocess_resolution=40,resolution=1000,mcts_nodes=12,mcts_iterations=50,mcts_max_depth=3,seed=91)
    parts=[trimesh.Trimesh(v,f,process=True).convex_hull for v,f in pieces]
    root=ET.Element('robot',name=name);link=ET.SubElement(root,'link',name=name)
    v=ET.SubElement(link,'visual');ET.SubElement(ET.SubElement(v,'geometry'),'mesh',filename='visual.obj')
    for i,part in enumerate(parts):
        part.export(dest/f'collision-{i}.obj');node=ET.SubElement(link,'collision');ET.SubElement(ET.SubElement(node,'geometry'),'mesh',filename=f'collision-{i}.obj')
    mass=.10 if name not in ('tomato_soup_can','wood_block') else .20
    inertial=ET.SubElement(link,'inertial');ET.SubElement(inertial,'mass',value=str(mass));ext=visual.extents
    inertia=mass/12*np.array([ext[1]**2+ext[2]**2,ext[0]**2+ext[2]**2,ext[0]**2+ext[1]**2])
    ET.SubElement(inertial,'inertia',ixx=str(inertia[0]),iyy=str(inertia[1]),izz=str(inertia[2]),ixy='0',ixz='0',iyz='0')
    ET.ElementTree(root).write(dest/'tool.urdf',encoding='unicode',xml_declaration=True)
    collision=trimesh.util.concatenate(parts);collision.export(dest/'collision.obj')
    record=dict(name=name,source='isaac',source_identifier=url,original_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                visual=str(dest/'visual.obj'),urdf=str(dest/'tool.urdf'),collision=str(dest/'collision.obj'),
                collision_parts=[str(dest/f'collision-{i}.obj') for i in range(len(parts))],mesh_origin_offset=center.tolist(),
                bounds_m=collision.bounds.tolist(),extents_m=ext.tolist(),mass_kg=mass,mass_is_benchmark_assumption=True,
                friction=.8,geometry_scale=1.,articulated=False,notes='Non-tool Ability adaptation data; nominal mass/inertia.')
    (dest/'asset.json').write_text(json.dumps(record,indent=2)+'\n');assets.append(record);print('Prepared',name,flush=True)
(OUT/'manifest.json').write_text(json.dumps(assets,indent=2)+'\n')
validation=['tuna_fish_can','banana','foam_brick']
split=dict(train=[x['name'] for x in assets if x['name'] not in validation],validation=validation,
           tools_excluded=['hammer','screwdriver','drill','clamp','scissors'],seed=91)
(OUT/'split.json').write_text(json.dumps(split,indent=2)+'\n')
