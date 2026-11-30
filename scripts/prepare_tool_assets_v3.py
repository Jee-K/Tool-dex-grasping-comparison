"""Tool set v3: replace scissors with a procedural 25 ft (7.5 m) tape measure.

The v2 manifest (artifacts/dexgraspnet/assets/manifest.json) is left untouched.
v3 reuses the identical hammer/screwdriver/drill/clamp records and puts the tape
measure in scissors' slot (index 4) so per-object seeding by index is unchanged.

Geometry approximates a common 25 ft case (e.g. Stanley PowerLock class):
84 x 84 mm rounded case, 43 mm thick, blade hook at front-bottom, lock button
on top, belt clip on one side. Mass 0.39 kg. Frame: +X blade exit (front),
+Z up, Y across the case thickness, clip on -Y. Every collision part is an
explicit convex piece, so no decomposition step is needed.
"""
import hashlib, json, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, trimesh

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / 'artifacts/dexgraspnet/assets/manifest.json'
OUT = ROOT / 'artifacts/tool-assets-v3'
MASS = .39


def box(lo, hi):
    lo, hi = np.asarray(lo, float) / 1000, np.asarray(hi, float) / 1000
    b = trimesh.creation.box(extents=hi - lo)
    b.apply_translation((lo + hi) / 2)
    return b


def rounded_case(size=84., thick=43., radius=14.):
    """Convex hull of four corner cylinders (axis along Y) = rounded square case."""
    h = size / 2 - radius
    parts = []
    for x in (-h, h):
        for z in (-h, h):
            c = trimesh.creation.cylinder(radius=radius / 1000, height=thick / 1000, sections=32)
            c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            c.apply_translation([x / 1000, 0, z / 1000])
            parts.append(c)
    return trimesh.util.concatenate(parts).convex_hull


def tape_measure_parts():
    return {
        'case': rounded_case(),
        'mouth_lip': box([38, -15, -42], [47, 15, -33]),      # housing lip where blade exits
        'blade_hook': box([47, -13, -44], [48.5, 13, -30]),   # folded end hook of the blade
        'lock_button': box([4, -7, 41], [22, 7, 47]),         # thumb lock on top
        'clip_standoff': box([-26, -23, 18], [-6, -21.4, 34]),
        'clip_plate': box([-26, -25, -22], [16, -23, 34]),    # belt clip, 2 mm gap to the case
    }


def build_tape_measure():
    dest = OUT / 'tape_measure'
    dest.mkdir(parents=True, exist_ok=True)
    parts = tape_measure_parts()
    visual = trimesh.util.concatenate(list(parts.values()))
    center = visual.bounds.mean(0)
    for p in parts.values():
        p.apply_translation(-center)
    visual = trimesh.util.concatenate(list(parts.values()))
    visual.export(dest / 'visual.obj')
    names = list(parts)
    robot = ET.Element('robot', name='tape_measure')
    link = ET.SubElement(robot, 'link', name='tape_measure')
    g = ET.SubElement(ET.SubElement(link, 'visual'), 'geometry')
    ET.SubElement(g, 'mesh', filename='visual.obj')
    for i, n in enumerate(names):
        hull = parts[n].convex_hull
        assert hull.is_volume, n
        hull.export(dest / f'collision-{i}.obj')
        g = ET.SubElement(ET.SubElement(link, 'collision'), 'geometry')
        ET.SubElement(g, 'mesh', filename=f'collision-{i}.obj')
    ext = visual.extents
    inertia = MASS / 12 * np.array([ext[1]**2 + ext[2]**2, ext[0]**2 + ext[2]**2, ext[0]**2 + ext[1]**2])
    inertial = ET.SubElement(link, 'inertial')
    ET.SubElement(inertial, 'mass', value=str(MASS))
    ET.SubElement(inertial, 'inertia', ixx=str(inertia[0]), iyy=str(inertia[1]), izz=str(inertia[2]), ixy='0', ixz='0', iyz='0')
    ET.ElementTree(robot).write(dest / 'tool.urdf', encoding='unicode', xml_declaration=True)
    combined = trimesh.util.concatenate([parts[n].convex_hull for n in names])
    combined.export(dest / 'collision.obj')
    src = Path(__file__).read_bytes()
    record = dict(
        name='tape_measure', source='procedural', source_identifier='scripts/prepare_tool_assets_v3.py',
        original_sha256=hashlib.sha256(src).hexdigest(),
        visual=str(dest / 'visual.obj'), urdf=str(dest / 'tool.urdf'), collision=str(dest / 'collision.obj'),
        collision_parts=[str(dest / f'collision-{i}.obj') for i in range(len(names))],
        collision_part_names=names,
        mesh_origin_offset=center.tolist(), bounds_m=combined.bounds.tolist(), extents_m=ext.tolist(),
        mass_kg=MASS, mass_is_benchmark_assumption=True, friction=.8, geometry_scale=1.,
        articulated=False,
        notes='Procedural 25 ft tape measure (84x84x43 mm case, 0.39 kg). Rigid: blade retracted, '
              'lock and clip not actuated. Frame +X blade exit, +Z up, clip on -Y. '
              'Uniform density and box inertia, same convention as v2 tools. Replaces scissors in v3.')
    (dest / 'asset.json').write_text(json.dumps(record, indent=2) + '\n')
    return record, visual


def main():
    v2 = json.loads(V2.read_text())
    assert [a['name'] for a in v2] == ['hammer', 'screwdriver', 'drill', 'clamp', 'scissors']
    record, visual = build_tape_measure()
    manifest = v2[:4] + [record]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('tape_measure extents (mm):', np.round(np.asarray(record['extents_m']) * 1000, 1),
          'parts', len(record['collision_parts']), 'watertight', visual.is_watertight)
    print('v3 manifest:', [a['name'] for a in manifest])


if __name__ == '__main__':
    main()
