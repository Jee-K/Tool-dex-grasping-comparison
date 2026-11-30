"""Differentiable mesh distances using Warp BVH queries and PyTorch projections.

This replaces the legacy TorchSDF extension, not DexGraspNet's objective or
annealing algorithm. Closest-face selection is discrete; distances and normals
are differentiated through the selected triangle, including edges/vertices.
Distances follow DexGraspNet's convention: positive inside, negative outside.
"""
import contextlib
import numpy as np
import torch
import warp as wp
wp.init()

@wp.kernel
def nearest(mesh:wp.uint64,points:wp.array(dtype=wp.vec3),faces:wp.array(dtype=wp.int32),signs:wp.array(dtype=float)):
    i=wp.tid()
    result=wp.mesh_query_point_sign_normal(mesh,points[i],1000.)
    faces[i]=result.face
    signs[i]=result.sign

def closest_triangle(p,tri):
    a,b,c=tri.unbind(-2);ab=b-a;ac=c-a;ap=p-a
    aa=(ab*ab).sum(-1);bb=(ab*ac).sum(-1);cc=(ac*ac).sum(-1)
    dd=(ap*ab).sum(-1);ee=(ap*ac).sum(-1);den=(aa*cc-bb*bb).clamp_min(1e-20)
    u=(cc*dd-bb*ee)/den;v=(aa*ee-bb*dd)/den
    projected=a+u[:,None]*ab+v[:,None]*ac
    inside=(u>=0)&(v>=0)&(u+v<=1)
    edges=[]
    for start,end in ((a,b),(b,c),(c,a)):
        direction=end-start;t=((p-start)*direction).sum(-1)/direction.square().sum(-1).clamp_min(1e-20)
        edges.append(start+t.clamp(0,1)[:,None]*direction)
    candidates=torch.stack(edges,1);idx=(candidates-p[:,None]).square().sum(-1).argmin(-1)
    boundary=candidates[torch.arange(len(p),device=p.device),idx]
    return torch.where(inside[:,None],projected,boundary)

class MeshDistance:
    def __init__(self,mesh,device):
        mesh=mesh.copy();mesh.fix_normals()
        self.vertices=torch.tensor(np.asarray(mesh.vertices).copy(),dtype=torch.float32,device=device)
        self.faces=torch.tensor(np.asarray(mesh.faces).copy(),dtype=torch.int32,device=device)
        self.triangles=self.vertices[self.faces.long()]
        self.convex_planes=None
        if mesh.is_convex:
            normals=np.asarray(mesh.face_normals).copy();offset=-(np.asarray(mesh.triangles_center)*normals).sum(-1)
            self.convex_planes=(torch.tensor(normals,dtype=torch.float32,device=device),torch.tensor(offset,dtype=torch.float32,device=device))
        self.mesh=wp.Mesh(points=wp.from_torch(self.vertices,dtype=wp.vec3),indices=wp.from_torch(self.faces.flatten(),dtype=wp.int32))

    def distance(self,points,with_normals=False):
        shape=points.shape[:-1];p=points.reshape(-1,3).contiguous()
        faces=torch.empty(len(p),dtype=torch.int32,device=p.device);signs=torch.empty(len(p),device=p.device)
        stream=wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(p.device))) if p.is_cuda else contextlib.nullcontext()
        with stream:
            wp.launch(nearest,dim=len(p),inputs=[self.mesh.id,wp.from_torch(p.detach(),dtype=wp.vec3)],
                      outputs=[wp.from_torch(faces,dtype=wp.int32),wp.from_torch(signs)],device=str(p.device))
        if self.convex_planes is not None:
            normals,offsets=self.convex_planes
            with torch.no_grad():signs=torch.where((p.detach()@normals.T+offsets).amax(-1)>0,1.,-1.)
        closest=closest_triangle(p,self.triangles[faces.long()])
        offset=p-closest;length=offset.norm(dim=-1).clamp_min(1e-9)
        d=(-signs*length).reshape(shape)
        if with_normals:return d,(offset/length[:,None]*signs[:,None]).reshape(*shape,3)
        return d

class ConvexUnionDistance:
    """Solid union of collider components; joined triangle soup is not a union SDF.

    Outside the union the nearest component supplies distance/normal. Inside,
    the maximum component signed distance supplies a valid positive barrier.
    It is not claimed to equal exact Euclidean distance to an exposed surface
    deep inside overlapping pieces.
    """
    def __init__(self,meshes,device):
        self.parts=[MeshDistance(mesh.convex_hull,device) for mesh in meshes]
    def distance(self,points,with_normals=False):
        if not with_normals:return torch.stack([part.distance(points) for part in self.parts],-1).max(-1).values
        values=[part.distance(points,True) for part in self.parts]
        distance,index=torch.stack([x[0] for x in values],-1).max(-1)
        normals=torch.stack([x[1] for x in values],-2)
        normal=torch.gather(normals,-2,index[...,None,None].expand(*index.shape,1,3)).squeeze(-2)
        return distance,normal
