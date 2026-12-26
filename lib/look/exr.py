"""npy -> exr (run with Blender's python): exr.py in.npy out.exr ..."""
import sys,numpy as np,OpenImageIO as oi
for a,b in zip(sys.argv[1::2],sys.argv[2::2]):
    x=np.load(a).astype(np.float32); x=x[...,None] if x.ndim==2 else x; s=oi.ImageSpec(x.shape[1],x.shape[0],x.shape[2],'half'); s.attribute('compression','zip'); o=oi.ImageOutput.create(b); assert o.open(b,s),oi.geterror(); assert o.write_image(np.ascontiguousarray(x)); o.close(); print(b,x.shape)
