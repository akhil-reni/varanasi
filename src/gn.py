"""tiny expression wrapper over geometry nodes"""
import bpy
class S:
    def __init__(s,g,k): s.g=g; s.k=k
    def _m(a,op,b=None,c=None):
        n=a.g.t.nodes.new('ShaderNodeMath'); n.operation=op
        for i,x in enumerate((a,b,c)):
            if x is not None: a.g.link(x,n.inputs[i])
        return S(a.g,n.outputs[0])
    def __add__(a,b): return a._m('ADD',b)
    def __radd__(a,b): return a._m('ADD',b)
    def __sub__(a,b): return a._m('SUBTRACT',b)
    def __rsub__(a,b): return (a*-1.)+b
    def __mul__(a,b): return a._m('MULTIPLY',b)
    __rmul__=__mul__
    def __truediv__(a,b): return a._m('DIVIDE',b)
    def __pow__(a,b): return a._m('POWER',b)
    def __gt__(a,b): return a._m('GREATER_THAN',b)
    def __lt__(a,b): return a._m('LESS_THAN',b)
    def sin(a): return a._m('SINE')
    def cos(a): return a._m('COSINE')
    def exp(a): return a._m('EXPONENT')
    def floor(a): return a._m('FLOOR')
    def round(a): return a._m('ROUND')
    def fract(a): return a._m('FRACT')
    def max(a,b): return a._m('MAXIMUM',b)
    def min(a,b): return a._m('MINIMUM',b)
    def abs(a): return a._m('ABSOLUTE')
    def clamp(a): return a.max(0.).min(1.)
class G:
    def __init__(s,name,kind='GeometryNodeTree'):
        s.t=bpy.data.node_groups.new(name,kind); s.t.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); s.t.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry'); s.inp=S(s,s.t.nodes.new('NodeGroupInput').outputs[0]); s.o=s.t.nodes.new('NodeGroupOutput')
    def link(s,x,sock):
        if isinstance(x,S): s.t.links.new(x.k,sock)
        else: sock.default_value=x
    def node(s,typ,inputs={},out=0,**props):
        n=s.t.nodes.new(typ)
        for k,x in props.items(): setattr(n,k,x)
        for k,x in inputs.items():
            so=n.inputs[k] if isinstance(k,int) else next(i for i in n.inputs if i.name==k and i.enabled); s.link(x,so)
        outs=[o for o in n.outputs if o.enabled]; r=S(s,n.outputs[out] if isinstance(out,str) else outs[out]); r.n=n; return r
    def attr(s,name,typ='FLOAT'): return s.node('GeometryNodeInputNamedAttribute',{'Name':name},data_type=typ)
    def sec(s): return s.node('GeometryNodeInputSceneTime',out='Seconds')-1/24.
    def frame(s): return s.node('GeometryNodeInputSceneTime',out='Frame')-1.
    def vec(s,x,y,z): return s.node('ShaderNodeCombineXYZ',{0:x,1:y,2:z})
    def sep(s,a): n=s.node('ShaderNodeSeparateXYZ',{0:a}); return [S(s,n.n.outputs[i]) for i in range(3)]
    def vm(s,op,a,b=None,c=None,scale=None):
        n=s.t.nodes.new('ShaderNodeVectorMath'); n.operation=op; s.link(a,n.inputs[0])
        if b is not None: s.link(b,n.inputs[1])
        if c is not None: s.link(c,n.inputs[2])
        if scale is not None: s.link(scale,n.inputs['Scale'])
        return S(s,n.outputs['Value' if op in('LENGTH','DOT_PRODUCT','DISTANCE') else 'Vector'])
    def out(s,x): s.t.links.new(x.k,s.o.inputs[0])
    def apply(s,ob): m=ob.modifiers.new(s.t.name,'NODES'); m.node_group=s.t; return m
