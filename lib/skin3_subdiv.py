"""Catmull-Clark matrices of mh.BODY as plain arrays, so Blender's python (no scipy) can use them -> lib/skin3_S1.npz, S2. python3 lib/skin3_subdiv.py"""
import os as _o; LANKA=_o.environ.get('LANKA_ROOT') or _o.path.abspath(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..'))
import sys; sys.path[:0]=[(LANKA+'/lib')]
from hanuman_body import catmull,BODY; import numpy as np
n=BODY.max()+1; F=BODY; S=None
for l in(1,2):
    A,F=catmull(F,n if S is None else S.shape[0]); S=A if S is None else (A@S).tocsr(); S=S.tocsr(); np.savez_compressed(f'{LANKA}/lib/skin3_S{l}.npz',ptr=S.indptr.astype(np.int32),idx=S.indices.astype(np.int32),val=S.data.astype(np.float32),F=F.astype(np.int32),n=S.shape[1]); print(l,S.shape)
