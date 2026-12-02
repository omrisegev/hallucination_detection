import sys, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/redteam_C')
import rt_common as C, part1_nulls as P
for bench in ('processbench','prmbench'):
    fz=C.frozen(bench,'test'); lab=C.labels(bench,'test'); off=lab.off
    A=fz['corrected_global'].astype(bool); B=fz['syncal_frozen'].astype(bool)
    u,gi=np.unique(lab.group,return_inverse=True); G=len(u)
    if bench=='processbench':
        pa,pb=C.first_flag(A,off),C.first_flag(B,off)
        si,ie,hA,cA=P.pb_parts(pa,lab.lab,lab.sub); _,_,hB,cB=P.pb_parts(pb,lab.lab,lab.sub)
        ne=np.bincount(si[ie],minlength=4); nc=np.bincount(si[~ie],minlength=4)
        def by(x):
            M=np.zeros((G,4)); np.add.at(M,(gi,si),x.astype(float)); return M
        HA,HB,CA,CB=by(hA),by(hB),by(cA),by(cB)
        for S in (np.zeros((1,G)),np.ones((1,G))):
            h1=HA.sum(0)+S@(HB-HA); h2=HB.sum(0)+S@(HA-HB); c1=CA.sum(0)+S@(CB-CA); c2=CB.sum(0)+S@(CA-CB)
            print(bench,'S=',int(S[0,0]),P.f1_from(h1,ne,c1,nc)-P.f1_from(h2,ne,c2,nc))
        # direct swap check on a random S against brute force
        rng=np.random.default_rng(5); s=rng.integers(0,2,G).astype(bool); sw=s[gi]
        p1=np.where(sw,pb,pa); p2=np.where(sw,pa,pb)
        h1=HA.sum(0)+s.astype(float)@(HB-HA); c1=CA.sum(0)+s.astype(float)@(CB-CA)
        h2=HB.sum(0)+s.astype(float)@(HA-HB); c2=CB.sum(0)+s.astype(float)@(CA-CB)
        print('brute',C.pb_f1_indep(p1,lab.lab,lab.sub)-C.pb_f1_indep(p2,lab.lab,lab.sub),'vec',P.f1_from(h1,ne,c1,nc)-P.f1_from(h2,ne,c2,nc))
    else:
        rng=np.random.default_rng(5); s=rng.integers(0,2,G).astype(bool); sw=np.repeat(s[gi],np.diff(off))
        f1=np.where(sw,B,A); f2=np.where(sw,A,B)
        CAc=P.prm_counts(lab.err,A,lab.keep,off).astype(float); CBc=P.prm_counts(lab.err,B,lab.keep,off).astype(float)
        GA=np.zeros((G,4)); np.add.at(GA,gi,CAc); GB=np.zeros((G,4)); np.add.at(GB,gi,CBc)
        a=GA.sum(0)+s.astype(float)@(GB-GA); b=GB.sum(0)+s.astype(float)@(GA-GB)
        print('brute',C.prmscore_indep(lab.err,f1,lab.keep)-C.prmscore_indep(lab.err,f2,lab.keep),'vec',float(C.L.official_from_counts(a)-C.L.official_from_counts(b)))
