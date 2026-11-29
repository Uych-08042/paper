import json, math
from pathlib import Path
ROOT=Path(r'E:/Program Files/paper/paper/ideaspark_run/sgla-error-correction/.quality/coherence')
# All numbers below are tracer-chosen illustrative variable assignments.
N=12; alpha=.9; beta=.1; tau=1.; kappa=10.; L=4.; frame=(0.,12.,0.,12.)
low=(0.,4.,0.,4.); high=(8.,12.,8.,12.)
def clip(a,e=frame):
    r=(max(a[0],e[0]),min(a[1],e[1]),max(a[2],e[2]),min(a[3],e[3]))
    return r if r[1]>r[0] and r[3]>r[2] else None
def mixture(boxes,scores,inherited,alpha=alpha,beta=beta):
    z=[math.exp(s/tau-max(scores)/tau) for s in scores]; q=[x/sum(z) for x in z]
    entries=[(beta,low),((1-beta)*(1-alpha),clip(inherited))]+[((1-beta)*alpha*w,clip(b)) for w,b in zip(q,boxes)]
    entries=[(w,r) for w,r in entries if r is not None and w>0]; total=sum(w for w,r in entries)
    return [(w/total,r) for w,r in entries],q
def segments(m,axis):
    ends=sorted({r[2*axis+i] for w,r in m for i in [0,1]}); result=[]; acc=0
    for a,b in zip(ends,ends[1:]):
        d=sum(w/(r[2*axis+1]-r[2*axis]) for w,r in m if r[2*axis]<=a and r[2*axis+1]>=b)
        result.append((a,b,d,acc)); acc+=(b-a)*d
    return result
def inv(m,u,axis=0):
    ss=segments(m,axis)
    if u<=0:return ss[0][0]
    if u>=1:return ss[-1][1]
    for a,b,d,c in ss:
        if d>0 and u<=c+(b-a)*d+1e-14:return a+(u-c)/d
    raise ValueError('no mass')
def cdf(m,x,axis=0):return sum(w*max(0.,min(1.,(x-r[2*axis])/(r[2*axis+1]-r[2*axis]))) for w,r in m)
def lattice(m):return [inv(m,(i+.5)/N) for i in range(N)]
def summary(m):
    xs=lattice(m); ys=[inv(m,(i+.5)/N,1) for i in range(N)]
    counts={}
    for name,r in [('low',low),('high',high)]:
        counts[name]=sum(r[0]<=x<=r[1] and r[2]<=y<=r[3] for x in xs for y in ys)
    counts['other']=N*N-sum(counts.values())
    return dict(weights=m,x=xs,y=ys,counts=counts,tokens=N*N,roundtrip=max(abs(cdf(m,x)-(i+.5)/N) for i,x in enumerate(xs)))
def warpbox(m,b):return [inv(m,b[0]),inv(m,b[1]),inv(m,b[2],1),inv(m,b[3],1)]
m,q=mixture([low,high],[math.log(11/9),0],frame)
full=summary(m)
# Attack likely-fatal coordinate decode BEFORE all other probes: synthetic CENTER
# center+offset=(.5,.5), width=height=.2 gives corner interval [.4,.6].
canvas=[.4,.6,.4,.6]; corners=warpbox(m,canvas)
attack={'synthetic_center_plus_offset':[.5,.5],'synthetic_size':[.2,.2], 'canvas_corners':canvas,'correct_image_corners':corners,'correct_image_width':corners[1]-corners[0],'incorrect_affine_width':.2*12,'incorrect_center_mapped_then_affine_size_box':[inv(m,.5)-1.2,inv(m,.5)+1.2]*2,'note':'The written corner-first rule uses correct_image_corners. Learned head outputs are inputs, never predictions.'}
# Next iteration consumes chosen synthetic CENTER outputs only.
decoded=[warpbox(m,[.1,.3,.1,.3]),warpbox(m,[.7,.9,.7,.9])]
def C(b):
    x=(b[0]+b[1])/2;y=(b[2]+b[3])/2
    return clip((x-L/2,x+L/2,y-L/2,y+L/2))
# pin C_star in mixture helper to first low rectangle for main/control; feedback
# construct native C_star from synthetic winning box explicitly.
next_scores=[math.log(3),0]; next_C=[C(b) for b in decoded]
next_entries=[(beta,next_C[0]),((1-beta)*(1-alpha),frame),((1-beta)*alpha*.75,next_C[0]),((1-beta)*alpha*.25,next_C[1])]
next_summary=summary(next_entries)
# Bilinear resampling a synthetic analytic RGB image, no learned component.
# Box antialias average of a linear image equals center value on interior footprints.
xs=full['x']; footprints=[(xs[min(N-1,i+1)]-xs[max(0,i-1)])/ (2 if 0<i<N-1 else 1) for i in range(N)]
rgb=[[[x/12,y/12,(x+y)/24] for x in xs] for y in xs]
permuted,_=mixture([low,high],[0,math.log(11/9)],frame)
uniform=summary([(1.,frame)]); native=summary([(1.,low)])
probes={
'empty_observed_cells':{'legal':False,'reason':'native grid has fixed positive cell count; softmax empty undefined'},
'zero_alpha':summary(mixture([low,high],[math.log(3),0],frame,alpha=0)[0]),
'all_ties':summary(mixture([low,high],[0,0],frame)[0]),
'single_cell':summary(mixture([low],[0],frame)[0]),
'identical_rectangles':summary(mixture([low,low],[1,1],low)[0]),
'empty_clipped_component':summary(mixture([low,(20,21,20,21)],[1,0],frame)[0]),
'alpha_one':summary(mixture([low,high],[math.log(3),0],frame,alpha=1)[0]),
'gap_boundary_quantiles':{'u': [.55-1e-6,.55,.55+1e-6],'x':[inv(mixture([low,high],[0,0],frame,alpha=1)[0],u) for u in [.55-1e-6,.55,.55+1e-6]]},
'no_finite_global_maximum':{'kappa':'finite per assignment but not universally bounded by a number in proposal; clipping bounds coordinates to image','test_kappa':1000000,'envelope':frame},
'endpoint_beta':{'beta_0_or_1_legal':False},
'all_components_empty':{'legal_under_native_nonempty_initialization':False,'rule':'omit and renormalize cannot define a density when no mass remains'}
}
out={'assignments':{'N':N,'alpha':alpha,'beta':beta,'tau':tau,'kappa':kappa,'native_C_side':L,'image':frame,'scores':[math.log(11/9),0]},'attack_first':attack,'main':full,'q':q,'marginals':segments(m,0),'raster':{'shape':[N,N,3],'first':rgb[0][0],'last':rgb[-1][-1],'antialias_spacing':footprints},'feedback':{'synthetic_decoded_boxes':decoded,'next_native_C':next_C,'next':next_summary},'control':summary(permuted),'declared_naive_uniform_enlargement':uniform,'tracer_naive_native_crop':native,'product_joint_mode_mass':(.81*q[1]+.09/3)**2,'p_joint_mode_mass':.81*q[1]+.09/9,'product_cross_mass':2*(.1+.81*q[0]+.09/3)*(.81*q[1]+.09/3),'probes':probes}
(ROOT/'raw_trace.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))


