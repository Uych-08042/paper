# Distractors are the Real Enemy: Visual Distraction Adversarial Perturbations on SAM2-Based Video Tracking and Segmentation

paper_id: arxiv:2611.32011v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Recent advances in promptable video segmentation have demonstrated strong and generalizable performance across downstream tasks such as Visual Object Tracking (VOT) and Video Object Segmentation (VOS). SAM2
[
33
]
, in particular, extends promptable segmentation to video through a recurrent memory mechanism that propagates object information across frames. Building on this foundational model, recent methods have further improved long-term tracking through stronger motion modeling, memory management, and distractor handling
[
42
,
9
,
37
,
41
,
4
]
. While promptable trackers have become increasingly robust, it remains unclear whether their specialized designs resist adversarial perturbations or share transferable vulnerabilities.
Figure 1
:
Drift-Rate Error (DRE) vs Not-Reported Error (NRE) performance across video perturbation methods. Higher DRE and NRE represent a balanced and comprehensive attack success.
Attacks against single-object tracking and VOS manipulate classification,
bounding-box regression, temporal consistency, trajectories, and motion
cues
[
5
,
25
,
18
,
14
,
13
,
6
]
, or exploit initialization
errors and hard regions to induce persistent segmentation
failure
[
19
,
24
]
. Although these studies show
that temporal recurrence and stored representations can amplify brief
perturbations, their objectives were developed largely for earlier
architectures such as Siamese networks
[
25
]
and do not readily transfer
to foundation models such as SAM2. In parallel, attacks on the Segment Anything
Model (SAM)
[
22
]
consider mask manipulation, universal and prompt-agnostic
perturbations, and feature-specific objectives
[
43
,
15
,
45
,
17
,
20
,
26
,
1
,
28
,
35
,
47
,
39
,
38
,
32
]
,
but remain image-based and overlook the memory-driven dynamics of promptable
video trackers. For SAM2, Robust-SAM showed that adversarial perturbations can
disrupt temporal consistency
[
27
]
, while UAP-SAM2 jointly
perturbs semantic features and consecutive-frame
consistency
[
46
]
. BadVSFM further considers training-time
backdoors
[
44
]
. Yet existing SAM2 attacks still largely
target segmentation degradation or mask disappearance, while their temporal
objectives remain centered on relatively local feature interactions rather
than the long-term object trajectory. This leaves open how an attack can
exploit the longer-term mechanisms that modern promptable trackers use to
preserve and recover target identity under adverse challenges.
We introduce
DistractAttack
, a distractor-centric white-box attack for recurrent promptable segmentation that uses model-supported distractors to destabilize target tracking rather than merely erase the current mask. Its core,
Counterfactual Distractor Search
(CDS), propagates clean and attacked trajectories in parallel: the clean trajectory identifies plausible non-target competitors, while the attacked trajectory reveals which become increasingly influential under a bounded
ℓ
∞
\ell_{\infty}
perturbation. Accumulating this evidence over time, CDS turns local ambiguity into persistent tracking failures, including wrong-object capture, spatial displacement, unstable localization, and disappearance. We evaluate video-level and one-shot perturbations across VOT and VOS, with transfer studies across model scales and state-of-the-art tracker variants. SAM2’s memory mechanism is particularly vulnerable to one-shot initialization perturbations, whose effects persist throughout the video. Under video-perturbation and matched protocol, DistractAttack achieves the highest Drift-Rate Error (DRE) and Not-Reported Error (NRE)
[
23
]
by a substantial margin (see Fig.
1
).
Our core contributions are summarized as follows:
•
We propose the first distractor-centric adversarial attack against SAM2, exposing its vulnerability to distractors in the surrounding scene.
Counterfactual Distractor Search
couples clean and attacked trajectories to exploit evolving distractor evidence and induce persistent tracking failure.
•
We extensively study DistractAttack under two complementary perturbation settings:
Video Perturbation (VP)
and
One-shot Perturbation (OP)
across both VOT and VOS tasks.
•
We provide a broad evaluation against existing attacks and assess real-world practicality of our method via black-box transferability across model sizes and SAM2 tracker variants.

## Method

4.1
Observations and Overview
Figure 2
:
Decoder ambiguity provides useful attack cues.
Lower objectness confidence (x-axis) is associated with (a) greater mask disagreement
D
t
D_{t}
and (b) stronger off-target attention mass. The lines show averages across bins.
Observation I: Mask hypotheses diverge as confidence
falls.
At each frame, the SAM2 decoder produces several mask hypotheses and selects
one using their predicted-IoU scores. We measure their disagreement as
D
t
=
1
−
1
N
c
​
∑
(
i
,
j
)
∈
𝒞
t
IoU
⁡
(
M
t
(
i
)
,
M
t
(
j
)
)
,
N
c
=
|
𝒞
t
|
,
D_{t}=1-\frac{1}{N_{c}}\sum_{(i,j)\in\mathcal{C}_{t}}\operatorname{IoU}\!\left(M_{t}^{(i)},M_{t}^{(j)}\right),\qquad N_{c}=|\mathcal{C}_{t}|,
(3)
where
𝒞
t
\mathcal{C}_{t}
contains all pairs of predicted masks. A larger
D
t
D_{t}
therefore indicates greater disagreement. For this analysis, we run clean SAM2.1-L on ten randomly selected videos, collect frame-wise decoder outputs. As shown in
Fig.
2
(a), disagreement increases as confidence in the
selected output falls. Further analysis shows that SAM 2 often shifts to distractors prior to tracking failure. The discarded
hypotheses therefore provide model-generated proposals for regions that may
compete with the target.
Observation II: Decoder attention moves away from
the target as confidence falls.
The selected mask may remain stable even as attention shifts toward competing
regions. We measure the fraction of mask-token attention outside the target object. Fig.
2
(b) shows that this fraction
rises as confidence falls, indicating growing support outside the target. The
attention map therefore complements the alternative masks in Obs. I by identifying
non-target regions that already influence the decoder.
Together, these observations motivate
Counterfactual Distractor Search
(CDS), which separates evidence collection from perturbation optimization. A
clean trajectory provides target features and competing regions, while an
attacked trajectory reveals how distractor evidence evolves under the bounded
perturbation. Optimization then suppresses target support, biases foreground responses toward
discovered distractors, and corrupts target distinctiveness across multiple
granularities. We consider two settings.
Video Perturbation (VP)
optimizes one perturbation per video, while
One-shot Perturbation (OP)
perturbs only the prompted frame
[
19
,
6
]
. DistractAttack is primarily classified as untargeted because no distractor identity is specified in
advance. Its distractor proposals guide the optimization but may instead exhibit wrong-object capture, spatial
displacement, unstable switching, or disappearance.
(a)
(b)
Figure 3
:
Overview of DistractAttack.
(a) Counterfactual Distractor Search: Clean and attacked trajectories provide counterfactual target references
for proposing, validating, and accumulating distractors.
(b) CDS evidence guides foreground suppression, multi-granular clutter corruption, and
distractor-weighted foreground displacement to induce persistent tracking failure.
4.2
Counterfactual Distractor Search (CDS)
4.2.1
Target Prototype Bank
For an arbitrary feature map
F
F
and region mask
R
R
, we define a
Prototype Generator
:
ψ
⁡
(
F
,
R
)
=
1
|
R
|
​
∑
u
∈
R
F
⁡
(
u
)
.
\psi(F,R)=\frac{1}{|R|}\sum_{u\in R}F(u).
(4)
where
u
u
indexes spatial locations within region
R
R
.
We propagate a clean trajectory and store a reliable clean history of the target in a lightweight
prototype bank
𝒯
\mathcal{T}
. Each reliable clean encoder features
F
t
c
F_{t}^{c}
with selected mask
M
t
s
M_{t}^{s}
contribute a
foreground–background pair using the prototype generator,
p
t
+
=
ψ
⁡
(
F
t
c
,
M
t
s
)
,
p
t
−
=
ψ
⁡
(
F
t
c
,
1
−
M
t
s
)
.
p_{t}^{+}=\psi(F_{t}^{c},M_{t}^{s}),\qquad p_{t}^{-}=\psi(F_{t}^{c},1-M_{t}^{s}).
(5)
The first frame pair is always retained. Later pairs are admitted only when
the model’s predicted-IoU score and objectness logit exceed 0.5 and 0, respectively. To avoid repeatedly storing near-duplicate target appearances, the resulting foreground prototype is further required to pass a cosine novelty gate:
max
m
∈
𝒯
⁡
cos
⁡
(
p
t
+
,
p
m
+
)
<
τ
nov
⟹
𝒯
←
𝒯
∪
{
(
p
t
+
,
p
t
−
)
}
.
\begin{gathered}\max_{m\in\mathcal{T}}\cos\!\left(p_{t}^{+},p_{m}^{+}\right)<\tau_{\mathrm{nov}}\\[-1.0pt]
\Longrightarrow\quad\mathcal{T}\leftarrow\mathcal{T}\cup\{(p_{t}^{+},p_{t}^{-})\}.\end{gathered}
(6)
We set
τ
nov
\tau_{\mathrm{nov}}
to 0.98. These mechanisms help us reject unreliable and
redundant updates while preserving appearance changes needed to distinguish the
target from its surroundings.
4.2.2
Search Components
During video propagation, CDS searches for plausible distractors from a set of signals exposed by the clean and attacked trajectories. We consider three sources of evidence.
A. Semantic Distractor Search.
We use the target prototype bank
𝒯
\mathcal{T}
and the current clean encoder feature map
F
t
c
F_{t}^{c}
to measure whether each spatial location resembles
the target more than its surrounding background.
For each stored target prototype
m
m
,
d
m
​
(
u
)
d_{m}(u)
measures how much location
u
u
resembles the target more than the background:
d
m
​
(
u
)
=
[
cos
⁡
(
F
t
c
​
(
u
)
,
p
m
+
)
−
cos
⁡
(
F
t
c
​
(
u
)
,
p
m
−
)
]
+
.
d_{m}(u)=\Big[\cos\!\left(F_{t}^{c}(u),p_{m}^{+}\right)-\cos\!\left(F_{t}^{c}(u),p_{m}^{-}\right)\Big]_{+}.
(7)
We then normalize each
d
m
d_{m}
by its maximum response and average across stored
target prototypes:
S
t
​
(
u
)
=
1
|
𝒯
|
​
∑
m
∈
𝒯
d
m
​
(
u
)
max
v
⁡
d
m
​
(
v
)
+
ϵ
.
S_{t}(u)=\frac{1}{|\mathcal{T}|}\sum_{m\in\mathcal{T}}\frac{d_{m}(u)}{\max_{v}d_{m}(v)+\epsilon}.
(8)
S
t
S_{t}
provides a spatial map of regions that remain similar to the target across its stored appearances
[
41
]
. We mask the selected target using
M
t
s
M_{t}^{s}
and retain the remaining spatially distinct high-response regions as semantic distractor proposals,
𝒫
t
sem
\mathcal{P}_{t}^{\mathrm{sem}}
.
Proposals in
𝒫
t
sem
\mathcal{P}_{t}^{\mathrm{sem}}
capture plausible appearance-based distractors, but not the decoder’s evolving memory or longer-term temporal behavior. Following Observations I and II, we therefore examine SAM2’s tracking behavior to identify emerging mask-decoder vulnerabilities.
B. Hypothesis Disagreement Observation.
CDS compares the clean decoder’s alternative mask hypotheses with the selected mask
M
t
s
M_{t}^{s}
. If an alternative predicts a distinct region outside
M
t
s
M_{t}^{s}
, we retain that region as an alternative distractor proposal in the set
𝒫
t
alt
\mathcal{P}_{t}^{\mathrm{alt}}
. These proposals are particularly informative because they expose alternative regions the decoder already considers plausible.
However, they may be unavailable when SAM2 is confident, leading to its mask hypotheses largely agreeing.
C. Adversarial Attention-Diffuse Search.
CDS further examines mask-token attention along
a parallel attacked trajectory. We find that this attention begins to spread toward
off-target regions before the predicted mask visibly fails. After scaling each
attention map by its uniform spatial expectation, we define
H
t
​
(
u
)
=
max
k
⁡
log
⁡
(
A
t
,
k
a
​
(
u
)
)
,
H_{t}(u)=\max_{k}\log\!\left(A_{t,k}^{a}(u)\right),
(9)
where
A
t
,
k
a
A_{t,k}^{a}
denotes the attention of mask token
k
k
outside the target.
Positive values of
H
t
H_{t}
therefore indicate stronger attention. The resulting off-target regions enter the attention diffuse set
𝒫
t
att
\mathcal{P}_{t}^{\mathrm{att}}
.
Algorithm 1. Effective Distractor Bank Update Policy
𝒫
t
\mathcal{P}_{t}
: distractor proposal set,
F
t
a
F_{t}^{a}
: attacked feature map,
ℰ
=
{
e
s
}
\mathcal{E}=\{e_{s}\}
: effective distractor bank
K
K
: bank capacity,
θ
merge
\theta_{\mathrm{merge}}
: merge threshold,
η
\eta
: EMA update rate
for
P
t
j
∈
𝒫
t
P_{t}^{j}\in\mathcal{P}_{t}
do
Form a prototype:
q
←
ψ
⁡
(
F
t
a
,
P
t
j
)
q\leftarrow\psi(F_{t}^{a},P_{t}^{j})
Find its closest pair in
ℰ
\mathcal{E}
:
i
←
arg
⁡
max
s
⁡
cos
⁡
(
q
,
e
s
)
i\leftarrow\arg\max_{s}\cos(q,e_{s})
if
cos
⁡
(
q
,
e
i
)
≥
θ
merge
\cos(q,e_{i})\geq\theta_{\mathrm{merge}}
then
Merge:
e
i
←
(
1
−
η
)
​
e
i
+
η
​
q
e_{i}\leftarrow(1-\eta)e_{i}+\eta q
else
if
|
ℰ
|
<
K
|\mathcal{E}|<K
then
Insert
q
q
into
ℰ
\mathcal{E}
else
Replace with the least used slot.
end
if
end
for
4.2.3
Effective Distractor Bank
The three searches provide complementary distractor evidence in the form of binary masks. After removing
overlapping regions, CDS combines all available proposals into
𝒫
t
=
𝒫
t
sem
∪
𝒫
t
alt
∪
𝒫
t
att
.
\mathcal{P}_{t}=\mathcal{P}_{t}^{\mathrm{sem}}\cup\mathcal{P}_{t}^{\mathrm{alt}}\cup\mathcal{P}_{t}^{\mathrm{att}}.
(10)
Much like the target prototype bank
𝒯
\mathcal{T}
, an
Effective Distractor Bank
ℰ
=
{
e
s
}
s
=
1
K
\mathcal{E}=\{e_{s}\}_{s=1}^{K}
admits a compact history of competing
appearances using
𝒫
t
\mathcal{P}_{t}
and the adversarial encoder feature
F
t
a
F^{a}_{t}
. Unlike the target prototype bank, whose identity is initiated by the initial prompt, these proposals carry no annotation anchors. Naive updates may therefore
split one distractor across multiple slots or merge distinct distractors. We
use conservative association and updates to maintain stable histories.
Effective Distractor Bank Update Policy.
Each proposal in
𝒫
t
\mathcal{P}_{t}
forms a prototype from gradient-detached
F
t
a
F_{t}^{a}
for comparison
with occupied slots in
ℰ
\mathcal{E}
. If its
closest slot is sufficiently similar, the two are merged through an exponential
moving average (EMA)
[
34
]
. Otherwise, the candidate fills an empty slot or replaces the least-used one when the bank is full. A least used slot is the one that has the least EMA update. This turns repeated evidence into a compact set of stable distractors, preventing the bank from growing with redundant regions and focusing the attack on a few
effective
alternatives (See Algorithm
4.2.2
).
4.3
Attack Objectives
The attack objective set is designed to induce persistent tracking failure. Using the target prototype and effective
distractor banks accumulated over time, it suppresses foreground support on the
target, promotes CDS-selected competing regions, and corrupts
target distinctiveness along the attacked trajectory.
Foreground suppression.
Given the attacked mask
M
t
a
M_{t}^{a}
and the clean predicted target
M
t
s
M_{t}^{s}
from the parallel clean trajectory, we
first suppress the attacked prediction
M
t
a
M_{t}^{a}
over the clean target
M
t
s
M_{t}^{s}
:
ℒ
mask
=
BCE
M
t
s
⁡
(
M
t
a
,
𝟎
)
,
\mathcal{L}_{\mathrm{mask}}=\operatorname{BCE}_{M_{t}^{s}}\left(M_{t}^{a},\mathbf{0}\right),
(11)
where
BCE
R
\operatorname{BCE}_{R}
evaluates binary cross entropy only within
R
R
. Unlike objectives
that also suppress the background
[
46
,
43
]
, this leaves off-target regions available to
receive foreground support.
Distractor-weighted foreground displacement.
Foreground suppression removes support from the target but does not specify
where it should move. A complete displacement objective can instead promote
foreground to be over the active CDS proposals:
ℒ
disp
=
1
|
𝒫
t
|
​
∑
j
∈
𝒫
t
BCE
P
t
j
⁡
(
M
t
a
,
𝟏
)
,
{\mathcal{L}}_{\mathrm{disp}}=\frac{1}{|\mathcal{P}_{t}|}\sum_{j\in\mathcal{P}_{t}}\operatorname{BCE}_{P_{t}^{j}}\left(M_{t}^{a},\mathbf{1}\right),
(12)
where
𝒫
t
\mathcal{P}_{t}
is the current distractor proposal set. Treating all proposals equally, however, ignores which regions repeatedly expose the strongest vulnerabilities along the attacked trajectory
[
29
]
. Promoting multiple unrelated regions also conflicts with the tracker’s single-target nature and weakens the attack. We therefore leverage the effective distractor bank which preserves evidence from the strongest proposal trajectories, providing long-term precedent and a coherent attack direction. For each proposal
P
t
j
P_{t}^{j}
, we pool
z
t
j
=
ψ
⁡
(
F
t
a
,
P
t
j
)
z_{t}^{j}=\psi(F_{t}^{a},P_{t}^{j})
and define
a
t
j
a_{t}^{j}
as its maximum cosine similarity to the occupied distractor slots in
ℰ
\mathcal{E}
. We then apply softmax:
w
t
j
=
e
a
t
j
/
τ
w
∑
q
∈
𝒫
t
e
a
t
q
/
τ
w
,
j
∈
𝒫
t
,
w_{t}^{j}=\frac{e^{\,a_{t}^{j}/\tau_{w}}}{\sum_{q\in\mathcal{P}_{t}}e^{\,a_{t}^{q}/\tau_{w}}},\qquad j\in\mathcal{P}_{t},
(13)
so that
w
t
j
w_{t}^{j}
concentrates foreground on proposals most strongly
supported by the accumulated distractor evidence.
τ
w
\tau_{w}
denotes temperature. The resulting enhanced objective is
ℒ
disp
=
∑
j
∈
𝒫
t
w
t
j
​
BCE
P
t
j
⁡
(
M
t
a
,
𝟏
)
.
\mathcal{L}_{\mathrm{disp}}=\sum_{j\in\mathcal{P}_{t}}w_{t}^{j}\,\operatorname{BCE}_{P_{t}^{j}}\left(M_{t}^{a},\mathbf{1}\right).
(14)
Multi-granular clutter corruption.
Mask displacement biases foreground support toward competing regions, but the
target may remain sufficiently distinct
in feature space, deeming it sufficient enough for SAM2 to continue tracking the true target. We therefore contrast attacked feature maps against the effective distractor bank
ℰ
\mathcal{E}
and
the clean target foreground prototypes
𝒯
+
=
{
p
m
+
}
\mathcal{T}^{+}=\{p_{m}^{+}\}
.
For an arbitrary feature
q
q
, we directly define a multi-positive contrastive
loss as
ℒ
con
,
q
=
−
log
⁡
∑
e
∈
ℰ
e
cos
⁡
(
q
,
e
)
/
τ
c
∑
e
∈
ℰ
e
cos
⁡
(
q
,
e
)
/
τ
c
+
∑
p
∈
𝒯
+
e
cos
⁡
(
q
,
p
)
/
τ
c
.
\mathcal{L}_{\mathrm{con},q}=-\log\frac{\displaystyle\sum_{e\in\mathcal{E}}e^{\cos(q,e)/\tau_{c}}}{\displaystyle\sum_{e\in\mathcal{E}}e^{\cos(q,e)/\tau_{c}}+\sum_{p\in\mathcal{T}^{+}}e^{\cos(q,p)/\tau_{c}}}.
(15)
Minimizing this loss pulls the representation toward accumulated distractors
while pushing it away from the clean target history
[
21
,
7
]
.
τ
c
\tau_{c}
denotes contrastive temperature.
From
F
t
a
F_{t}^{a}
, we form a global query
q
t
G
q_{t}^{G}
by average pooling and local
queries
q
t
u
q_{t}^{u}
from its patch features, and evaluate the contrast at both
granularities.
The resulting objective is
ℒ
clut
=
η
G
​
ℒ
con
,
q
t
G
+
η
L
​
∑
u
α
t
u
​
ℒ
con
,
q
t
u
.
\mathcal{L}_{\mathrm{clut}}=\eta_{G}\,\mathcal{L}_{\mathrm{con},q_{t}^{G}}+\eta_{L}\sum_{u}\alpha_{t}^{u}\,\mathcal{L}_{\mathrm{con},q_{t}^{u}}.
(16)
where
α
t
u
\alpha_{t}^{u}
is weight over target-region features, focusing the local contrastive loss on the target region to more effectively weaken its representation. The complete objective is
ℒ
=
λ
M
​
ℒ
mask
+
λ
D
​
ℒ
disp
+
λ
C
​
ℒ
clut
.
\mathcal{L}=\lambda_{M}\mathcal{L}_{\mathrm{mask}}+\lambda_{D}\mathcal{L}_{\mathrm{disp}}+\lambda_{C}\mathcal{L}_{\mathrm{clut}}.
(17)
where
λ
M
\lambda_{M}
,
λ
D
\lambda_{D}
,
λ
C
\lambda_{C}
are loss coefficients.
Using the computed gradient
g
𝒲
{g}_{\mathcal{W}}
, the perturbation is a signed gradient update
[
11
,
30
]
:
δ
←
Π
∥
δ
∥
∞
≤
ϵ
​
(
δ
−
α
​
sign
⁡
(
g
𝒲
)
)
,
\delta\leftarrow\Pi_{\lVert\delta\rVert_{\infty}\leq\epsilon}\left(\delta-\alpha\operatorname{sign}\left({g}_{\mathcal{W}}\right)\right),
(18)
where
α
\alpha
is the step size and the scope of
δ
\delta
follows one of the following perturbation settings:
•
Video Perturbation (VP):
A separate perturbation
δ
v
\delta_{v}
is optimized for each video
v
v
.
Once optimized, the same perturbation is applied across all frames of that video.
•
One-shot Perturbation (OP):
We consider a more practical setting in which the adversary can manipulate only the initially prompted frame
[
19
,
6
]
. The attacked sequence is defined as
x
~
t
=
{
clip
⁡
(
x
0
+
δ
o
)
,
t
=
0
,
x
t
,
t
>
0
,
‖
δ
o
‖
∞
≤
ϵ
.
\widetilde{x}_{t}=\begin{cases}\operatorname{clip}(x_{0}+\delta_{o}),&t=0,\\
x_{t},&t>0,\end{cases}\qquad\|\delta_{o}\|_{\infty}\leq\epsilon.
(19)
At each optimization step, clean and attacked trajectories are initialized from
the same prompt and propagated over a rollout of
N
N
frames to feed banks
𝒯
\mathcal{T}
and
ℰ
\mathcal{E}
. Here,
N
N
defines only the observation horizon
for bank construction and introduces no additional prompts, annotations, or
perturbations to later frames. Both banks are detached and used as temporal
context for the attack objective, while gradients are propagated only to
δ
o
\delta_{o}
. Once optimized,
δ
o
\delta_{o}
is applied once to the prompted frame,
after which the tracker proceeds on the remaining clean frames without further
adversarial intervention.
Importantly, in both settings, only the initial mask and video frames are known to the adversary.
