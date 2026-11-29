# P-SRM: Selective Recovery of Rejected Predictions in Visual Tracking

paper_id: arxiv:2609.39832v1
tier: H
source_used: html_arxiv
warning: none

## Intro

Visual tracking estimates target locations across video frames. Many tracking methods use explicit rejection mechanisms to filter unreliable predictions. The TrackNet family targets small, fast-moving sports objects, including tennis balls and shuttlecocks. It decodes positions from heatmaps and suppresses weak responses before reporting locations
[
1
,
2
,
3
]
. TAP-Net and TAPIR track specified points on physical surfaces and use visibility or localization uncertainty to judge prediction validity
[
4
,
5
]
. KCF locates generic objects using correlation-filter responses
[
6
]
; the implementation used here accepts or rejects predictions based on the response peak. These mechanisms serve their respective tasks by separating accepted outputs from rejected candidates.
Native rejection, however, does not necessarily imply incorrect localization. For example, a tracker may correctly locate a fast-moving shuttlecock in a blurred frame, yet withhold that position because its confidence score or heatmap peak falls below the threshold. Recovering this correctly localized but rejected candidate can restore a missing output. Yet rejected candidates also include mislocalizations and predictions made when the target is invisible. The key challenge is therefore to distinguish correctly localized candidates from these actual errors.
Related work addresses the distinction between reliable predictions and errors. Confidence calibration aligns predicted probabilities with correctness likelihood
[
7
]
. Mask Scoring R-CNN and MFTIQ estimate the quality of masks and flow correspondences, respectively
[
8
,
9
]
. ByteTrack uses low-score detections through association
[
10
]
, while SelectiveNet jointly learns prediction and rejection
[
11
]
. These approaches aim to improve confidence reliability, quality assessment, or prediction association and selection. We instead study candidate verification after native rejection: can the original tracker’s evidence identify and recover correctly localized candidates while preserving native accepted outputs and candidate coordinates?
To answer this question, we propose P-SRM (Post-rejection Selective Recovery Method). P-SRM combines adapted spatial evidence, motion history, and native decision margins to reassess rejected candidates and selectively readmit reliable predictions (Fig.
1
). Our experiments confirm that native rejection does discard correctly localized candidates that can be identified and recovered. The results further show that recovering these candidates can also improve tracking performance.
Overall, our contributions include: (i) we identify correctly localized predictions excluded by native rejection, distinguishing admission errors from localization failures; (ii) we develop P-SRM to recover these candidates while preserving native accepted outputs and candidate coordinates; and (iii) we validate its identification and tracking benefits across six trackers and four datasets.
Table 1:
Tracking results (%). RTX 4090 inference (KCF: CPU).
N
C
N_{C}
: correct rejected candidates;
n
¯
C
\bar{n}_{C}
: three-seed mean correct recoveries (recovery %).
‡
\ddagger
: TAP-Net FPS uses clip-amortized latency. Overhead includes clip-to-frame evidence preparation; separate profiling measures 3.94 ms/frame for preparation and 1.08 for core recovery.
Method / Source
Dataset
Setting
Acc.
Pre.
Rec.
F1
AP
r
AJ
OA
N
C
N_{C}
n
¯
C
\bar{n}_{C}
(recovery %)
FPS
Extra latency
(ms/frame)
Category-specific tracking
TrackNetV1
AVSS 2019
[
2
]
Shuttlecock
Native
52.06
88.99
46.48
61.06
62.83
–
–
125
25.3
7.14
+P-SRM
52.89
88.14
47.92
62.09
73.72
–
–
124.3 (99.47)
21.5
RacketVision
Native
55.40
79.57
59.18
67.88
49.21
–
–
23
25.3
+P-SRM
55.61
78.79
60.06
68.16
54.02
–
–
22.0 (95.65)
21.5
TrackNetV2
ICPAI 2020
[
3
]
Shuttlecock
Native
83.62
97.60
82.35
89.33
53.92
–
–
771
39.8
4.27
+P-SRM
84.42
97.30
83.57
89.91
66.08
–
–
113.3 (14.70)
34.0
RacketVision
Native
64.89
87.45
67.62
76.27
35.70
–
–
365
39.8
+P-SRM
65.26
87.23
68.28
76.60
51.38
–
–
25.3 (6.94)
34.0
TrackNetV3
MM Asia 2023
[
1
]
Shuttlecock
Native
92.25
98.24
92.45
95.25
54.40
–
–
392
8.5
5.30
+P-SRM
92.37
98.11
92.71
95.33
55.48
–
–
20.7 (5.27)
8.2
RacketVision
Native
75.03
88.59
80.47
84.33
60.48
–
–
394
8.5
+P-SRM
76.75
88.58
82.81
85.60
74.00
–
–
106.7 (27.07)
8.2
Point tracking
TAP-Net
NeurIPS 2022
[
4
]
TAP-Vid Kinetics
Native
80.37
75.36
91.03
82.46
19.92
38.68
79.62
54,759
517.3
‡
\ddagger
4.99
‡
\ddagger
+P-SRM
80.81
75.38
92.29
82.98
52.05
39.13
80.29
7,657.3 (13.98)
144.4
‡
\ddagger
Online TAPIR
ICCV 2023
[
5
]
TAP-Vid Kinetics
Native
89.83
88.57
93.23
90.84
34.91
50.12
83.93
44,115
54.9
1.90
+P-SRM
89.92
88.16
94.00
90.99
42.55
50.29
84.35
5,022.7 (11.39)
49.7
Generic object tracking
KCF
TPAMI 2015
[
6
]
OTB2013
Native
32.72
87.31
34.34
49.29
43.50
–
–
2,552
252.7
0.82
+P-SRM
33.51
86.82
35.29
50.18
45.04
–
–
279.7 (10.96)
209.4

## Method

P-SRM applies to trackers that expose an explicit validity decision together with rejected candidate locations and spatial evidence (Fig.
1
).
2.1
Problem setting and recoverable candidates
For candidate
𝐜
t
\mathbf{c}_{t}
at frame
t
t
,
d
t
=
1
d_{t}=1
denotes native acceptance and
d
t
=
0
d_{t}=0
rejection. Within the rejected set, we distinguish three classes:
C
C
, visible and correctly localized;
L
L
, visible but mislocalized; and
A
A
, the target is annotated as invisible.
Point candidates are correct when
‖
𝐜
t
−
𝐜
t
⋆
‖
2
≤
ϵ
\|\mathbf{c}_{t}-\mathbf{c}_{t}^{\star}\|_{2}\leq\epsilon
, where
𝐜
t
⋆
\mathbf{c}_{t}^{\star}
is the annotation and
ϵ
\epsilon
the localization tolerance. Box candidates require an intersection-over-union of at least
0.5
0.5
with the annotated box.
With candidate coordinates fixed,
C
C
is the recoverable class. Annotations define the correctness target
y
t
=
1
y_{t}=1
for
C
C
and
y
t
=
0
y_{t}=0
otherwise; inference estimates correctness from available evidence.
2.2
Spatial evidence adaptation and quality learning
Identifying recoverable candidates requires assessing target presence and its spatial agreement with the candidate. The adapter aligns
𝐜
t
\mathbf{c}_{t}
with evidence
E
t
E_{t}
from the same native forward pass, producing response plane
R
t
R_{t}
, candidate support
S
t
S_{t}
, and valid support
V
t
V_{t}
. These encode the response distribution, candidate location, and usable image regions, respectively:
(
X
t
,
𝐠
t
)
=
𝒜
b
​
(
E
t
,
𝐜
t
)
,
X
t
=
R
t
∥
S
t
∥
V
t
.
(X_{t},\mathbf{g}_{t})=\mathcal{A}_{b}(E_{t},\mathbf{c}_{t}),\quad X_{t}=R_{t}\mathbin{\|}S_{t}\mathbin{\|}V_{t}.
(1)
Here
b
b
identifies the tracker and
∥
\mathbin{\|}
denotes concatenation. Geometry
𝐠
t
\mathbf{g}_{t}
contains normalized candidate coordinates and in-frame and support-boundary indicators.
Encoder
f
θ
f_{\theta}
extracts response patterns; projection
g
θ
g_{\theta}
combines them with candidate geometry for the admission head
[
8
]
:
𝐳
t
=
g
θ
​
(
vec
⁡
(
f
θ
​
(
X
t
)
)
∥
𝐠
t
)
,
ℓ
t
=
𝐰
q
⊤
​
𝐳
t
+
b
q
.
\mathbf{z}_{t}=g_{\theta}\!\left(\vecop(f_{\theta}(X_{t}))\mathbin{\|}\mathbf{g}_{t}\right),\qquad\ell_{t}=\mathbf{w}_{q}^{\top}\mathbf{z}_{t}+b_{q}.
(2)
The quality score
p
t
=
σ
⁡
(
ℓ
t
)
p_{t}=\sigma(\ell_{t})
is trained against
y
t
y_{t}
.
A training-only presence head
u
t
=
𝐰
a
⊤
​
𝐳
t
+
b
a
u_{t}=\mathbf{w}_{a}^{\top}\mathbf{z}_{t}+b_{a}
complements correctness supervision with visibility labels
a
t
=
1
a_{t}=1
for
C
∪
L
C\cup L
and
a
t
=
0
a_{t}=0
for
A
A
:
ℒ
init
=
𝔼
t
∈
ℛ
tr
​
[
ℒ
cls
,
t
+
λ
a
​
ℒ
pre
,
t
]
.
\mathcal{L}_{\mathrm{init}}=\mathbb{E}_{t\in\mathcal{R}_{\mathrm{tr}}}\left[\mathcal{L}_{\mathrm{cls},t}+\lambda_{a}\mathcal{L}_{\mathrm{pre},t}\right].
(3)
Here
ℒ
cls
,
t
=
B
w
y
​
(
p
t
,
y
t
)
\mathcal{L}_{\mathrm{cls},t}=B_{w_{y}}(p_{t},y_{t})
and
ℒ
pre
,
t
=
B
w
a
​
(
σ
⁡
(
u
t
)
,
a
t
)
\mathcal{L}_{\mathrm{pre},t}=B_{w_{a}}(\sigma(u_{t}),a_{t})
are admission and presence losses.
B
w
B_{w}
is positive-class-weighted binary cross-entropy on rejected training set
ℛ
tr
\mathcal{R}_{\mathrm{tr}}
, with auxiliary weight
λ
a
\lambda_{a}
. Only the admission logit enters fusion.
Ranking refinement uses positive and negative sets
𝒫
,
𝒩
\mathcal{P},\mathcal{N}
defined by
y
t
y_{t}
. Pairwise loss
L
i
​
j
=
[
κ
−
(
p
i
−
p
j
)
]
+
2
L_{ij}=[\kappa-(p_{i}-p_{j})]_{+}^{2}
, for
i
∈
𝒫
,
j
∈
𝒩
i\in\mathcal{P},j\in\mathcal{N}
, encourages higher scores for correct candidates. The KL-DRO partial-AUC (pAUC) objective
[
12
]
emphasizes larger pairwise errors:
ℒ
pAUC
=
Λ
|
𝒫
|
​
∑
i
∈
𝒫
log
⁡
[
1
|
𝒩
|
​
∑
j
∈
𝒩
exp
⁡
(
L
i
​
j
Λ
)
]
.
\mathcal{L}_{\mathrm{pAUC}}=\frac{\Lambda}{|\mathcal{P}|}\sum_{i\in\mathcal{P}}\log\!\left[\frac{1}{|\mathcal{N}|}\sum_{j\in\mathcal{N}}\exp\!\left(\frac{L_{ij}}{\Lambda}\right)\right].
(4)
Here
[
x
]
+
=
max
⁡
(
x
,
0
)
[x]_{+}=\max(x,0)
,
κ
\kappa
is the desired score separation, and
Λ
\Lambda
controls the emphasis on larger pairwise errors.
2.3
History and native decision fusion
To complement spatial evidence with motion consistency, P-SRM uses past accepted states
ℋ
t
=
{
(
k
,
𝐜
k
,
𝝃
k
)
:
k
<
t
,
d
k
=
1
}
\mathcal{H}_{t}=\{(k,\mathbf{c}_{k},\boldsymbol{\xi}_{k}):k<t,d_{k}=1\}
, where
𝝃
k
\boldsymbol{\xi}_{k}
stores confidence information.
When at least two past acceptances are available, the latest positions at
t
1
<
t
2
<
t
t_{1}<t_{2}<t
provide a velocity estimate. Extrapolating it to the current frame gives the candidate’s deviation from the expected position:
𝐯
t
=
𝐜
t
2
−
𝐜
t
1
t
2
−
t
1
,
𝐞
t
=
𝐜
t
−
𝐜
t
2
−
(
t
−
t
2
)
​
𝐯
t
.
\mathbf{v}_{t}=\frac{\mathbf{c}_{t_{2}}-\mathbf{c}_{t_{1}}}{t_{2}-t_{1}},\qquad\mathbf{e}_{t}=\mathbf{c}_{t}-\mathbf{c}_{t_{2}}-(t-t_{2})\mathbf{v}_{t}.
(5)
History descriptor
𝐫
t
=
ψ
⁡
(
𝐜
t
,
ℋ
t
)
\mathbf{r}_{t}=\psi(\mathbf{c}_{t},\mathcal{H}_{t})
combines this deviation, time gaps, and confidence statistics. Unavailable terms are zero-filled before standardization, with flags for zero, one, or at least two past acceptances.
Native margin
m
t
m_{t}
indicates the candidate’s position relative to the native admission boundary. Fusion combines spatial quality logit
ℓ
t
\ell_{t}
with history
𝐫
t
\mathbf{r}_{t}
, then incorporates
m
t
m_{t}
:
q
t
\displaystyle q_{t}
=
𝐚
⊤
​
T
1
​
(
ℓ
t
∥
𝐫
t
)
+
b
1
,
\displaystyle=\mathbf{a}^{\top}T_{1}(\ell_{t}\mathbin{\|}\mathbf{r}_{t})+b_{1},
(6)
s
t
\displaystyle s_{t}
=
σ
⁡
(
𝐛
⊤
​
T
2
​
(
q
t
∥
m
t
)
+
b
2
)
.
\displaystyle=\sigma\!\left(\mathbf{b}^{\top}T_{2}(q_{t}\mathbin{\|}m_{t})+b_{2}\right).
With the quality network fixed, the readouts are fitted sequentially using video-grouped five-fold cross-fitting and
L
2
L_{2}
-regularized, class-balanced binary cross-entropy against
y
t
y_{t}
. The second uses the first’s out-of-fold logits. Standardization transforms
T
1
,
T
2
T_{1},T_{2}
estimate means and standard deviations from each fitting partition. Readouts and transforms are refitted on all source fitting data and fixed for external evaluation.
2.4
Selective recovery
We select
τ
⋆
\tau^{\star}
from pooled out-of-fold scores of the second readout to maximize correct recoveries under the predefined source-domain calibration rules. The threshold is then fixed, preserving native acceptances and readmitting rejected candidates when
s
t
≥
τ
⋆
s_{t}\geq\tau^{\star}
:
d
^
t
=
{
1
,
d
t
=
1
,
𝕀
[
s
t
≥
τ
⋆
]
,
d
t
=
0
,
\widehat{d}_{t}=\begin{cases}1,&d_{t}=1,\\[2.0pt]
\mathbb{I}[s_{t}\geq\tau^{\star}],&d_{t}=0,\end{cases}
(7)
where
𝕀
⁡
[
⋅
]
\mathbb{I}[\cdot]
is the indicator function. Admitted candidates retain their original coordinates.
Native
+P-SRM
Native
+P-SRM
Native
+P-SRM
Native
+P-SRM
Figure 2:
Recovery examples across three tracking categories. Gray dashed markers show native-rejected candidates; blue markers show the same candidates after recovery. Examples are from RacketVision, Shuttlecock, Kinetics, and OTB2013.
