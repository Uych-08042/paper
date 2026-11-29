# RRTrack: Robust and Recoverable Object 6D Pose Tracking for Dynamic Scenes

paper_id: arxiv:2607.23669v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Accurate and real-time object 6D pose tracking is a fundamental perception capability for intelligent robotic systems, enabling applications such as manipulation
[
36
]
, visual servoing
[
8
]
, and mobile navigation
[
13
]
. Compared with single-frame pose estimation, 6D pose tracking continuously estimates object poses over time and provides stable spatial information for downstream planning and control. In practical industrial environments, however, robots frequently encounter rapid object motion, abrupt viewpoint changes, and temporary target disappearance caused by manipulator motion, workspace constraints, or dynamic platforms. These factors often lead to tracking failure and task interruption. Therefore, developing a robust and recoverable 6D pose tracking framework remains an open challenge for industrial robotic systems.
0
0
20
20
40
40
60
60
80
80
100
100
0
0
0.2
0.2
0.4
0.4
0.6
0.6
0.8
0.8
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
FoundationPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
GigaPose
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RGBTrack
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
RRTrack (Ours)
Frame rate (FPS)
ADD-S@0.1d
Fig. 1:
Motivation and performance overview of the proposed RRTrack. Top: the target undergoes fast camera-relative motion, becomes fully occluded, and then reappears with a large displacement, requiring online loss detection and pose recovery. Bottom: equal-subset mean comparison on the proposed synthetic benchmark, where RRTrack improves tracking accuracy while achieving 55.2 FPS.
Recent advances in CAD-model-based pose estimation have significantly improved the generalization capability toward unseen objects
[
18
]
. Methods such as FoundationPose
[
31
]
and GigaPose
[
21
]
leverage render-and-compare refinement to achieve strong pose estimation performance. Building upon these developments, existing tracking approaches have gradually evolved from pose-only tracking to hybrid 2D–6D tracking frameworks. Recently, methods such as RGBTrack
[
10
]
and DynamicPose
[
16
]
introduced image-space tracking cues to enhance robustness under rapid motion.
Despite these advances, current methods still suffer from two major limitations. First, pose-based tracking heavily depends on local optimization and may fail when the object moves outside the convergence basin of the pose refiner. Second, although 2D tracking can maintain object support under fast motion, it often lacks geometric verification and may gradually drift during occlusion or appearance changes. Once unreliable observations are incorporated into memory updates or pose refinement, errors accumulate and eventually cause irreversible tracking failure. Moreover, most existing approaches focus on tracking continuity while providing limited capability for recovering from disappearance–reappearance events. Consequently, robust tracking and reliable recovery remain largely disconnected processes.
Addressing this problem involves three unique challenges. First, rapid inter-frame motion may invalidate pose-conditioned local refinement. Second, prolonged occlusion can contaminate visual memory and induce long-term drift. Third, disappearance–reappearance events require efficient pose re-initialization without sacrificing real-time performance. These challenges highlight the need for a unified framework that jointly considers tracking robustness, memory reliability, and recovery efficiency.
To address these challenges, we propose RRTrack, a training-free and recoverable object 6D pose tracking framework for unseen objects. RRTrack establishes a closed-loop interaction between memory-based video object segmentation and CAD-model-based pose refinement. Specifically, a memory-based segmentation module maintains object support under rapid motion, while a frozen FoundationPose refiner continuously updates object poses from RGB-D observations. To suppress drift accumulation, we further introduce a rendered-mask agreement mechanism that evaluates the consistency between propagated segmentation masks and rendered pose masks. This mechanism regulates memory updates, verifies tracking reliability, and triggers corrective pose updates when inconsistencies occur.
Furthermore, RRTrack incorporates a recovery-oriented tracking strategy to handle disappearance–reappearance events. A DINOv2-based dual-bank recovery module jointly exploits offline synthetic templates and online observation anchors to generate candidates, which are subsequently refined and verified through geometric consistency checks. An adaptive threshold controller further stabilizes transitions among tracking, correction, lost, and recovery states. By tightly coupling visual memory, geometric verification, and retrieval-based recovery, RRTrack achieves robust long-term tracking without manual re-initialization.
Existing 6D pose benchmarks mainly emphasize per-frame accuracy or relatively mild tracking conditions
[
11
]
, leaving limited coverage of the dynamic and heavily occluded scenes targeted in this work. Therefore, we introduce a synthetic benchmark consisting of 3 robotics scenarios, covering 38 video–object tracking episodes and 72 lost–reappear events across 22 RGB-D videos. We further conduct real-world agile-drone experiments for qualitative validation. On the synthetic benchmark, RRTrack improves the equal-subset mean ADD-S AR by 66.3% and ADD-S AUC by 65.7% compared with FoundationPose, while running at 55.2 FPS.
Our contributions are summarized as follows:
•
A 2D–6D closed-loop object 6D pose tracker that unifies temporal visual memory and geometric pose estimation, using rendered-mask agreement to validate observations and protect memory updates.
•
A DINOv2-based dual-bank recovery strategy with state-aware management for efficient pose re-initialization after target loss.
•
A synthetic benchmark for evaluating 6D pose tracking under fast motion, full occlusion, and reappearence in robotic settings.

## Method

RRTrack consists of two main components, as shown in Fig.
2
. The first is a closed-loop 2D–6D tracking, which couples a memory-based 2D tracker with a frozen FoundationPose refiner. The second is a DINOv2-based dual-bank recovery, which maintains offline synthetic templates and online observation anchors after tracking loss.
Fig. 2:
Overview of RRTrack. Given an RGB–D stream, VOS propagates the object mask
ℳ
t
\mathcal{M}_{t}
and the refiner updates the 6D pose
T
t
T_{t}
. The pose-rendered mask
ℛ
t
\mathcal{R}_{t}
is then compared with
ℳ
t
\mathcal{M}_{t}
. Their agreement, together with the VOS confidence
H
t
H_{t}
, controls state transitions and quality-gated updates to VOS memory and the online template bank. When local pose drift occurs but the mask remains reliable, snap correction re-estimates translation from the mask center and depth. When tracking failure is indicated by low mask agreement, insufficient mask support, or pose stagnation, RRTrack switches to recovery. The recovery module retrieves Top-
K
K
coarse pose hypotheses separately from an offline templates bank and an online observation anchors bank. After viewpoint compensation is applied to the offline hypotheses, all candidates are refined and ranked. Finally, the highest-ranked candidate is verified by mask agreement before being accepted.
III-A
Closed-Loop 2D–6D Tracking
The closed-loop tracker maintains object support in 2D, verifies the propagated support through 6D rendered-mask agreement, and uses the verified geometry to control correction and memory updates. This design allows the 2D and 6D streams to complement each other: the 2D stream provides a stable observation cue, while the 6D stream filters unreliable masks before they are commited.
Rendered-mask agreement for tracking assessment
The closed loop requires a memory-based 2D observation module that can maintain object support across short occlusions and appearance changes. We use CUTIE
[
7
]
as this module to propagate an object-centric mask over time. Given the current RGB frame and the maintained memory, the module outputs a propagated mask
ℳ
t
\mathcal{M}_{t}
and a confidence signal derived from the prediction entropy. Given the current pose estimate
T
t
T_{t}
, we render a binary object mask
ℛ
t
\mathcal{R}_{t}
and compare it with
ℳ
t
\mathcal{M}_{t}
using mask agreement scores
P
t
=
|
ℳ
t
∩
ℛ
t
|
|
ℳ
t
|
,
S
t
=
|
ℳ
t
∩
ℛ
t
|
|
ℛ
t
|
,
P_{t}=\frac{|\mathcal{M}_{t}\cap\mathcal{R}_{t}|}{|\mathcal{M}_{t}|},\qquad S_{t}=\frac{|\mathcal{M}_{t}\cap\mathcal{R}_{t}|}{|\mathcal{R}_{t}|},
(1)
where
P
t
P_{t}
measures how well the rendered pose explains the propagated 2D support, and
S
t
S_{t}
measures how much of the rendered object remains covered by the propagated mask. We further compute the average foreground entropy
H
t
H_{t}
of the VOS prediction as an entropy-based confidence signal.
P
t
P_{t}
,
S
t
S_{t}
, and
H
t
H_{t}
characterize whether the current frame is both geometrically consistent and visually reliable.
Snap correction for local drift
In our dynamic setting, fast inter-frame motion can make local 6D refinement fail even when the propagated mask remains usable. We therefore trigger a local snap update when precision falls below the tracking threshold. When the propagated-mask area remains sufficiently large, RRTrack uses the 2D observation to re-estimate translation before full recovery is required. We denote this trigger by
I
snap
=
𝕀
⁡
(
P
t
<
τ
P
track
∧
|
ℳ
t
|
≥
a
snap
)
,
I_{\mathrm{snap}}=\mathbb{I}\big(P_{t}<\tau_{P}^{\mathrm{track}}\;\wedge\;|\mathcal{M}_{t}|\geq a_{\mathrm{snap}}\big),
(2)
where
τ
P
track
\tau_{P}^{\mathrm{track}}
is the tracking-continuation threshold supplied by an exponential moving average–median absolute deviation (EMA–MAD) adaptive threshold manager. The manager updates EMA and MAD statistics only on stable tracking frames and derives metric-specific thresholds from these robust running statistics. The term
a
snap
a_{\mathrm{snap}}
denotes the minimum propagated-mask area required for local correction. We adopt the current 2D observation to construct a translation-only proposal. Let
𝐜
⁡
(
ℳ
t
)
\mathbf{c}(\mathcal{M}_{t})
denote the 2D box center of
ℳ
t
\mathcal{M}_{t}
, and let
z
t
z_{t}
denote the median valid depth from
D
t
D_{t}
inside the mask region. We back-project this visual center into the camera frame as
𝐭
^
t
=
Π
−
1
​
(
𝐜
⁡
(
ℳ
t
)
,
z
t
,
K
)
,
\hat{\mathbf{t}}_{t}=\Pi^{-1}(\mathbf{c}(\mathcal{M}_{t}),z_{t};K),
(3)
where
Π
−
1
​
(
⋅
,
K
)
\Pi^{-1}(\cdot;K)
denotes back-projection from a 2D point and depth to camera-frame 3D coordinates using the camera intrinsic matrix
K
K
. The proposal keeps the previous rotation unchanged and only overwrites translation,
T
^
t
=
[
R
t
−
1
∣
𝐭
^
t
]
.
\hat{T}_{t}=[R_{t-1}\mid\hat{\mathbf{t}}_{t}].
(4)
This proposal is then passed to the local 6D refiner. The snap operation helps correct moderate drift by realigning the pose with the current 2D support before complete tracking failure.
Quality-gated memory injection
The two agreement scores separate different writeback conditions. A high
P
t
P_{t}
indicates that the propagated mask is largely explained by the current rendered pose, whereas a high
S
t
S_{t}
indicates that the rendered object is sufficiently covered by the propagated observation. When
P
t
P_{t}
is high but
S
t
S_{t}
is low, the observation may correspond to an occluded or under-segmented object region. Storing it as a persistent anchor would bias later memory retrieval toward partial views. We therefore use stricter
P
t
P_{t}
–
S
t
S_{t}
gates for long-term memory and online-bank updates, and a separate confidence gate for short-term VOS memory.
The same agreement signals are used to decide whether the current observation should be written back into persistent memory, and the online template bank. We use
τ
∗
\tau_{*}
for precision, entropy, and other decision thresholds, and reserve
ρ
∗
\rho_{*}
for support thresholds based on
S
t
S_{t}
. All thresholds are supplied by the EMA–MAD manager from stable-tracking statistics. We express the main writeback gates as
I
mem
long
=
𝕀
⁡
(
P
t
>
τ
P
long
∧
S
t
>
ρ
long
)
,
I_{\mathrm{mem}}^{\mathrm{long}}=\mathbb{I}\big(P_{t}>\tau_{P}^{\mathrm{long}}\;\wedge\;S_{t}>\rho_{\mathrm{long}}\big),
(5)
I
mem
short
=
𝕀
⁡
(
P
t
>
τ
P
short
∧
H
t
<
τ
H
)
,
I_{\mathrm{mem}}^{\mathrm{short}}=\mathbb{I}\big(P_{t}>\tau_{P}^{\mathrm{short}}\;\wedge\;H_{t}<\tau_{H}\big),
(6)
where
I
mem
long
I_{\mathrm{mem}}^{\mathrm{long}}
writes the rendered pose mask
ℛ
t
\mathcal{R}_{t}
into long-term memory, while
I
mem
short
I_{\mathrm{mem}}^{\mathrm{short}}
allows the propagated mask
ℳ
t
\mathcal{M}_{t}
to update short-term memory. The online template bank is updated only under a separate geometric-quality gate,
I
bank
=
𝕀
⁡
(
P
t
>
τ
P
bank
∧
S
t
>
ρ
bank
)
,
I_{\mathrm{bank}}=\mathbb{I}\big(P_{t}>\tau_{P}^{\mathrm{bank}}\;\wedge\;S_{t}>\rho_{\mathrm{bank}}\big),
(7)
so that newly added anchors are both visually plausible and pose-consistent. This geometry-filtered writeback serves as a closed-loop gate: pose verifies the mask before the mask is stored, which suppresses drift accumulation in the 2D observation module.
III-B
State-Aware Recovery
The recovery module is activated only when the tracker enters an unreliable state. It first uses explicit loss and stagnation tests to decide when local refinement should stop, then retrieves coarse pose hypotheses from complementary offline and online template banks, and finally accepts a recovered pose only after geometric validation against the current 2D observation.
State logic
The controller switches between local refinement and retrieval-based recovery according to explicit loss and stagnation tests. During normal tracking, local pose refinement remains active only if the rendered-mask precision stays above an adaptive floor and the propagated-mask area remains sufficiently large. We declare the target lost via
I
lost
=
𝕀
⁡
(
P
t
<
τ
P
floor
∨
|
ℳ
t
|
<
a
lost
)
,
I_{\mathrm{lost}}=\mathbb{I}\big(P_{t}<\tau_{P}^{\mathrm{floor}}\;\vee\;|\mathcal{M}_{t}|<a_{\mathrm{lost}}\big),
(8)
where
τ
P
floor
\tau_{P}^{\mathrm{floor}}
is the precision-floor threshold obtained from the same EMA–MAD manager used in closed-loop tracking, and
a
lost
a_{\mathrm{lost}}
denotes the minimum propagated-mask area required to keep local tracking active.
To prevent the tracker from remaining trapped in poor local minima without complete loss, we explicitly monitor short-term pose stagnation. Given the estimated pose
T
t
=
[
R
t
∣
𝐭
t
]
T_{t}=[R_{t}\mid\mathbf{t}_{t}]
and a temporal window
W
stag
W_{\mathrm{stag}}
, we compute the relative rotation angle
Δ
​
θ
t
=
∠
⁡
(
R
t
,
R
t
−
W
stag
)
\Delta\theta_{t}=\angle(R_{t},R_{t-W_{\mathrm{stag}}})
and translation magnitude
Δ
​
d
t
=
‖
𝐭
t
−
𝐭
t
−
W
stag
‖
2
\Delta d_{t}=\|\mathbf{t}_{t}-\mathbf{t}_{t-W_{\mathrm{stag}}}\|_{2}
. Stagnation is identified via
I
stag
=
𝕀
⁡
(
max
⁡
(
Δ
​
θ
t
θ
th
,
Δ
​
d
t
d
th
)
<
1
∧
P
t
<
τ
P
stag
)
,
I_{\mathrm{stag}}=\mathbb{I}\big(\max\!\left(\frac{\Delta\theta_{t}}{\theta_{\mathrm{th}}},\frac{\Delta d_{t}}{d_{\mathrm{th}}}\right)<1\;\wedge\;P_{t}<\tau_{P}^{\mathrm{stag}}\big),
(9)
where
θ
th
\theta_{\mathrm{th}}
and
d
th
d_{\mathrm{th}}
are fixed kinematic thresholds, and
τ
P
stag
\tau_{P}^{\mathrm{stag}}
is the precision-stagnation threshold obtained from the same EMA–MAD manager. This criterion captures frames in which the pose changes little over time despite persistently low agreement, a characteristic signature of local optimizer stagnation. When
I
lost
∨
I
stag
=
1
I_{\mathrm{lost}}\vee I_{\mathrm{stag}}=1
, local refinement is disabled and retrieval-based recovery is invoked.
Dual-bank feature retrieval
To support robust re-initialization under severe occlusion, we propose a dual-bank formulation consisting of two distinct pose-feature components. An extensive offline bank
ℬ
off
\mathcal{B}_{\mathrm{off}}
maintains rendered templates to provide broad viewpoint coverage without introducing onboard computational overhead. Concurrently, a lightweight online bank
ℬ
on
\mathcal{B}_{\mathrm{on}}
dynamically incorporates real observation anchors during high-quality tracking to bridge the domain gap.
ℬ
m
=
{
(
𝐟
i
m
,
T
i
m
)
}
i
=
1
N
m
,
m
∈
{
off
,
on
}
.
\mathcal{B}_{m}=\left\{(\mathbf{f}_{i}^{m},T_{i}^{m})\right\}_{i=1}^{N_{m}},\quad m\in\{\mathrm{off},\mathrm{on}\}.
(10)
During recovery, the masked observation of the current frame is passed through DINOv2
[
23
]
to extract an
L
2
L_{2}
-normalized global CLS token,
𝐟
t
=
Φ
CLS
​
(
I
t
⊙
ℳ
t
)
\mathbf{f}_{t}=\Phi_{\mathrm{CLS}}(I_{t}\odot\mathcal{M}_{t})
. We independently retrieve the top-
K
ret
K_{\mathrm{ret}}
candidates from the offline and online banks. Each bank is evaluated with its own EMA–MAD validation threshold, preventing dominance of online scores while preserving fallback hypotheses from the synthetic bank. For each bank
m
∈
{
off
,
on
}
m\in\{\mathrm{off},\mathrm{on}\}
, we define the candidate index set as
𝒞
t
m
=
TopK
⁡
(
{
cos
⁡
(
𝐟
t
,
𝐟
i
m
)
}
i
=
1
N
m
,
K
ret
)
,
m
∈
{
off
,
on
}
,
\mathcal{C}_{t}^{m}=\mathrm{TopK}(\{\cos(\mathbf{f}_{t},\mathbf{f}_{i}^{m})\}_{i=1}^{N_{m}},K_{\mathrm{ret}}),\qquad m\in\{\mathrm{off},\mathrm{on}\},
(11)
where
cos
⁡
(
𝐟
t
,
𝐟
i
m
)
\cos(\mathbf{f}_{t},\mathbf{f}_{i}^{m})
denotes the cosine similarity between
L
2
L_{2}
-normalized descriptors, and
TopK
⁡
(
{
cos
⁡
(
𝐟
t
,
𝐟
i
m
)
}
,
K
ret
)
\mathrm{TopK}(\{\cos(\mathbf{f}_{t},\mathbf{f}_{i}^{m})\},K_{\mathrm{ret}})
returns the indices of the
K
ret
K_{\mathrm{ret}}
highest-scoring templates in bank
m
m
. The global CLS-token descriptor narrows the coarse orientation hypotheses without the computational overhead of explicit dense correspondence search.
Candidate solve and acceptance
Offline templates are rendered in a canonical centered configuration. Their retrieved poses, together with observation-derived online anchors, are passed to FoundationPose’s standard RoIGrid-based refinement, which re-establishes the current-frame pose from the RGB–D observation and mask. Each retrieved pose
T
i
T_{i}
then defines a candidate initialization
T
~
t
,
i
=
T
i
,
i
∈
𝒞
t
off
∪
𝒞
t
on
,
\tilde{T}_{t,i}=T_{i},\qquad i\in\mathcal{C}_{t}^{\mathrm{off}}\cup\mathcal{C}_{t}^{\mathrm{on}},
(12)
where
T
i
T_{i}
is the retrieved offline or online pose. These candidates are refined once and scored by the frozen FoundationPose refiner and ranker
[
31
]
. Let
T
t
⋆
T_{t}^{\star}
denote the refined hypothesis with the highest FoundationPose ranker score, and define its rendered-mask precision as
P
t
⋆
P_{t}^{\star}
. We accept recovery via
I
acc
=
𝕀
⁡
(
P
t
⋆
>
τ
P
track
)
,
I_{\mathrm{acc}}=\mathbb{I}\big(P_{t}^{\star}>\tau_{P}^{\mathrm{track}}\big),
(13)
where
P
t
⋆
=
|
ℳ
t
∩
ℛ
⁡
(
T
t
⋆
)
|
|
ℳ
t
|
P_{t}^{\star}=\frac{|\mathcal{M}_{t}\cap\mathcal{R}(T_{t}^{\star})|}{|\mathcal{M}_{t}|}
denotes the rendered-mask precision of the refined hypothesis against the current observation, and
τ
P
track
\tau_{P}^{\mathrm{track}}
is obtained from the same EMA–MAD manager used in closed-loop tracking. Otherwise, the tracker remains in the lost state. If retrieval provides no acceptable candidate, the implementation falls back to a spherical pose search.
