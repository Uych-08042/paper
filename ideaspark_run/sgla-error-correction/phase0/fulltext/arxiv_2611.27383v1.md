# PanoUAV-Track: Full-Spherical UAV Visual Tracking in the Wild

paper_id: arxiv:2611.27383v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Visual object tracking from unmanned aerial vehicles
(UAVs) has witnessed substantial progress in recent
years, driven by advances in tracking algorithms
and aerial tracking benchmarks
[
25
,
40
,
17
,
32
,
35
,
1
,
29
]
.
However, existing benchmarks and tracking methods
predominantly rely on perspective cameras with
limited fields of view
[
17
,
16
,
15
,
40
]
.
Under such observations, targets can easily disappear
from the image due to UAV motion or changes in viewing
direction, even when they remain within the surrounding
environment (
Figure
1
(a)).
This limitation raises a fundamental question:
can visual trackers developed for perspective
observations effectively generalize to omnidirectional
UAV tracking?
Figure 1
:
Observation settings and projection challenges.
(a–c) Perspective UAV, ground-level panoramic, and
full-spherical UAV tracking.
(d) Spherical continuity versus ERP discontinuity.
(e.1–e.3) Projection distortion, position jumps, and seam splitting.
Omnidirectional cameras offer a promising solution
by capturing the surrounding environment across
a complete spherical field of view.
Existing panoramic benchmarks, such as
360VOT
[
10
]
,
360VOTS
[
33
]
, and
PanoVOS
[
37
]
,
have advanced object tracking and segmentation
under omnidirectional observations.
However, these benchmarks primarily focus on
general panoramic scenarios rather than
dynamic observations from aerial platforms
(
Figure
1
(b)).
Unlike ground-level panoramic tracking,
UAV-mounted omnidirectional cameras experience
continuously changing aerial viewpoints,
where targets may appear at arbitrary azimuths
and elevations (
Figure
1
(c)).
We refer to this challenging setting as
full-spherical UAV object tracking
.
Beyond extending the field of view,
full-spherical observation introduces
fundamentally different tracking challenges.
Omnidirectional videos are typically represented
using equirectangular projection (ERP),
which maps spherical observations onto
a rectangular image plane.
However, this representation does not preserve
the geometric properties of the sphere.
As illustrated in
Figure
1
(d, e.1–e.3),
target appearance varies with latitude under ERP,
while seam-crossing targets may appear on
opposite sides of the image.
Consequently, a target that moves continuously
on the sphere may exhibit substantial
appearance deformation or abrupt displacement
in the projected image.
These effects challenge conventional tracking
assumptions and raise concerns about the
generalization of perspective-based trackers
to full-spherical observations.
To systematically investigate these challenges,
we introduce
PanoUAV-Track
,
a large-scale benchmark for full-spherical
UAV visual tracking.
The benchmark comprises
1,895 sequences, 507,961 frames,
and 2,872 annotated objects
,
covering 951 daytime, 606 nighttime,
and 338 simulated sequences.
It provides diverse aerial viewpoints,
target trajectories, and observation conditions,
together with visual and language-based
target specifications.
Based on this benchmark, we investigate
three fundamental research questions:
(RQ1)
How well do perspective trackers generalize
to full-spherical UAV observations?
(RQ2)
Does the generalization gap persist across
different observation domains?
(RQ3)
How does spherical projection geometry
affect tracking performance?
Our comprehensive evaluations reveal
a substantial perspective-to-spherical
generalization gap, with tracking performance
particularly affected by latitude-dependent
distortion and ERP seam discontinuities.
Motivated by these findings, we further propose
PanoUAV-Tracker (PUTrack)
,
a geometry-aware tracking framework
specifically designed for full-spherical
UAV observations.
PUTrack combines template-guided target
localization with geometry-aware search
construction.
Its Geometry-Aware Search Adapter
(
GASA
) incorporates
Latitude-Adaptive Patch Sampling (
LAPS
)
to compensate for latitude-dependent distortion
and Seam-Aware Search Cropping (
SASC
)
to preserve spatial continuity across
panoramic boundaries.
Thus, PUTrack maintains coherent target localization
in ERP coordinates.
Our main contributions are summarized as follows:
•
Full-spherical UAV tracking.
We investigate visual tracking using UAV-mounted
omnidirectional cameras, extending aerial tracking
to full-spherical observations.
•
PanoUAV-Track benchmark and analysis.
PanoUAV-Track supports visual and language-based tracking.
Extensive evaluations reveal the limitations
of perspective trackers under full-spherical observations.
•
PanoUAV-Tracker (PUTrack).
A geometry-aware tracking framework is developed
with latitude-adaptive search and periodic seam-aware
sampling.

## Method

3.1
Problem Formulation
To maintain compatibility with conventional visual object tracking,
we formulate omnidirectional UAV tracking in the equirectangular
projection (ERP) image.
Let
𝒱
=
{
I
t
}
t
=
1
T
\mathcal{V}=\{I_{t}\}_{t=1}^{T}
denote an omnidirectional UAV
video sequence consisting of
T
T
ERP frames.
Unlike conventional perspective tracking, which operates on a locally
continuous image plane, ERP maps the spherical viewing domain
𝕊
2
\mathbb{S}^{2}
onto a rectangular image, introducing horizontal
periodicity and projection distortions.
For a pixel location
(
u
,
v
)
(u,v)
in an ERP frame of width
W
W
and
height
H
H
, the corresponding spherical longitude and latitude
are defined as
λ
=
2
​
π
​
u
W
−
π
,
ϕ
=
π
2
−
π
​
v
H
\lambda=\frac{2\pi u}{W}-\pi,\phi=\frac{\pi}{2}-\frac{\pi v}{H}
.
At each time step
t
t
, the target is represented by an axis-aligned
bounding box
B
t
=
(
x
t
,
y
t
,
w
t
,
h
t
)
B_{t}=(x_{t},y_{t},w_{t},h_{t})
, where
(
x
t
,
y
t
)
(x_{t},y_{t})
denotes
the top-left corner and
(
w
t
,
h
t
)
(w_{t},h_{t})
specifies its width and height.
The bounding-box center is further projected onto the sphere
to obtain its corresponding spherical coordinates
(
λ
t
,
ϕ
t
)
(\lambda_{t},\phi_{t})
.
3.2
The PanoUAV-Track Benchmark
Data Collection and Processing.
As illustrated in
Figure
2
,
the construction of PanoUAV-Track follows a three-stage
pipeline. We collect approximately 40 hours of real-world
8K omnidirectional videos using UAV-mounted panoramic
cameras, supplemented with simulated aerial sequences.
All videos are processed and converted
into
360
∘
×
180
∘
360^{\circ}\times 180^{\circ}
equirectangular projection
(ERP) format. The resulting recordings are further
segmented into tracking clips based on scene continuity
and target visibility.
Trajectory Annotation and Quality Control.
We adopt a semi-automatic annotation pipeline combining
manual initialization, automatic tracking, and human
verification. For each sequence, annotators first select
the target and manually specify its initial bounding box.
An existing tracker then propagates the target state
across subsequent frames, followed by a filtering step
to refine the initial trajectory. To ensure annotation
quality, all generated trajectories undergo frame-level
manual inspection and correction, particularly addressing
inaccurate bounding-box sizes and missing annotations. Additional attention is paid to
projection distortions and targets crossing the ERP seam.
Automatic tracking serves only as an annotation aid,
while the final ground-truth trajectories are determined
through human verification and correction.
Referring Expression Annotation.
To support language-guided tracking, we further associate
each target trajectory with a natural-language referring
expression. Candidate descriptions are first generated
with the assistance of Qwen3
[
38
]
based on
the target and its surrounding visual context.
These descriptions are subsequently reviewed and
manually corrected at the sequence level to ensure
target specificity and reduce ambiguity.
The resulting benchmark provides aligned ERP video frames,
frame-level bounding-box annotations, and language prompts.
The same ground-truth trajectories are shared
across visual-prompt, language-prompt, and joint
visual–language tracking protocols, enabling consistent
evaluation under different target-specification settings.
Figure 4
:
Overview of the proposed PanoUAV-Tracker.
Left:
The overall framework enables geometry-aware
visual tracking in omnidirectional UAV imagery.
Right:
LAPS compensates for latitude-dependent ERP
distortion, while SASC preserves spatial continuity.
3.3
Dataset Overview and Comparison
Table
1
compares PanoUAV-Track
with representative visual tracking benchmarks.
Existing UAV tracking datasets primarily rely on
perspective observations, while panoramic tracking
benchmarks mainly focus on general omnidirectional
scenarios. In contrast, PanoUAV-Track combines
UAV-mounted full-spherical observations with both
visual and language-based target specifications.
The benchmark contains 1,895 sequences, 507,961 frames,
and 2,872 annotated objects across real-world daytime,
nighttime, and simulated environments, exceeding the
existing panoramic benchmarks in the table in both
sequence and frame counts.
Figure
3
presents the statistical
characteristics of PanoUAV-Track.
The dataset covers diverse target categories and
trajectory durations across different domains.
The spherical observation and motion distributions
demonstrate diverse viewing directions and target
displacements, while the latitude-dependent variation
in bounding-box area reflects the geometric distortions
introduced by ERP projection.
Furthermore, the presence of seam-crossing trajectories,
particularly in simulated environments, highlights the
challenges of horizontal periodicity in omnidirectional
tracking. These characteristics motivate seam-aware
evaluation, as illustrated by the circular IoU comparison
in
Figure
3
.
3.4
Evaluation Protocol
We adopt
Success AUC
and
Normalized Precision
(
P
Norm
P_{\mathrm{Norm}}
) for image-space tracking evaluation,
following the standard evaluation procedures used in
classic visual object tracking.
Specifically, Success AUC is computed using
circular IoU
, as illustrated in
Figure
3
(right),
which accounts for the horizontal periodicity of ERP images
and properly handles bounding boxes crossing the projection seam.
To further evaluate tracking performance in the spherical
domain, we additionally report
Angular Precision
(
P
Ang
P_{\mathrm{Ang}}
).
The predicted and ground-truth target centers are mapped
from ERP coordinates onto the unit sphere.
Given spherical coordinates
(
λ
,
ϕ
)
(\lambda,\phi)
, the
corresponding unit vector is defined as
𝐬
⁡
(
λ
,
ϕ
)
=
[
cos
⁡
ϕ
​
cos
⁡
λ
cos
⁡
ϕ
​
sin
⁡
λ
sin
⁡
ϕ
]
.
\mathbf{s}(\lambda,\phi)=\begin{bmatrix}\cos\phi\cos\lambda\\
\cos\phi\sin\lambda\\
\sin\phi\end{bmatrix}.
(1)
The angular localization error at frame
t
t
is
computed as
θ
t
=
arccos
⁡
(
clip
⁡
(
𝐬
t
p
⋅
𝐬
t
g
,
−
1
,
1
)
)
,
\theta_{t}=\arccos\left(\operatorname{clip}\left(\mathbf{s}_{t}^{p}\cdot\mathbf{s}_{t}^{g},-1,1\right)\right),
(2)
where
𝐬
t
p
\mathbf{s}_{t}^{p}
and
𝐬
t
g
\mathbf{s}_{t}^{g}
denote
the predicted and ground-truth unit vectors,
respectively.
Angular Precision is then defined as
P
Ang
=
1
N
∑
t
=
1
N
𝕀
[
θ
t
≤
τ
Ang
]
,
P_{\mathrm{Ang}}=\frac{1}{N}\sum_{t=1}^{N}\mathbb{I}\left[\theta_{t}\leq\tau_{\mathrm{Ang}}\right],
(3)
where
N
N
is the number of evaluated frames,
𝕀
⁡
[
⋅
]
\mathbb{I}[\cdot]
is the indicator function,
and
τ
Ang
=
3
∘
\tau_{\mathrm{Ang}}=3^{\circ}
is the angular
error threshold.
This metric remains continuous across the ERP seam
and directly measures spherical localization accuracy.
