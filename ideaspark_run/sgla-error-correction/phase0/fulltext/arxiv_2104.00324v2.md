# STMTrack: Template-free Visual Tracking with Space-time Memory Networks

paper_id: arxiv:2104.00324v2
tier: U
source_used: html_arxiv
warning: none

## Intro

Figure 1:
Visualized comparisons of our method with representative trackers SiamFC++
[
56
]
and DiMP-50
[
2
]
. Our method can estimate more accurate target state when targets suffer from partial occlusions and non-rigid deformations.
Visual object tracking is an essential task in computer vision with applications in various fields such as human-computer interactions
[
29
]
, video surveillance
[
54
]
, and autonomous driving
[
22
]
.
Significant efforts have been devoted to address this problem, yet there is still a great gap to the practical applications due to the challenging factors such as occlusions, fast motions, and non-rigid deformations
[
13
,
53
,
20
]
, which urge us to develop trackers with strong adaptiveness and robustness.
The goal of visual tracking is to locate an object in the subsequent frames of a video given its initial annotation in the first frame.
In recent years, with the advancements of deep learning techniques, deep trackers have dominated the tracking field, among which two methodologies are widely studied, and one popular methodology addresses object tracking as a similarity matching problem between the target template and the search frames in an embedding space offline trained.
The representative template-matching methods are siamese trackers
[
1
,
65
,
61
,
14
,
50
,
6
,
24
,
23
,
56
,
15
]
.
These methods usually do not update the template and thus are hard to adapt to appearance changes caused by occlusions, non-rigid deformations, etc.
To solve this problem, some trackers
[
2
,
11
]
are equipped with sophisticated template updating mechanisms and thus show stronger robustness than siamese trackers.
However, online template updating requires much more computational resources, which impends trackers from real-time tracking.
Furthermore, these customized updating strategies
[
16
,
58
,
65
,
25
,
59
,
7
]
introduce hyper-parameters that require tricky tuning.
Note that when tracking moving objects humans remember their identities in visual working memory to maintain temporal continuity in a constantly changing environment
[
33
]
.
This inspires us to develop a memory-based tracking model to take advantage of rich historical information of the object.
In contrast to previous works that strive to design template updating mechanisms to capture appearance variations of the object, our model predicts the state of the object from its historical information stored in the memory network, thus avoiding of using the template and updating it.
Thus we call our model a template-free method.
Furthermore, our tracker computes pixel-level similarities to locate the target, making it more robust to partial occlusions and non-rigid deformations than those using feature-map-level cross correlation.
\figref
fig:demo_at_the_first_page_fig depicts this advantage of our tracker (Refer to the section 1.1 of the supplemental material for quantitative comparisons).
The proposed method is evaluated on six benchmarks: OTB-2015, TrackingNet, LaSOT, GOT-10k, UAV123, and VOT2018 and surpasses all state-of-the-art real-time approaches while running at 37 FPS.
Notably, it achieves 80.3 success (AUC) on the challenging TrackingNet dataset, outperforming the previous best real-time method by
4.5
%
4.5\%
.
It also sets new state-of-the-art performance on the performance-saturated OTB-2015 dataset.
Summarily, the main contributions of this work are fourfold.
•
We propose a novel end-to-end memory-based tracking framework, which not only is as simple and efficient as the offline trained siamese networks, but also has strong adaptiveness ability as the sophisticated template updating strategies.
•
The proposed tracking framework deviates from the original evolving path of template-based tracking, and it could inspire more space-time-memory-based trackers to be developed in the future.
•
A novel memory mechanism based on pixel-level similarity computation is introduced for visual tracking, which enables our tracker to have stronger robustness and to generate much more accurate target bounding boxes than many previous high-performance methods that use feature-map-level cross correlation.
•
Our proposed tracker outperforms all state-of-the-art real-time approaches on OTB-2015, TrackingNet, LaSOT, and GOT-10k, while running in real-time at 37 FPS, which demonstrates the superiority of the framework.
Figure 2:
The architecture of our proposed method. The left part is the feature extraction network that consists of a memory branch (displayed in
light green
) and a query branch (displayed in
light blue
). The memory branch takes both memory frames and corresponding foreground-background label maps as inputs. “concat.” denotes the concatenation operation along the temporal dimension. The middle part is the space-time memory network that retrieves the target information from multiple memory frames for the target localization in the query frame. The right side is the head network for the foreground-background classification and the target bounding box regression of the query frame.

## Method

In this section, we will describe the proposed tracking framework in detail.
First, we will introduce an overview of the framework in
\secref
subsec:architecture.
Then, we will give an account of each module of the whole framework one by one from
\secref
subsec:feature-extraction-network to
\secref
subsec:head-network.
Last, we will present the online tracking process of the framework in
\secref
subsec:inference-phase.
3.1
Architecture
As shown in
\figref
fig:architecture, the framework can be divided into three parts, a feature extraction network, a space-time memory network, and a head network.
The feature extraction network consists of a memory branch (in
light green
) and a query branch (in
light blue
).
The memory branch takes both memory frames and corresponding foreground-background label maps (will be explained in the next section) as inputs, while the input of the query branch is only a single query frame.
In this work, the memory frames are multiple historical frames, and the query frame is the current frame in a tracking sequence.
After the feature extraction, the space-time memory network retrieves information related to the target from features of all memory frames, generating a synthetic feature map to classify the target from backgrounds and to predict the target bounding box for the query frame.
3.2
Feature Extraction Network
Here we describe the feature extraction procedures of the memory branch and the query branch, respectively.
Memory Feature Extraction.
The inputs of the memory branch are
T
T
memory frames
m
m
(each frame is
m
i
m_{i}
) and
T
T
foreground-background label maps
c
c
(each label map is
c
i
c_{i}
), where
c
c
is to ensure that the memory backbone
φ
m
\varphi^{m}
learns the consistency of the real target characteristics rather than distractors and cluttered background information.
Specifically, we label each pixel with
1
1
within the corresponding ground truth bounding box and
0
0
elsewhere for each memory frame
m
i
m_{i}
.
Then, we adopt the first convolutional layer of
φ
m
\varphi^{m}
(represented by
φ
0
m
\varphi^{m}_{0}
) and an extra convolutional layer
g
g
to map
m
m
and
c
c
to a same embedding space, respectively.
After that, we add
φ
0
m
​
(
m
)
\varphi^{m}_{0}(m)
and
g
⁡
(
c
)
g(c)
element-wise, then input the sum to the latter layers of
φ
m
\varphi^{m}
to generate
T
T
memory feature maps (denoted as
f
m
f^{m}
, each memory feature map is
f
i
m
f^{m}_{i}
).
The feature dimensionality of
f
m
f^{m}
is then reduced to 512 by a non-linear convolutional layer (denoted as
h
m
h^{m}
):
f
i
m
=
h
m
​
(
φ
γ
m
​
(
φ
0
m
​
(
m
i
)
⊕
g
⁡
(
c
i
)
)
)
\begin{split}f^{m}_{i}=h^{m}(\varphi^{m}_{\gamma}(\varphi^{m}_{0}(m_{i})\oplus g(c_{i})))\end{split}
(1)
where
f
i
m
∈
ℝ
C
×
H
×
W
f^{m}_{i}\in\mathbb{R}^{C\times H\times W}
,
φ
γ
m
\varphi^{m}_{\gamma}
represents all layers of
φ
m
\varphi^{m}
except the first layer, and “
⊕
\oplus
” is element-wise addition.
Query Feature Extraction.
Different from the memory branch, the query branch takes a query frame
q
q
as input and produces a feature map
φ
q
​
(
q
)
\varphi^{q}(q)
.
Similar to the memory branch, the feature dimensionality of
φ
q
​
(
q
)
\varphi^{q}(q)
is also reduced to 512 by a non-linear convolutional layer (denoted as
h
q
h^{q}
):
f
q
=
h
q
​
(
φ
q
​
(
q
)
)
\begin{split}f^{q}=h^{q}(\varphi^{q}(q))\end{split}
(2)
where
f
q
∈
ℝ
C
×
H
×
W
f^{q}\in\mathbb{R}^{C\times H\times W}
.
Note that the two backbones
φ
m
\varphi^{m}
and
φ
q
\varphi^{q}
share the same network architecture but have different parameters.
An ablation study on whether sharing one backbone can be seen in
\secref
subsec:ablation-study.
3.3
Space-time Memory Network
As illustrated in
\figref
fig:memory_reader_fig, we first compute the similarities between every pixel of
f
m
f^{m}
and every pixel of
f
q
f^{q}
to obtain a similarity matrix
w
∈
ℝ
T
​
H
​
W
×
H
​
W
w\in\mathbb{R}^{THW\times HW}
.
Inspired by
[
51
]
, we expect the similarity computation to apply the gaussian function.
Thus, we normalize
w
w
with a
softmax
function.
Taking one element
w
i
​
j
w_{ij}
for example, we can formally denote
w
i
​
j
w_{ij}
as:
w
i
​
j
=
exp
[
(
f
m
i
⋅
⊙
f
q
⋅
j
)
/
s
]
∑
∀
k
exp
[
(
f
m
k
⋅
⊙
f
q
⋅
j
)
/
s
]
\begin{split}w_{ij}=\frac{\exp\left[\left(f^{m}_{i\cdot}\odot f^{q}_{\cdot j}\right)/s\right]}{\sum\limits_{\forall k}\exp\left[\left(f^{m}_{k\cdot}\odot f^{q}_{\cdot j}\right)/s\right]}\end{split}
(3)
where
i
i
is the index of each pixel on
f
m
∈
ℝ
T
​
H
​
W
×
C
f^{m}\in\mathbb{R}^{THW\times C}
,
j
j
is the index of each pixel on
f
q
∈
ℝ
C
×
H
​
W
f^{q}\in\mathbb{R}^{C\times HW}
, and the binary operator
⊙
\odot
denotes vector dot-product.
Here
s
s
is a scaling factor to prevent the
exp
function from overflowing numerically.
Following
[
45
]
, we set
s
s
to
C
\sqrt{C}
, where
C
C
is the feature dimensionality of
f
m
f^{m}
.
Then, treating
w
w
as a soft weight map, we multiply
f
m
f^{m}
by
w
w
.
Because
f
m
f^{m}
stores all historical memory information related to the target, according to the needs of the query frame itself, the target information stored in
f
m
f^{m}
is adaptively retrieved.
Obviously, the readout information is a feature map as the same size as
f
q
f^{q}
.
Therefore, we concatenate the readout information and the query feature map
f
q
f^{q}
along the channel dimension to generate the final synthetic feature map
y
y
.
Formally, for the
i
i
-th element of
y
y
, the space-time memory read operation can be denoted as:
y
i
=
concat
​
(
f
i
q
,
(
f
m
)
i
T
⊗
w
)
\begin{split}y_{i}=\text{concat}\left(f^{q}_{i},(f^{m})^{T}_{i}\otimes w\right)\end{split}
(4)
where
(
f
m
)
T
∈
ℝ
C
×
T
​
H
​
W
(f^{m})^{T}\in\mathbb{R}^{C\times THW}
is the transpose of
f
m
f^{m}
, and the
𝚌𝚘𝚗𝚌𝚊𝚝
⁡
(
⋅
,
⋅
)
\verb!concat!(\cdot,\cdot)
function represents the concatenation operation.
At a first glance, the working mechanism of the memory read operation is similar to the non-local self-attention
[
51
]
.
A representative example of deploying the non-local self-attention
[
51
]
in visual tracking is AlphaRefine
[
57
]
, the winner of the real-time tracking challenge VOT-RT2020
[
19
]
, that uses a non-local block to augment the response map generated by a pixel-wise correlation since the longer-range dependencies can produce more precise target boundary decision information.
Differently, the purpose of designing the space-time memory reader in our proposed framework, however, is to retrieve the target information from multiple memory frames by taking the similarity matrix as soft weights, instead of computing the non-local self-attention for each pixel pair in a feature map.
Particularly, different from STMVOS
[
34
]
and GraghMemVOS
[
37
]
in video object segmentation, our method does not divide the features extracted by
φ
m
\varphi^{m}
and
φ
q
\varphi^{q}
into keys and values, but directly uses
f
m
f^{m}
and
f
q
f^{q}
to locate the target. The motivation is that,
f
m
f^{m}
itself happens to provide adequate target information to find the exposed parts of the target when it suffers from partial occlusions in the query frame.
This difference makes the space-time memory network more suitable for the single object tracking task.
Figure 3:
The space-time memory reader. Here
f
m
∈
ℝ
T
×
C
×
H
×
W
f^{m}\in\mathbb{R}^{T\times C\times H\times W}
and
f
q
∈
ℝ
C
×
H
×
W
f^{q}\in\mathbb{R}^{C\times H\times W}
, where
T
T
is the number of memory frames,
C
C
,
H
H
and
W
W
represent the feature dimensionality, the height, and the width of the feature map, respectively. For the convenience of matrix multiplication in math, we reshape
f
m
f^{m}
from
T
×
C
×
H
×
W
T\times C\times H\times W
to
T
​
H
​
W
×
C
THW\times C
, and reshape
f
q
f^{q}
from
C
×
H
×
W
C\times H\times W
to
C
×
H
​
W
C\times HW
, thus here
T
​
H
​
W
=
T
×
H
×
W
THW=T\times H\times W
and
H
​
W
=
H
×
W
HW=H\times W
. the operator “
⊗
\otimes
” denotes matrix multiplication, and “concat.” denotes the concatenation operation along the channel dimension.
3.4
Head Network
Inspired by the phenomenon that the one-stage anchor-free detector
[
44
]
has achieved better performance and has fewer parameters than the one-stage anchor-based method
[
27
]
in object detection, we design an anchor-free head network that contains a classification branch to classify the target from backgrounds and an anchor-free regression branch to directly estimate the target bounding box.
To be specific, first, we encode
y
y
with a lightweight classification convolutional network
ω
c
​
l
​
s
\omega^{cls}
to integrate
f
q
f^{q}
and the retrieved information from
f
m
f^{m}
to adapt to the classification task.
Then, a linear convolutional layer with
1
×
1
1\times 1
kernel is used to reduce the dimensionality of the output of
ω
c
​
l
​
s
\omega^{cls}
to 1, producing the final classification response map
R
c
​
l
​
s
∈
ℝ
1
×
H
×
W
R^{cls}\in\mathbb{R}^{1\times H\times W}
.
Moreover, we observe that the positive samples near the target boundary tend to predict low-quality target bounding boxes.
Therefore, a sub-branch is forked after
ω
c
​
l
​
s
\omega^{cls}
to generate a center-ness response map
R
c
​
t
​
r
∈
ℝ
1
×
H
×
W
R^{ctr}\in\mathbb{R}^{1\times H\times W}
, as illustrated in the right part of
\figref
fig:architecture.
During inference,
R
c
​
l
​
s
R^{cls}
is multiplied by
R
c
​
t
​
r
R^{ctr}
to suppress the classification confidence scores of pixels away from the target center.
In the regression branch, we pass
y
y
to another lightweight regression convolutional network
ω
r
​
e
​
g
\omega^{reg}
and then reduce the dimensionality of the outputted features to 4 to generate a regression response map
R
r
​
e
​
g
∈
ℝ
4
×
H
×
W
R^{reg}\in\mathbb{R}^{4\times H\times W}
for the target bounding box estimation.
We recommend readers to refer to
[
56
]
for more details about the encodings and the training objectives of
R
c
​
l
​
s
R^{cls}
,
R
c
​
t
​
r
R^{ctr}
, and
R
r
​
e
​
g
R^{reg}
.
3.5
Inference Phase
Our space-time memory network is flexible so that the number of used memory frames (
\ie
the memory size) during inference is independent of the number of memory frames during training (See
\secref
subsec:ablation-study for the impact of different number of memory frames on performance in the two phases).
In this work, for the current frame
F
t
F_{t}
, we select
N
N
memory frames from all historical frames (
\ie
frame
F
1
F_{1}
to frame
F
t
−
1
F_{t-1}
) as memory frames for rich appearance information and strong generalization ability.
From the perspective of existing works
[
46
,
37
]
, experiences, and intuitions, target information from the first frame and the previous frame plays an important role for the target localization in the current frame.
Specifically, the target from the first frame provides the most reliable information, while the tracked target from the previous frame has the most similar appearance to the target in the current frame.
Therefore, for the current frame
F
t
F_{t}
, the memory frames hold the first frame
F
1
F_{1}
, the previous frame
F
t
−
1
F_{t-1}
and other
N
−
2
N-2
frames
F
τ
1
,
F
τ
2
,
⋯
,
F
τ
(
N
−
2
)
F_{\tau_{1}},F_{\tau_{2}},\cdots,F_{\tau_{\left({N-2}\right)}}
sampled following the methodology: splitting all historical frames into
N
−
2
N-2
segments, and choosing one representative frame from each segment for the best balance between the target domain adaptation, underfitting, and the time cost.
Formally, the sampling method can de described as:
τ
i
=
⌊
⌊
t
−
1
N
−
2
⌋
×
(
i
+
Δ
i
)
⌋
\begin{split}\tau_{i}=\left\lfloor\left\lfloor\frac{t-1}{N-2}\right\rfloor\times\left(i+\Delta_{i}\right)\right\rfloor\end{split}
(5)
Here,
i
∈
{
1
,
2
,
⋯
,
N
−
2
}
i\in\{1,2,\cdots,N-2\}
, and
Δ
i
∈
[
0
,
1
)
\Delta_{i}\in[0,1)
is the offset of the representative frame in the
i
i
-th segment.
For the first
N
N
frames, we set all historical frames (
\ie
F
1
,
F
2
,
⋯
,
F
N
−
1
F_{1},F_{2},\cdots,F_{N-1}
) as memory frames.
In our experiments,
N
N
is set to
6
6
, and we simply set
{
Δ
i
=
1
2
|
1
≤
i
≤
N
−
2
}
\left\{\Delta_{i}=\frac{1}{2}|1\leq i\leq N-2\right\}
.
For each frame in the whole tracking process, after obtaining
R
c
​
l
​
s
R^{cls}
,
R
c
​
t
​
r
R^{ctr}
, and
R
r
​
e
​
g
R^{reg}
, the postprocessing is the same as
[
56
]
.
