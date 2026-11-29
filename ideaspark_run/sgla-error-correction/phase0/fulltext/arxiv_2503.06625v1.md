# Similarity-Guided Layer-Adaptive Vision Transformer for UAV Tracking

paper_id: arxiv:2503.06625v1
tier: U
source_used: html_arxiv
warning: none

## Intro

Figure 1
:
Comparison of SGLATrack against other UAV trackers on UAV123. Our SGLATrack demonstrates state-of-the-art performance with an AUC score of 66.9%, while running efficiently at nearly 225 FPS on GPU and approximately 75 FPS on CPU.
Unmanned Aerial Vehicle (UAV) tracking is an essential branch of visual object tracking (VOT), which can be used for various applications such as visual surveillance
[
40
]
, path planning
[
42
]
and border security
[
60
]
. However, compared to generic object tracking, UAV tracking typically faces greater challenges due to its unique aerial perspective. More importantly, the limited power and computing resources of UAVs impose strict demands on efficiency. Therefore, an excellent UAV tracker must maintain both high tracking precision and efficiency.
Owing to the high efficiency derived from the operations in the Fourier domain, discriminative correlation filter (DCF)-based methods are widely used for UAV Tracking. Despite the efficiency, they hardly achieve favorable tracking robustness using hand-crafted feature extractors
[
27
,
16
,
13
]
. Siamese network (SN)-based trackers can learn robust target representations using deep features, but their reliance on early convolutional neural networks (CNNs) leaves considerable potential for precision improvement
[
2
,
69
,
34
]
. In recent years, vision transformer (ViT)-based trackers have become increasingly popular
[
8
,
61
,
12
,
63
]
. Notable examples are Mixformer
[
12
]
and OSTrack
[
63
]
, which drive the shift of tracking models towards highly parallel one-stream architectures. Nonetheless, they are still too cumbersome to be directly deployed for real-time UAV tracking. To improve the efficiency, Aba-ViTrack
[
37
]
introduces an adaptive and background-aware token halting approach into tiny ViTs. Also based on tiny ViTs, AVTrack
[
39
]
proposes a more structured approach that dynamically enables or disables ViT layers according to input complexity, further improving efficiency by avoiding extra unstructured access operations. However, such an approach requires attaching classifiers to most ViT layers to decide whether each layer should be activated, which is time-consuming and redundant. Moreover, although their works demonstrate the potential of tiny ViTs in UAV tracking tasks, a surprising finding is that the layer redundancy in lightweight ViT-based trackers remains unexplored.
In this paper, we make the first attempt to study the layer redundancy within lightweight ViT-based trackers, with the goal of providing more advanced guidelines for accelerating ViT-based UAV tracking. Our intuition is based on the saturation observation
[
24
,
51
]
, which indicates the hidden states of transformers reach saturation as they progress into deeper layers. For visual tracking tasks, we demonstrate that a similar saturation conclusion is also applicable. Specifically, we provide a set of empirical experiments to study the layer redundancy of tiny ViTs, including layer-by-layer cosine similarity analysis and a check of the performance impact when stopping inference at a specific layer. These studies show that the encoded search features undergo significant changes in shallow layers, but will reach a saturation state at a certain layer. Once such a saturated layer is reached, the features exhibit relatively small changes when passing subsequent layers, and the impact of these subsequent layers on the final predicted results also decreases. Therefore, some subsequent layers can be disabled without causing significant performance degradation. To this end, we propose a similarity-guided layer adaptation approach, which disables a large number of these layers and selectively retains only a single representative layer among them, aiming to achieve a better accuracy-speed trade-off. Our approach is implemented with a selection module, which is a simple multi-layer perceptron (MLP). It takes partial features at the saturated layer as input, and outputs the probabilities of each subsequent layer being selected. Considering that each layer learns different representations and that different tracking scenarios require different representations, we introduce a layer-wise similarity loss to optimize the selection of this module, allowing the model to dynamically maximize its focus on the target in situations where a large number of layers are disabled. By incorporating this approach
into existing ViTs, we tailor a family of efficient trackers, namely SGLATrack, to meet the real-time demands of UAV Tracking. Extensive experiments on six popular datasets demonstrate that SGLATrack achieves a better accuracy-speed trade-off. Notably, as illustrated in
Fig.
1
, SGLATrack achieves remarkable performance of 66.9% AUC while maintaining an impressive tracking speed of 225 frames per second (FPS) on UAV123. Our main contribution can be summarized as follows:
•
We conduct a thorough analysis of layer redundancy in lightweight ViT-based trackers by examining layer-by-layer feature changes and result variations. Our analysis is meticulous and provides valuable insights.
•
We propose a similarity-guided layer adaptation approach to optimize redundant ViT layers. This approach can be seamlessly integrated into existing ViTs, and achieve a better accuracy-speed trade-off.
•
We develop SGLATrack, a family of efficient trackers based on different optimized ViTs for real-time UAV tracking. SGLATrack achieves state-of-the-art performance on six challenging benchmarks, while setting a new record of tracking speed.

## Method

In this section, we first revisit the typical ViT-based one-stream tracking framework and present a detailed analysis of layer redundancy within this framework. Then, we illustrate how our similarity-guided layer adaptation optimizes redundant layers. Finally, we introduce the proposed family of efficient trackers, i.e., SGLATrack.
3.1
Layer Redundancy
To facilitate understanding of the redundancy within ViT layers based on the saturation observation, we first offer a review of ViT-based tracking frameworks. Given a template image
𝒁
∈
ℝ
3
×
H
z
×
W
z
\bm{Z}\in\mathbb{R}^{3\times H_{z}\times W_{z}}
and a search image
𝑺
∈
ℝ
3
×
H
s
×
W
s
\bm{S}\in\mathbb{R}^{3\times H_{s}\times W_{s}}
,
they are first split and tokenized into a template token sequence
𝑿
z
∈
ℝ
N
z
×
D
\bm{X}_{z}\in\mathbb{R}^{N_{z}\times D}
and a search token sequence
𝑿
s
∈
ℝ
N
s
×
D
\bm{X}_{s}\in\mathbb{R}^{N_{s}\times D}
via a patch embedding layer
ℰ
\mathcal{E}
. This process then results in a token sequence
𝑿
\bm{X}
consisting of
𝑿
z
\bm{X}_{z}
and
𝑿
s
\bm{X}_{s}
, formulated as:
𝑿
=
[
𝑿
z
,
𝑿
s
]
=
ℰ
⁡
(
𝒁
,
𝑺
)
∈
ℝ
N
×
D
,
\bm{X}=[\bm{X}_{z},\bm{X}_{s}]=\mathcal{E}(\bm{Z},\bm{S})\in\mathbb{R}^{N\times D},
(1)
where
D
D
denotes the embedding dimension,
[
⋅
]
[\cdot]
represents the concatenation operation,
N
N
is the total number of tokens and
N
=
N
z
+
N
s
N=N_{z}+N_{s}
. Let
𝒯
i
\mathcal{T}^{i}
denote the
i
i
-th ViT layer, the sequence are transformed via
𝑿
i
=
𝒯
i
​
(
𝑿
i
−
1
)
\bm{X}^{i}=\mathcal{T}^{i}(\bm{X}^{i-1})
. Then, the operation process of standard ViTs with
l
l
layers can be written as:
𝑿
l
=
𝒯
l
∘
𝒯
l
−
1
​
⋯
∘
𝒯
1
∘
ℰ
⁡
(
𝒁
,
𝑺
)
,
\bm{X}^{l}=\mathcal{T}^{l}\circ\mathcal{T}^{l-1}\dots\circ\mathcal{T}^{1}\circ\mathcal{E}(\bm{Z},\bm{S}),
(2)
where
∘
\circ
denotes the composition operation, and
𝑿
l
\bm{X}^{l}
is the final feature after the last layer which is equivalent to
[
𝑿
z
l
,
𝑿
s
l
]
[\bm{X}^{l}_{z},\bm{X}^{l}_{s}]
. Finally, the target bounding box
𝑩
\bm{B}
can be located on the search image via
𝑩
=
ℋ
⁡
(
𝑿
s
l
)
\bm{B}=\mathcal{H}(\bm{X}^{l}_{s})
, where
ℋ
\mathcal{H}
is a prediction head.
As can be seen, the final result depends on the search features
𝑿
s
l
\bm{X}^{l}_{s}
and the prediction head
ℋ
\mathcal{H}
. Based on this observation, a natural idea is that if the search features change barely after passing through the ViT layers, their impact on the final prediction will also be slight. This idea inspire us to analyze the changes of search features at different depths. Hence, we study whether saturation of search features exists in UAV Tracking models. Specifically, we first train several lightweight ViTs for UAV Tracking tasks, including the tiny versions of distilled DeiT
[
53
]
and ViT
[
17
]
(The training settings are the same as those of OSTrack). Then, we employ cosine similarity to measure the differences between the features of each layer. Let
a
and
b
denote two random vectors, the cosine similarity between
a
and
b
is expressed as:
Cos
​
(
a
,
b
)
=
a
⋅
b
‖
a
‖
⋅
‖
b
‖
,
\text{Cos}(\textbf{a},\textbf{b})=\frac{\textbf{a}\cdot\textbf{b}}{\|\textbf{a}\|\cdot\|\textbf{b}\|},
(3)
where
∥
⋅
∥
\|\cdot\|
represents the
l
2
l_{2}
norm.
Fig.
2
shows the cosine similarity
Cos
​
(
𝑿
s
i
,
𝑿
s
i
−
1
)
\text{Cos}(\bm{X}^{i}_{s},\bm{X}^{i-1}_{s})
between two consecutive layers and the AUC scores obtained by
𝑩
=
ℋ
⁡
(
𝑿
s
i
)
\bm{B}=\mathcal{H}(\bm{X}^{i}_{s})
on UAV123
[
46
]
. It can be observed that the cosine similarity is higher in deep layers, indicating that the changes of search features are relatively smaller within the deeper layers. Moreover, the AUC score rapidly increases at first and then grows slowly, confirming the existence of saturation and indicating that the redundancy is more than expected. Therefore, some deep layers are redundant and can be disabled without significant precision drop, which also aligns with the consensus that shallow details are more beneficial than deep semantics for distinguishing objects in tracking tasks.
Figure 2
:
Layer-by-layer feature changes and AUC changes. Higher cosine similarity denotes fewer feature changes.
Figure 3
:
Overall architecture of the proposed SGLATrack. It is composed of a one-stream backbone, a typical prediction head, and a selection module. During training, the selection module is optimized by the proposed layer-wise similarity loss. During inference, the selection module disables redundant ViT layers and selectively retains an optimal layer among them to alleviate performance drop.
3.2
Similarity-Guided Layer Adaptation
According to the above observation on layer redundancy, we propose a similarity-guided layer adaptation strategy to accelerate ViT-based UAV tracking. Although deeper layers exhibit higher similarity, directly pruning them leads to a significant drop in precision, as they learn relatively repetitive representations rather than useless ones. To this end, we can retain a single representative layer, whose output should be similar to the output of the saturated layer for minimizing precision drop. The motivation behind this is that the model will gradually focus on the target as the encoder layers go deeper. If the saturated layer has already focused attention on the target, the subsequent layers will further enhance this attention by suppressing interference. Therefore, a higher similarity between the output of the subsequent layers and the output of the saturated layer is more conducive to focused and consistent attention. Let
𝑿
l
∗
\bm{X}^{l^{*}}
denotes the saturated features at the
l
∗
l^{*}
-th layer, our objective is to find the
(
l
∗
+
k
)
(l^{*}+k)
-th subsequent layer that maximizes the similarity between
𝑿
l
∗
\bm{X}^{l^{*}}
and
𝑿
l
∗
+
k
\bm{X}^{l^{*}+k}
, expressed as:
arg
⁡
max
k
⁡
Cos
​
(
𝑿
l
∗
,
𝑿
l
∗
+
k
)
,
\mathop{\arg\max}\limits_{k}\;\text{Cos}(\bm{X}^{l^{*}},\bm{X}^{l^{*}+k}),
(4)
where
k
≤
l
−
l
∗
k\leq l-l^{*}
is the index of the subsequent layers after the
l
∗
l^{*}
-th layer. Given that a fixed retained layer struggles to fit all cases, we develop a selection module to dynamically choose the optimal layer for different samples. This module is a simple MLP denoted as
ℳ
\mathcal{M}
, it receives a portion of saturated features as input with efficiency in consideration, and outputs the probabilities of each subsequent layer being selected. Following AVTrack
[
39
]
, the input is the features on the first dimension of
𝑿
l
∗
\bm{X}^{l^{*}}
, expressed as
e
1
T
​
𝑿
l
∗
:=
z
∈
ℝ
N
\textbf{e}^{T}_{1}\bm{X}^{l^{*}}:=\textbf{z}\in\mathbb{R}^{N}
, where
e
1
T
=
[
1
,
0
,
…
,
0
]
∈
ℝ
N
\textbf{e}^{T}_{1}=[1,0,\ldots,0]\in\mathbb{R}^{N}
is a standard unit vector. And the selection module is defined as:
𝒚
^
=
σ
⁡
(
ℳ
⁡
(
z
)
)
∈
ℝ
K
\hat{\bm{y}}=\sigma(\mathcal{M}(\textbf{z}))\in\mathbb{R}^{K}
(5)
where
σ
⁡
(
⋅
)
\sigma(\cdot)
is the sigmoid function,
𝒚
^
=
[
y
^
1
,
y
^
2
,
…
,
y
^
K
]
{\hat{\bm{y}}}=[\hat{y}^{1},\hat{y}^{2},\ldots,\hat{y}^{K}]
represents the selected probabilities of the layers after the
l
∗
l^{*}
-th layer, and
K
=
l
−
l
∗
K=l-l^{*}
. A layer with the highest probabilities will be retained while the remaining layers will be disabled. According to the objective in Eq.
4
, we introduce a layer-wise similarity loss
ℒ
s
​
i
​
m
\mathcal{L}_{sim}
to optimize the selection module in making the optimal choices. This loss penalizes layers with low similarity and encourages layers with high similarity, formulated by:
ℒ
s
​
i
​
m
=
1
K
​
∑
k
=
1
K
|
y
^
k
−
y
k
|
,
\mathcal{L}_{sim}=\frac{1}{K}\sum_{k=1}^{K}|\hat{y}^{k}-y^{k}|,
(6)
where
y
k
y^{k}
is the expected probability defined by:
y
k
=
{
1
,
if
Cos
​
(
𝑿
l
∗
,
𝑿
l
∗
+
k
)
​
is the maximum,
0
,
otherwise.
y^{k}=\begin{cases}1,&\text{if }\text{Cos}(\bm{X}^{l^{*}},\bm{X}^{l^{*}+k})\text{ is the maximum,}\\
0,&\text{otherwise.}\end{cases}
(7)
With this loss, the selection module can dynamically allocate the optimal layers for different tracking scenarios, allowing the model to concentrate maximally on the target in situations where a large number of layers are disabled.
3.3
SGLATrack for UAV Tracking
Overall Architecture.
By incorporating the proposed similarity-guided layer adaption approach into existing ViTs, we build SGLATrack, a family of efficient trackers for real-time UAV Tracking, whose overall architecture is shown in
Fig.
3
. On the one hand, it follows the highly parallelized one-stream tracking framework. On the other hand, it dynamically optimizes the redundant ViT layers within this framework. Specifically, SGLATrack first restructures the standard ViT in Eq.
2
into an efficient layer-adaptive architecture, formulated as
𝑿
l
∗
+
k
=
𝒯
l
∗
+
k
∘
𝒯
l
∗
​
⋯
∘
𝒯
1
∘
ℰ
⁡
(
𝒁
,
𝑺
)
\bm{X}^{l^{*}+k}=\mathcal{T}^{l^{*}+k}\circ\mathcal{T}^{l^{*}}\dots\circ\mathcal{T}^{1}\circ\mathcal{E}(\bm{Z},\bm{S})
, for efficient interaction between template images and search images. Then, SGLATrack employs a typical prediction head to estimate target location, i.e.,
𝑩
=
ℋ
⁡
(
𝑿
s
l
∗
+
k
)
\bm{B}=\mathcal{H}(\bm{X}^{l^{*}+k}_{s})
. Note that
l
∗
l^{*}
can be considered as a hyperparameter to balance the trade-off between precision and speed in our framework, and
k
k
is decided by the selection module. We set
l
∗
l^{*}
to 6, and we provide detailed discussions about the determination of saturated states in the ablation study section.
Head and Loss.
Referring to the previous work, the prediction head
ℋ
\mathcal{H}
is a center-based head for predicting the centroid position and scale of the target. The search features
𝑿
s
l
∗
+
k
\bm{X}^{l^{*}+k}_{s}
are first turned into a 2D spatial feature map, which is then fed into prediction head
ℋ
\mathcal{H}
. Suppose the size of template and search patches is
P
×
P
P\times P
, the outputs of
ℋ
\mathcal{H}
are a classification score map
p
∈
[
0
,
1
]
H
s
/
P
×
W
s
/
P
\textbf{p}\in[0,1]^{H_{s}/P\times W_{s}/P}
, a normalized bounding
box size
s
∈
[
0
,
1
]
2
×
H
s
/
P
×
W
s
/
P
\textbf{s}\in[0,1]^{2\times H_{s}/P\times W_{s}/P}
, and a offset
o
∈
[
0
,
1
]
2
×
H
s
/
P
×
W
s
/
P
\textbf{o}\in[0,1]^{2\times H_{s}/P\times W_{s}/P}
. The location with the highest classification score is taken as the target’s location, and the final tracking result is calculated by combining the offset size and the bounding box size. We use the focal loss
[
44
]
for classification, a combination of
L
1
L_{1}
loss and GIoU loss
[
49
]
for bounding box regression. Finally, the overall loss can be described as:
ℒ
=
ℒ
c
​
l
​
s
+
λ
i
​
o
​
u
​
ℒ
i
​
o
​
u
+
λ
L
​
1
​
ℒ
L
​
1
+
γ
​
ℒ
s
​
i
​
m
,
\mathcal{L}=\mathcal{L}_{cls}+\lambda_{iou}\mathcal{L}_{iou}+\lambda_{L1}\mathcal{L}_{L1}+\gamma\mathcal{L}_{sim},
(8)
where
λ
i
​
o
​
u
=
2
\lambda_{iou}=2
,
λ
L
​
1
=
5
\lambda_{L1}=5
, and
γ
=
0.2
\gamma=0.2
are the regularization parameters.
