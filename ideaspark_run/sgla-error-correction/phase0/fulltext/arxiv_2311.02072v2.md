# HIPTrack: Visual Tracking with Historical Prompts

paper_id: arxiv:2311.02072v2
tier: U
source_used: html_arxiv
warning: none

## Intro

Visual tracking aims to estimate the position of a target in subsequent frames of a video, given the initial state in the first frame
[
1
,
46
,
24
,
5
]
.
It can be challenging when the target experiences deformation, scale variation, and partial occlusion over time. While Transformer-based one-stream trackers
[
16
,
4
,
48
,
8
]
have significantly improved the tracking accuracy by incorporating feature extraction and interaction of template and search regions into a single Transformer, they still follow Siamese paradigm that performs similarity matching between template and search regions. Only using the template to predict the target in subsequent frames may not be effective in handling complex scenarios.
Figure 1
:
Visualized comparisons of our approach and other excellent trackers GRM
[
16
]
and SeqTrack
[
6
]
. Our method performs better when the target suffer from occlusion, deformation and scale variation.
There have been numerous attempts to incorporate historical context into trackers using techniques such as space-time memory networks
[
13
]
, utilizing a tracked frame as auxiliary template
[
8
,
47
]
and incorporating multiple frames as inputs to the backbone
[
38
,
18
]
.
However, the target position
introduced by space-time memory networks lacks accuracy, while the use of two backbones for the current frame and tracked frames introduces a substantial number of parameters. Utilizing a tracked frame as auxiliary template is insufficient and susceptible to introducing distractors. Employing multiple frames as inputs introduces considerable computational complexity while inadequately preserving a substantial amount of historical context. Recently, autoregressive trackers
[
40
,
6
]
have achieved state-of-the-art performance by tokenizing the target position and incorporating a generative decoder to make predictions. Autoregressive trackers can make use of multi-frame historical position information for prediction, and auxiliary template is also introduced in
[
6
]
. However, autoregressive trackers still have not fully utilized the historical visual features and require full parameter training with a substantial parameter burden.
In this paper, we conduct an analysis on several trackers
[
48
,
8
,
4
,
5
]
that follow Siamese paradigm. We provide updated templates and more accurately cropped search regions while keeping the model unchanged. The results in Figure
2
show significant performance improvements, indicating that high quality historical prompt can improve tracking accuracy without the need for a full parameter retraining.
Based on this analysis, we propose
HIPTrack
, a novel tracker that features the
hi
storical
p
rompt network as its core module.
This lightweight module includes an encoder for encoding historical target feature with both positions and visual features of the target, and a decoder for generating historical prompt for current search region.
Compared with
[
13
]
, HIPTrack incorporates more precise target position information without requiring an additional backbone.
The historical prompt encoder introduces precise target position by constructing refined foreground masks, which are then encoded along with the visual features of the target as the historical target features.
Compared with
[
47
,
8
,
40
,
6
]
, HIPTrack introduces more sufficient and comprehensive historical information.
We store a large amount of historical target features in the historical prompt decoder and generate prompts tailored to the current search region through adaptive decoding. By leveraging the concept of prompt learning to introduce historical information,
HIPTrack achieves significant performance improvements while still maintaining tracking efficiency.
Additionally, only the historical prompt network and prediction head need to be trained in HIPTrack, reducing the number of training parameters by more than 80% compared with
[
40
]
.
We evaluate the performance of our method on 7 datasets and
experimental results show that HIPTrack achieves state-of-the-art performance on LaSOT, LaSOT
ext
, GOT-10k and NfS. Figure
1
clearly demonstrates the improved capability of our method in handling scenarios that involve occlusion, deformation and scale variation. The main contributions of this work can be summarized as:
1)
We propose the historical prompt network, a module that encode high quality historical target features and generate effective historical prompts for tracking.
2)
We propose a novel tracker called HIPTrack based on the historical prompt network that eliminates the need for retraining the entire model.
3)
Experimental results show that HIPTrack outperforms all trackers on LaSOT, LaSOT
ext
, GOT-10k, and NfS; Additional experimental results demonstrate that the historical prompt network can serve as a plug-and-play component to improve the performance of current trackers.

## Method

3.1
Revisit Current Trackers
Figure 2
:
(a) shows the varying performance of trackers on LaSOT
[
11
]
as the template update intervals change. (b) shows the varying performance of trackers on LaSOT as the crop factor of current search regions change. A larger crop factor indicates coarser cropping. Each cross symbol represents the baseline of the corresponding color method. Note that TransT
[
5
]
does not have a fixed crop factor, so we choose to use an average crop factor instead.
To explore the performance ceiling of current trackers that follow Siamese paradigm, we conduct two experiments
on OSTrack
[
48
]
, MixFormer
[
8
]
, SimTrack
[
4
]
and TransT
[
5
]
.
Firstly, we update the template every
𝒏
\bm{n}
frames, which is cropped with ground truth boxes. Despite a decrease in tracker performance with larger update intervals, as shown in Figure
2
,
when updating the template even with an interval as large as 200, the performance of trackers still remain superior to using only the initial frame as template, which means using more updated target visual features can significantly improve tracking performance.
Secondly, we crop the search regions using ground truth boxes in the previous frame instead of the predicted boxes. Although the performance decreases with larger cropping factors, as shown in Figure
2
, when the cropping factor does not differ much from the baseline, the performance still significantly exceeds the baseline that uses predicted results in the previous frame to crop search regions, which suggests that providing the tracker with more accurate target location information can significantly improve performance.
Therefore, for current trackers that follow Siamese paradigm, a substantial performance boost can be attained by using effective historical target feature as prompts.
3.2
Overall Architecture
Figure 3
:
Overview of our proposed HIPTrack. The whole structure consists of a feature extraction network, a history prompt network, and a head prediction network. The historical prompt network comprises a historical prompt encoder and a historical prompt decoder.
As shown in Figure
3
, we present HIPTrack, which comprises three main components: a feature extraction network,
a historical prompt network, and a prediction head network.
The feature extraction network extracts the features of the search region interacted with the template, while filtering out background image patches of the search region.
The historical prompt network employs a historical prompt encoder to encode the position information and the visual features of the target from the current frame as historical target feature, and appends it to the memory bank in historical prompt decoder.
In subsequent tracking, the historical prompt decoder generates historical prompt for each search region and concatenates historical prompt with compressed search region feature along the channel dimension. We adopt the same prediction head structure as OSTrack
[
48
]
. Due to the increase in the number of channels after incorporating the historical prompt, we introduce a residual convolutional layer at the input of the prediction head to reduce the channels.
3.3
Feature Extraction Network
The feature extraction network utilizes a Vision Transformer (ViT)
[
10
]
as the visual backbone, initialized with the weights of existing trackers and its parameters are entirely frozen. The feature extraction process employs a one-stream approach. Within ViT, similar to OSTrack
[
48
]
, we incorporate an early Candidate Elimination (CE) module with the same elimination ratio. The CE module is embedded within the attention layers of ViT and filters out search region background tokens with the lowest attention scores in relation to the template token. Our method utilizes the image patches filtered by CE module to construct CE mask as one input of the historical prompt encoder.
3.4
Historical Prompt Network
The historical prompt network is the core module of our method, which consists of an encoder and a decoder, as shown in Figure
4
.
Inspired by video object segmentation methods
[
33
,
7
]
, we choose to use masks to describe the target position information. The predicted bounding boxes are utilized to generate masks, which are then refined by CE masks to obtain more accurate historical foreground masks of the target.
The encoder encodes the refined foreground masks and the target visual features together into the historical target features that serves as historical prompt value and appends it to the memory bank in the decoder, with the compressed search region feature as the key. The decoder utilizes the current search region feature a query and employs attention based on the Euclidean distance for adaptive aggregation of the historical target features to generate historical prompt for the current frame.
3.4.1
Historical Prompt Encoder
As shown in Figure
4
, we use the eliminated patches from the feature extraction network to construct a CE mask and generate a bounding box mask using the predicted bounding box. The two masks are combined using a bitwise
AND
\mathrm{AND}
operation to obtain the final refined foreground mask. The refined foreground mask, search region image, and search region feature are collectively utilized to encode the historical target feature, also referred to as prompt value.
Initially, the historical prompt encoder concatenates the input search region image with foreground mask along the channel dimension to create a new 4-channel image and feeds the image into a lightweight encoder represented as
Φ
\Phi
, yielding a feature map
𝑲
∈
ℝ
H
16
×
W
16
×
C
K
\bm{K}\in\mathbb{R}^{\frac{H}{16}\times\frac{W}{16}\times C_{K}}
that contains target position information. In our approach,
Φ
\Phi
utilizes the first three stages of ResNet-18
[
17
]
to ensure that the downsampling factor aligns with that of the ViT backbone. Besides, we modify the input channel of the first convolutional layer of
Φ
\Phi
to be 4 while keeping other channels unchanged.
After obtaining the feature
𝑲
\bm{K}
that contains the target position information, the historical prompt encoder fuses
𝑲
\bm{K}
with the search region feature
𝑭
∈
ℝ
H
16
×
W
16
×
C
F
\bm{F}\in\mathbb{R}^{\frac{H}{16}\times\frac{W}{16}\times C_{F}}
. We concatenate
𝑲
\bm{K}
and
𝑭
\bm{F}
along the channel dimension and feed the result into a convolutional block with residual connections, yielding a fused feature map
𝑭
𝟏
′
∈
ℝ
H
16
×
W
16
×
C
P
\bm{F^{\prime}_{1}}\in\mathbb{R}^{\frac{H}{16}\times\frac{W}{16}\times C_{P}}
.
We denote the residual block as
f
R
​
B
​
1
f_{RB1}
, which consists of two
3
×
3
3\times 3
convolutional layers with a padding of 1 and a stride of 1, the first convolutional layer has an output channel count of
C
P
C_{P}
and the second convolutional layer maintains the same input and output channels.
Later, we adopt a Convolutional Block Attention Module
[
41
]
for feature enhancement of
𝑭
𝟏
′
\bm{F^{\prime}_{1}}
, which can be formulated as follows:
W
C
=
MLP
⁡
(
CLOSE
\displaystyle W_{C}=\mathrm{MLP}(
OPEN
Pool
m
​
a
​
x
h
​
w
​
(
𝑭
𝟏
′
)
)
+
MLP
⁡
(
Pool
a
​
v
​
g
h
​
w
​
(
𝑭
𝟏
′
)
)
\displaystyle\mathrm{Pool}^{hw}_{max}(\bm{F^{\prime}_{1}}))+\mathrm{MLP}(\mathrm{Pool}^{hw}_{avg}(\bm{F^{\prime}_{1}}))
(1)
W
S
=
Conv
⁡
(
CLOSE
\displaystyle W_{S}=\mathrm{Conv}(
OPEN
[
Pool
m
​
a
​
x
c
​
(
𝑭
𝟏
′
)
;
Pool
a
​
v
​
g
c
​
(
𝑭
𝟏
′
)
]
)
\displaystyle[\mathrm{Pool}^{c}_{max}(\bm{F^{\prime}_{1}});\mathrm{Pool}^{c}_{avg}(\bm{F^{\prime}_{1}})])
𝑭
𝟐
′
=
(
σ
⁡
(
CLOSE
CLOSE
\displaystyle\bm{F^{\prime}_{2}}=(\sigma(
OPEN
OPEN
W
C
)
⊗
𝑭
𝟏
′
)
⊙
σ
⁡
(
W
S
)
\displaystyle W_{C})\otimes\bm{F^{\prime}_{1}})\odot\sigma(W_{S})
where
Pool
m
​
a
​
x
h
​
w
\mathrm{Pool}^{hw}_{max}
and
Pool
a
​
v
​
g
h
​
w
\mathrm{Pool}^{hw}_{avg}
represent max pooling and average pooling operations applied along the spatial pixel dimension, respectively.
Pool
m
​
a
​
x
c
\mathrm{Pool}^{c}_{max}
and
Pool
a
​
v
​
g
c
\mathrm{Pool}^{c}_{avg}
represent max pooling and average pooling operations along the channel dimension. The
MLP
\mathrm{MLP}
consists of two linear layers and does not alter the dimensions, and
W
C
∈
ℝ
C
P
×
1
W_{C}\in\mathbb{R}^{C_{P}\times 1}
is obtained by separately passing two pooling results through the
MLP
\mathrm{MLP}
and then adding the two outputs up.
Conv
\mathrm{Conv}
is a convolutional layer with a kernel size of 7, padding of 3, and an output channel count of 1.
W
S
∈
ℝ
H
16
×
W
16
×
1
W_{S}\in\mathbb{R}^{\frac{H}{16}\times\frac{W}{16}\times 1}
is the output of
Conv
\mathrm{Conv}
.
σ
\sigma
represents Sigmoid function,
⊗
\otimes
,
⊙
\odot
represent channel-wise multiplication and pixel-wise multiplication, respectively.
𝑭
𝟐
′
∈
ℝ
H
16
×
W
16
×
C
P
\bm{F_{2}^{\prime}}\in\mathbb{R}^{\frac{H}{16}\times\frac{W}{16}\times C_{P}}
is the result of applying the channel weight and spatial weight to
𝑭
𝟏
′
\bm{F_{1}^{\prime}}
.
We further add
𝑭
𝟏
′
\bm{F_{1}^{\prime}}
with
𝑭
𝟐
′
\bm{F_{2}^{\prime}}
and feed the added result into another residual block
f
R
​
B
​
2
f_{RB2}
to obtain the final output
𝑷
∈
ℝ
H
16
×
W
16
×
C
P
\bm{P}\in\mathbb{R}^{\frac{H}{16}\times\frac{W}{16}\times C_{P}}
as the encoded prompt value.
f
R
​
B
​
2
f_{RB2}
maintains the same structural configuration as
f
R
​
B
​
1
f_{RB1}
, with the distinction that
f
R
​
B
​
2
f_{RB2}
does not alter the number of channels.
3.4.2
Historical Prompt Decoder
As shown in Figure
4
, the historical prompt decoder stores the historical prompt values in the form of key-value pairs in the memory bank, utilizes the current search region feature to retrieve historical prompt values, and adaptively aggregates
the prompt values to generate customized historical prompt relevant to the current search region.
Memory Bank.
We use compressed search region features from the feature extraction network as the prompt key to each prompt value. To reduce computational cost, a
1
×
1
1\times 1
convolutional layer
Conv
k
​
e
​
y
\mathrm{Conv}_{key}
is utilized to reduce the channel dimension of
𝑭
\bm{F}
from
C
F
C_{F}
to
C
P
k
C_{P_{k}}
, obtaining the prompt key that is denoted as
𝑷
𝒌
​
𝒆
​
𝒚
∈
ℝ
H
16
×
W
16
×
C
P
k
\bm{P_{key}}\in\mathbb{R}^{\frac{H}{16}\times\frac{W}{16}\times C_{P_{k}}}
. After obtaining the prompt values and prompt keys for all the
H
16
×
W
16
\frac{H}{16}\times\frac{W}{16}
positions in the search region of a specific frame, the historical prompt decoder will flatten them along the spatial dimension and incorporate them into the memory bank altogether, which means that the memory bank will add
H
​
W
16
2
\frac{HW}{16^{2}}
prompt key-value pairs. The memory bank retains at most
T
T
tracked frames and is updated every
τ
\tau
frames, using a first-in-first-out (FIFO) strategy.
Decoding.
The decoding process is to adaptively aggregate historical prompt values from the memory bank based on the current search region feature and generate the historical prompt for target prediction.
Given the current search region feature
𝑭
\bm{F}
, to ensure that the query aligns precisely with the prompt keys in the memory bank and to reduce computational cost, we also utilize
Conv
k
​
e
​
y
\mathrm{Conv}_{key}
to reduce the dimension of
𝑭
\bm{F}
to
C
P
k
C_{P_{k}}
as the query of current frame, which is denoted as
𝑸
∈
ℝ
H
16
×
W
16
×
C
P
k
\bm{Q}\in\mathbb{R}^{\frac{H}{16}\times\frac{W}{16}\times C_{P_{k}}}
. If the prediction of current frame needs to be encoded as historical target feature and added to the memory bank as historical prompt value,
𝑸
\bm{Q}
can be directly employed as the corresponding prompt key without redundant calculations. Assuming there are a total of
𝑵
\bm{N}
key-value pairs in the memory bank, the process that the decoder generates historical prompt for current search region can be formulated as follows:
𝑺
𝒊
,
𝒋
\displaystyle\bm{S_{i,j}}
=
−
‖
𝑷
𝒌
​
𝒆
​
𝒚
𝒊
′
−
𝑸
𝒋
‖
2
2
\displaystyle=-||\bm{P^{\prime}_{key_{i}}}-\bm{Q_{j}}||_{2}^{2}
(2)
𝑨
𝒊
,
𝒋
\displaystyle\bm{A_{i,j}}
=
e
𝑺
𝒊
,
𝒋
∑
n
=
1
N
(
e
𝑺
𝒏
,
𝒋
)
\displaystyle=\frac{e^{\bm{S_{i,j}}}}{\sum_{n=1}^{N}(e^{\bm{S_{n,j}}})}
𝑶
\displaystyle\bm{O}
=
𝑨
T
⋅
𝑷
′
\displaystyle=\bm{A}^{T}\cdot\bm{P^{\prime}}
where
𝑷
𝒌
​
𝒆
​
𝒚
′
∈
ℝ
N
×
C
P
k
\bm{P^{\prime}_{key}}\in\mathbb{R}^{N\times C_{P_{k}}}
represents all prompt keys in the memory bank and
𝑺
𝒊
,
𝒋
∈
ℝ
1
\bm{S_{i,j}}\in\mathbb{R}^{1}
represents the similarity score between the
i
t
​
h
i^{th}
prompt key and the
j
t
​
h
j^{th}
query, which is calculated using the negative of L2 distance.
𝑨
∈
ℝ
N
×
H
​
W
16
2
\bm{A}\in\mathbb{R}^{N\times\frac{HW}{16^{2}}}
represents the final normalized attention score matrix,
𝑷
′
∈
ℝ
N
×
C
P
\bm{P^{\prime}}\in\mathbb{R}^{N\times C_{P}}
represents
all the prompt values in the memory bank, and
𝑶
∈
ℝ
H
​
W
16
2
×
C
p
\bm{O}\in\mathbb{R}^{\frac{HW}{16^{2}}\times C_{p}}
denotes the historical prompt tailored to the current search region, obtained by weighted aggregation based on matrix
𝑨
\bm{A}
. After reshaping,
𝑶
′
∈
ℝ
H
16
×
W
16
×
C
p
\bm{O}^{\prime}\in\mathbb{R}^{\frac{H}{16}\times\frac{W}{16}\times C_{p}}
is concatenated with the compressed search region features and fed into the prediction head.
Figure 4
:
The structure of the historical prompt encoder and the historical prompt decoder. Zoom in for a clearer view.
