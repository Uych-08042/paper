# Drift-Resilient Temporal Priors for Visual Tracking

paper_id: arxiv:2604.02654v1
tier: U
source_used: html_arxiv
warning: none

## Intro

Figure 1
:
Comparison of temporal modeling strategies in visual tracking.
(a) Autoregressive trackers propagate historical predictions through a sequence model, making them vulnerable to cumulative errors.
(b) Dynamic memory trackers update an internal memory over time, but noisy predictions can contaminate the memory state.
(c) Online spatial–temporal trackers process short video clips jointly but treat all historical frames as equally reliable.
(d)
DTPTrack
uses Temporal Reliability Calibrator(TRC) to reliability-weight historical frames and Temporal Guidance Synthesizer (TGS) to produce temporal prior tokens that guide the tracking backbone and suppress drift.
Visual Object Tracking (VOT) is a fundamental task in computer vision, with wide-ranging applications in autonomous driving, video surveillance, robotics, and human-computer interaction. The core challenge lies in accurately and robustly localizing a target specified in the initial frame throughout an entire video sequence. This requires models to be resilient to a host of real-world complexities, including severe occlusions, rapid motion, illumination changes, and significant variations in the target’s appearance.
The advent of deep learning, and particularly the rise of the Vision Transformer (ViT) architecture
[
16
]
, has catalyzed a paradigm shift in the field. Modern trackers such as OSTrack
[
52
]
, MixFormer
[
10
]
, and SeqTrack
[
7
]
have demonstrated remarkable performance by leveraging the power of self-attention to jointly learn target-specific features and model their relationship with the search region. A key driver of recent progress has been the incorporation of temporal information. Rather than relying solely on the initial template and the current search frame, state-of-the-art methods increasingly utilize a history of past frames to build a more comprehensive and dynamic model of the target. This is typically achieved through two main strategies: online model updating, where a dynamic template is progressively refreshed with recent predictions
[
51
,
21
]
, or direct multi-frame feature fusion, where features from several historical frames are jointly processed
[
7
,
53
]
.
Despite these advances, a critical and persistent vulnerability plagues most temporal trackers:
model drift
. This phenomenon occurs when the tracker makes an inaccurate prediction—for instance, during a brief occlusion or due to a similar-looking distractor—and this erroneous information is subsequently ”baked into” the target’s temporal model. The corrupted model then leads to further inaccuracies in the next frame, initiating a cascade of compounding errors that often culminates in complete tracking failure. This “Achilles’ heel” prevents trackers from achieving the long-term robustness required for real-world applications. Both direct feature aggregation and naive template updating treat all historical information as equally valid, providing no mechanism to differentiate between a high-quality prediction and a noisy, corrupted one.
To address this fundamental challenge, we introduce
DTPTrack
, a novel, generalizable module designed to explicitly combat model drift by intelligently managing the flow of historical information. The key insight behind DTPTrack is that a robust temporal tracker must not only remember the past but also critically assess its reliability. Our module achieves this through a two-stage process. First, a
Temporal Reliability Calibrator (TRC)
mechanism learns to assign a per-frame reliability score to historical states, dynamically weighting the influence of each past prediction. It suppresses noise by down-weighting low-confidence frames. Second, a
Temporal Guidance Synthesizer (TGS)
module converts these calibrated historical summaries into a compact set of dynamic prior vectors. These vectors serve as a predictive cue, guiding the tracker’s attention toward the target’s likely next state without directly contaminating its raw visual feature processing.
A core design principle of DTPTrack is its generalizability. It is not a monolithic tracker but a lightweight, “plug-and-play” module that can be seamlessly integrated into a wide range of existing architectures.
We validate this by integrating it into three distinct trackers: OSTrack
[
52
]
, ODTrack
[
53
]
, and LoRAT
[
31
]
, where it delivers consistent and significant performance improvements. When integrated into our primary backbone, an extended LoRATv2, our best model sets a new state-of-the-art on five challenging benchmarks, achieving a
77.5%
success rate on LaSOT and an
80.3%
AO on GOT-10k.
In summary, our main contributions are:
1.
We propose
DTPTrack
, a novel, plug-and-play module that explicitly gates historical information to suppress tracking drift. Its lightweight and self-contained design allows for easy integration into various existing trackers.
2.
We introduce a
Temporal Reliability Calibrator (TRC)
mechanism, which learns to assign a dynamic reliability score to each historical frame, adaptively filtering out noisy predictions.
3.
We design a
Temporal Guidance Synthesizer (TGS)
module that synthesizes the calibrated history into a compact set of dynamic prior tokens, providing effective temporal guidance to the host tracker without contaminating its visual features.
4.
We demonstrate the effectiveness and architectural independence of our approach through extensive experiments. DTPTrack consistently improves the performance of three diverse host trackers and achieves state-of-the-art results on five major tracking benchmarks.

## Method

In this section, we present the technical details of our DTPTrack module. The module is designed as a lightweight, plug-and-play component that can be inserted into a generic multi-frame visual tracker to enhance its temporal modeling capabilities and suppress drift. We first describe our primary tracking backbone, which is an extension of the powerful and efficient LoRATv2
[
30
]
framework. We then provide a detailed breakdown of our proposed module, which consists of two core components: the Temporal Reliability Calibrator (TRC) and the Temporal Guidance Synthesizer (TGS). Finally, we explain how these components are seamlessly integrated into the backbone’s information flow.
Figure 2
:
Architectural Overview of the DTPTrack Module within our Extended LoRATv2 Backbone.
Our module operates in two stages before the main Transformer blocks. First, the
Temporal Reliability Calibrator (TRC)
block summarizes the feature embeddings of the template (
z
0
z_{0}
) and three historical reference frames (
z
1
,
z
2
,
z
3
z_{1},z_{2},z_{3}
) and computes a reliability weight for each. The confidence for the initial ground-truth frame (
z
0
z_{0}
) is fixed to 1.0. Second, the
Temporal Guidance Synthesizer (TGS)
block converts these calibrated summaries into a set of dynamic prior tokens. These tokens are then prepended to the original sequence of visual features to guide the host tracker’s backbone through its Frame-Wise Causal Attention layers.
3.1
Multi-Frame Tracking Backbone
Our primary host tracker builds upon the LoRATv2 architecture, which is designed for efficient and effective temporal modeling. We adopt its core principles but extend it to process a five-frame sequence.
LoRATv2 Core Principles.
We retain two key innovations from LoRATv2:
1.
Frame-Wise Causal Attention (FWCA):
Standard self-attention has quadratic complexity with token count, making long sequences computationally expensive. FWCA addresses this by imposing a specific attention mask. Tokens within a given frame can attend fully to all other tokens
within the same frame
, preserving rich spatial reasoning. However, they can only attend
causally
to tokens in
preceding
frames. This enforces a temporal autoregressive structure, significantly improving efficiency while effectively modeling sequential dependencies.
2.
Stream-Specific LoRA Adapters (SSLA):
The causal structure introduces an asymmetry in how different input frames (streams) access historical information. To handle this, SSLA assigns a dedicated, lightweight Low-Rank Adaptation (LoRA)
[
22
]
module to each input stream. This allows each stream to learn specialized adaptations (e.g., robust feature extraction for the template, motion-aware updates for reference frames) while sharing a single, frozen ViT backbone.
Backbone Extension.
Our specific implementation extends this backbone to process a sequence of five frames: an initial static template (
z
0
z_{0}
), three historical dynamic reference frames (
z
1
,
z
2
,
z
3
z_{1},z_{2},z_{3}
), and the current search region (
x
0
x_{0}
). The dynamic reference frames correspond to the search regions from the three preceding time steps. The full five-frame sequence is processed in each forward pass to ensure maximum representational flexibility.
3.2
The DTPTrack Module for Drift Suppression
While the LoRATv2 backbone provides an efficient structure for temporal modeling, it still implicitly treats all historical frames as equally reliable. To address this critical vulnerability, we introduce our DTPTrack module, which is composed of the TRC and TGS sub-components.
3.2.1
Temporal Reliability Calibrator (TRC)
The TRC module is tasked with a critical function: assessing the quality of the information provided by each historical frame (
z
0
,
z
1
,
z
2
,
z
3
z_{0},z_{1},z_{2},z_{3}
).
First, to create an efficient and holistic representation of the target’s state, we summarize the initial token embeddings from each frame. We operate on the features produced by the Vision Transformer’s patch embedding layer, which performs a linear projection of the input image patches. For a given historical frame
i
i
, let
Z
i
∈
ℝ
N
i
×
D
Z_{i}\in\mathbb{R}^{N_{i}\times D}
be the sequence of these token embeddings. A corresponding binary mask,
M
i
∈
{
0
,
1
}
N
i
M_{i}\in\{0,1\}^{N_{i}}
, is generated, where a value of 1 indicates that a token’s respective image patch intersects with the target object’s bounding box. We then compute the summary vector
s
i
∈
ℝ
D
s_{i}\in\mathbb{R}^{D}
via masked average pooling:
s
i
=
∑
j
=
1
N
i
Z
i
,
j
⋅
M
i
,
j
∑
j
=
1
N
i
M
i
,
j
+
ϵ
s_{i}=\frac{\sum_{j=1}^{N_{i}}Z_{i,j}\cdot M_{i,j}}{\sum_{j=1}^{N_{i}}M_{i,j}+\epsilon}
(1)
This operation distills the essential appearance and location information of the target in frame
i
i
into a single, dense vector.
Next, a confidence gate, implemented as a lightweight MLP with a sigmoid activation (
f
gate
f_{\text{gate}}
), predicts a reliability score
c
i
∈
[
0
,
1
]
c_{i}\in[0,1]
for each of the dynamic reference frames (
z
1
,
z
2
,
z
3
z_{1},z_{2},z_{3}
):
[
c
1
,
c
2
,
c
3
]
=
Sigmoid
​
(
MLP
​
(
[
s
1
,
s
2
,
s
3
]
)
)
[c_{1},c_{2},c_{3}]=\text{Sigmoid}(\text{MLP}([s_{1},s_{2},s_{3}]))
(2)
Crucially, since the initial template
z
0
z_{0}
is derived from ground truth, we
anchor
its confidence by fixing
c
0
=
1.0
c_{0}=1.0
. This ensures the temporal model always has a stable, uncorrupted reference, which we found to be vital for preventing long-term drift. The final calibrated summary vectors,
s
^
i
\hat{s}_{i}
, are obtained by element-wise multiplication:
s
^
i
=
s
i
⋅
c
i
\hat{s}_{i}=s_{i}\cdot c_{i}
.
3.2.2
Temporal Guidance Synthesizer (TGS)
The TGS module synthesizes the calibrated historical information into a format that can effectively guide the tracker’s backbone. It converts the set of calibrated summary vectors
{
s
^
0
,
s
^
1
,
s
^
2
,
s
^
3
}
\{\hat{s}_{0},\hat{s}_{1},\hat{s}_{2},\hat{s}_{3}\}
into a small, fixed-size set of dynamic prior tokens.
The module begins with a set of learnable base prior tokens,
P
base
∈
ℝ
K
×
D
P_{\text{base}}\in\mathbb{R}^{K\times D}
, where
K
K
is a small hyperparameter. A modulator MLP,
f
mod
f_{\text{mod}}
, processes the sequence of calibrated summaries to produce a modulation signal, which is added to the base tokens to generate the final dynamic prior tokens,
P
dyn
P_{\text{dyn}}
:
P
dyn
=
P
base
+
f
mod
​
(
[
s
^
0
,
s
^
1
,
s
^
2
,
s
^
3
]
)
P_{\text{dyn}}=P_{\text{base}}+f_{\text{mod}}([\hat{s}_{0},\hat{s}_{1},\hat{s}_{2},\hat{s}_{3}])
(3)
These dynamic tokens are augmented with learnable positional and token-type embeddings to distinguish them from visual patch tokens.
3.3
Integration with Host Tracker
The integration of our module into a host tracker is designed for simplicity and broad compatibility. The general principle is to prepend the generated dynamic prior tokens to the tracker’s standard input sequence:
Input
=
Concat
​
[
P
dyn
,
Z
0
,
Z
1
,
…
,
X
0
]
\text{Input}=\text{Concat}[P_{\text{dyn}},Z_{0},Z_{1},\dots,X_{0}]
(4)
Through the self-attention mechanism, these prior tokens provide high-level, drift-mitigated guidance to all visual tokens.
For trackers employing Frame-Wise Causal Attention (FWCA), such as LoRATv2
[
30
]
, we make a specific adaptation: the prior tokens
P
d
​
y
​
n
P_{dyn}
and the initial template tokens
Z
0
Z_{0}
are grouped together to form the
first computational chunk
. This establishes them as a stable, foundational context to which all subsequent frames can causally attend.
