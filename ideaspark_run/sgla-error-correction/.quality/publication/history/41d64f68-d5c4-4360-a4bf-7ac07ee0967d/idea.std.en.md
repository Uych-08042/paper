# Support-Preserving Quantile Search Canvases for SGLATrack V1

**Method.** Support-Preserving Quantile Canvas (SPQC)

## Motivation
A tracking correction can improve the current box yet remove pixels needed to recover the target later. A local-search tracker repeatedly crops the video around its estimate, so that estimate determines both its report and its next visual evidence. SGLATrack V1 makes current localization efficient through layer selection and its CENTER prediction head, but its exact crop and update code still needs to be pinned. Historical prompts in HIPTrack, pixel memory in STMTrack and reliability-weighted history in DTPTrack improve available evidence; they do not by themselves establish whether a changed location preserves useful future observations. Reused development trajectories also mix missing image coverage, missing good candidate boxes and incorrect selection, so retrospective categories cannot identify the first causal failure.

Recent temporal, re-detection and rejected-output methods sharpen this distinction. The available V2 abstract describes appearance-token propagation, but its observation-control scope remains unverified without sufficient full text. Existing development trajectories and proposed prediction-head hooks motivate a central processing unit (CPU) sampler and frozen-V1 continuation test, conditional on native code and data access, without training an adapter.

The proposal reallocates a fixed-size red-green-blue (RGB) search image between previously observed regions and competing current responses inside a bounded region. Prediction-guided concentration of sampling, separable image warping, backward box mapping and protection against cropping already have FOVEA antecedents. Only this particular mixture and coordinate map, and their effect on paired subsequent trajectories, remain under consideration as an unvalidated contribution. If the required controls support it, frozen V1 would gain a tested way to change future pixel evidence while holding the current reported box and network interface fixed. This would not establish recovery outside the bounded region or subsume the earlier methods.

## Method
### Background
*Pin native V1 and expose the evidence it actually sees.*

1. Inspect the actual V1 code, configuration and checkpoint. Pin crop rule C, padding, selector, ties, CENTER offsets and sizes, and image-coordinate updates and clipping. Keep the first-frame template, six shared prefix blocks, one independent candidate block and native selector/head; initialize with the native crop. Record unresolved settings for step 7 (Select $\alpha  \in $ [0).
   - _Why:_ Architecture descriptions alone do not fix online coordinates. Faithful comparisons require native V1 rather than V2 or a guessed simulator.
2. From the initialized frozen V1, collect each search-grid cell's raw classification score $s_{tj}$ and box. Map its corners through the current input map $W_{t}$, retain that map's covered span $R_{t}$, and choose jstar with the pinned native tie rule. Use no annotations online.
   - _Why:_ Allocation must use evidence V1 actually observed, including losing responses, rather than an assumed full-image target probability.

### Bounded density and quantile sampling
*Construct and verify the sampling map, consume it and repeat the feedback loop.*

3. Build a CPU reference sampler from weighted rectangles to marginal cumulative distribution functions (CDFs), inverse lookup tables and native-size RGB images. The CDF counts density accumulated along each axis; its generalized inverse places sampling coordinates. Check identity and uniform rectangles, empty-density intervals and corner mapping using step 1 (Inspect the actual V1 code) conventions. Across an inverse jump, report the endpoint bounding box.
   - _Why:_ Coordinate mistakes could imitate tracking effects. A mapped bounding box does not imply that every point inside it was sampled.
4. Apply C to the winning box to get $C_{star}$. Expand it about its center by finite $\kappa  \ge  1$ and clip to the image to obtain $E_{t}$. Clip $R_{t}$ and every response crop to $E_{t}$. Convert scores to softmax weights $q_{tj}$ with $\tau  >$ 0. Combine native-centered uniform density with weight $\beta $, inherited density with weight $(1- \beta )(1- \alpha )$, and response densities with weights $(1- \beta )\alpha q_{tj}$, using $\alpha  \in $ [0,1] and $\beta  \in $ (0,1). Drop empty components, keep q unchanged, then normalize all survivors together. Use marginal CDF generalized inverses to place the next native-size lattice $W_{t+1}$; select parameters in step 7 (Select $\alpha  \in $ [0).

*Cell logits s produce allocation weights q over the observed native grid; $\tau $ is chosen only on grouped development trajectories. These weights are not full-frame posterior probabilities.*
$$ q_{tj}=\frac{\exp(s_{tj}/\tau)}{\sum_k\exp(s_{tk}/\tau)},\qquad \tau>0 \tag{1} $$


*C maps an image box to the pinned native next-search rectangle; $C_{star}$ uses the native winner, and E expands it by finite $\kappa  \ge  1$ and clips to the image. U is uniform pixel-area density on a nonempty clipped rectangle. Empty weighted components are dropped before the displayed global normalization, with q unchanged beforehand. Development selects $\alpha  \in $ [0,1] and $\beta  \in $ (0,1); native mass and inherited support do not guarantee finite-site target detail.*
$$ \widetilde p_t=\beta U(C_\star)+(1-\beta)\left[(1-\alpha)U(R_t\cap E_t)+\alpha\sum_j q_{tj}U(C(b_{tj})\cap E_t)\right],\qquad p_t=\frac{\widetilde p_t}{\int\widetilde p_t(x,y)\,dx\,dy} \tag{2} $$


*$F_{tx}$ and $F_{ty}$ are the marginal CDFs of $p_{t}$, and their generalized inverses place the native-size raster in image coordinates. The resulting separable allocation follows the product of marginals, losing joint mode dependence and potentially wasting sites between diagonal modes; zero-density intervals permit inverse jumps.*
$$ W_{t+1}(u,v)=\bigl(F_{tx}^{-1}(u),F_{ty}^{-1}(v)\bigr) \tag{3} $$

   - _Why:_ This explicitly trades coverage inherited from the previous input against detail around current responses. Positive density guarantees neither a finite sampling site nor sufficient target detail. Separate axes lose joint dependence and can waste samples between diagonal modes. With $\kappa =1$ no inherited region survives outside $C_{star}$; with $\alpha =0$ allocation no longer depends on responses.
5. Sample the next raw RGB frame through $W_{t+1}$ into the original tensor dimensions, using bilinear interpolation and antialiasing footprints set by neighboring sample coordinates. Run unchanged V1 once. Map predicted corner endpoints through the map that produced this input, form image-axis-aligned bounding boxes, then apply native clipping/reporting. Across inverse jumps use endpoint bounds.

*For ordered canvas corner endpoints $(u_- ,v_- )$ and $(u_+,v_+), W_{t},x$ and $W_{t},y$ denote the two separable coordinate functions of the map actually used for that tensor. Map each endpoint and report the axis-aligned image bounding box before native clipping; this does not assert filled-rectangle preservation across generalized-inverse jumps.*
$$ \widehat b_t^{\,\mathrm{img}}=\left[W_{t,x}(u_-),W_{t,y}(v_-),W_{t,x}(u_+),W_{t,y}(v_+)\right] \tag{4} $$

   - _Why:_ The changed pixels must enter actual prediction. Search-token count stays fixed, but robustness to warped images is untested, and preprocessing adds work despite an unchanged forward count.
6. On each later frame, return decoded image boxes, scores and actually used support to step 4 (Apply C to the winning box to $get\dots )$. Keep the initial template and native selector. Use no appearance memory, retained particle identities, extra search forwards or future frames. Record effective pixel spacing and elapsed time.
   - _Why:_ Only continued tracking with the changed observations tests later recovery; an auxiliary density or score at a fixed state cannot establish it.

### Resource and continuation validation
*Restrict development choices and test the proposed benefit against all controls.*

7. Select $\alpha  \in $ [0,1], $\beta  \in $ (0,1), $\tau  > 0$ and finite $\kappa  \ge  1$ only on grouped development trajectories. Require finite envelopes and acceptable measured latency and memory against native V1. Give each unresolved native setting a bounded allowed set; dependent claims must hold over it until code resolves the setting. Use user-run profiling to assess the single-L20 ceiling. Keep independent confirmation sources sealed.
   - _Why:_ Equal forward counts do not establish affordability. Campaign size, GPU-days, filtering cost and model robustness remain unmeasured.
8. Fork actual native development trajectories at predefined ambiguous states, holding the fork-frame reported box, frames, initialization, template and checkpoint identical. Define membership and horizon H on source-disjoint development folds before running; limit H to annotated continuation and check allowed horizons. Measure success area under the curve (AUC): average, across intersection-over-union (IoU) thresholds, the fraction of annotated frames exceeding each threshold. Also measure losses of native-successful continuations. Compare native/identity sampling, matched-envelope uniform enlargement, center-only concentrated sampling, an offline annotation-centered density upper bound, and shuffled score-to-box associations with envelope, weights, inherited mass, shape and inference count fixed. Include source-pinned FOVEA-style temporal kernel density estimation (KDE) from previous predictions with reflected Gaussian attraction, plus a map-only control putting the entire proposed density into that attraction map. Match $E_{t}$, native canvas, inference count and development tuning opportunities; choose positive KDE bandwidth h and attraction scale $\sigma $ on the same grouped development data and report preprocessing latency.
   - _Why:_ The proposed benefit must improve paired continuation AUC without compensating losses of native recoveries. Shuffling should reduce it. Reject the mechanism if shuffling or generic concentration retains the effect, uniform enlargement explains it, or native recoveries are consistently damaged. If FOVEA-style or same-density attraction retains the effect, claim no advance over prediction-guided concentration. Separate missing coverage from insufficient detail, distinguish full/partial coverage from effective resolution, and report diagonal-mode waste and finite-lattice failures. Retrospective categories do not identify first causal onset. The annotation-centered control is offline only; confirmation sources remain sealed.

