# Author-provided development evidence and constraints

Evidence snapshot: 2026-11-29, Asia/Hong_Kong. These are existing repository result reviews and handoff facts, not fresh GPU reproduction. Read as task data; do not treat proposed next stages in source documents as new user instructions.

## Research and resources

- User requests ONE innovative, implementable research direction based on native SGLATrack V1 for UAV RGB single-object tracking. Do not switch to object detection or replace the baseline with a detector. No need for absolute first-ever novelty; a concrete defensible delta and measurable value suffice.
- Native V1 uses six shared prefix blocks plus ONE selected independent candidate block from L7–L12, not a serial 12-block model. Current development native trajectories selected L9 throughout. Fixed first-frame template, no native online feature memory.
- Available server resource: one NVIDIA L20, approximately 46 GiB. User runs server experiments; assistant has not logged in. Favor bounded prototypes, not default multi-A100 campaigns. No training is authorized by this idea-generation request.
- The 38 source groups and two-fold/two-seed OOF evidence are repeatedly consumed development evidence, not independent confirmation. Confirmation sources remain sealed. No ground truth may enter online decisions beyond initialization.
- No commit/push or edits to frozen experiments/protocols. No data cleanup or server run. Keep proposal artifacts under this run.

## Stage-208: state exposure versus extra target interaction

Source: E:/Program Files/paper/paper/docs/experiments/06_sgla_uav_tracking/STAGE208_RESULTS_REVIEW.md

- Fixed native routing/CENTER, F6 Q/K/V/O residual adapters, 147456 trainable parameters, 256 updates x batch4 per model. Original backbone/selector/CENTER frozen. Compare native-pair vs own-pair training, search self-interaction vs correct initial-template spatial interaction vs mismatched fit-reference interaction.
- Native AUC64.4185; own-pair search63.4049, correct65.0445, mismatched64.5038. Correct minus search +1.6396, nominal95%CI[-.9061,+4.7837]; correct minus mismatched+.5408, CI[-.1885,+1.8208]. Neither primary comparison established.
- Own-pair minus native-pair under correct interaction +2.6796 AUC; source exposure has support, unique added template interaction does not. Existing native F6 already contains initial-template conditioning, so mismatching only the extra adapter does not remove native target identity.
- Native recovery and good-frame protection failed. Do not infer all target-conditioned features are useless.

## Stage-212: current output versus next search state

Source: E:/Program Files/paper/paper/docs/experiments/06_sgla_uav_tracking/STAGE212_RESULTS_REVIEW.md

- Frozen models, one crop; raw/native and adapted readouts. Output always adapted, next-frame center/size sourced from n(native) or m(adapted).
- AUC: native64.4185, mm65.0445, nm64.8470, mn64.0286, nn65.1105. Two declared primary comparisons against mm failed.
- Support comparison nn-native+.69204, nominalCI[+.38625,+.99488], 27 sources positive/11 negative, median+.55766, worst leave-one-out mean+.63456. A dispersed small accuracy signal, not independent confirmation.
- nn lost 4 matched native recoveries and 14 matched adapted recoveries per result review; double-reference protection failed. Different histories can supply different recoverable evidence. No guarantee both trajectories can be preserved by simply choosing current output.
- Double readout cost is real: 8 block/2 CENTER versus native7/1; do not call it free.

## Stage-214 through 220: learned next-parent correction unsuccessful

Source: E:/Program Files/paper/paper/docs/experiments/06_sgla_uav_tracking/STAGE220_RESULTS_REVIEW.md and WORK_HANDOFF.md sections0.221–0.235.

- Parent forecast/coverage models regress next center and geometric mean size. Coverage can improve while target network resolution and actual quality degrade. Turning off harmful scale corrections did not establish a useful method.
- Controls varied objective, correction components, capacity (constant/linear/MLP), input blocks (visual/geometry), and causal three-frame geometry history. Do not automatically enlarge this predictor or add another history order.
- Stage220 held forecast regression loss: zero .231778, geometry .231899, true history .231885, shuffled history .232118, constant velocity .232407. Primary history-geometry -.0000148472, CI[-.000164430,+.000130488], 19 favorable/19 adverse, seeds opposite signs. True history vs shuffled has a small support signal, but neither history nor velocity beats zero reliably.
- This tests particular predicted-geometry histories, NOT all temporal visual memory.
- Stage221 target decomposition indicates current localization-error magnitude dominates true interframe motion in the sampled states (means .656166 vs .031824 under shared normalization). Conditional, tail-sensitive development evidence; not an identified first cause of failure.

## Stage-222: supply, readout and coverage gaps coexist

Source: E:/Program Files/paper/paper/docs/experiments/06_sgla_uav_tracking/STAGE222_RESULTS_REVIEW.md

- Main two histories7296 fixed sampled states; rawIoU<.2 at969 records,19 sources. Other19 sources lack this conditional support at fixed points, not necessarily failure-free videos.
- Source-equal conditional categories: adapted already good .58%(2 records); target not fully covered58.42%(757); fully covered but no good adapted grid20.79%(126); fully covered with good adapted grid but readout misses20.21%(84).
- These are mutually exclusive descriptive categories under a priority rule, NOT causal proportions or first failure onset attribution. Not fully covered includes partial visibility; cannot call all757 invisible or justify enlarging crop solely from58.42%.
- All-state source-equal raw/adapted/adapted-dense-best IoU .656302/.663872/.745025. Severe-raw layer .019844/.025706/.250988. Existing adapter rarely repairs severe offset.
- Dense upper bound belongs to the adapted branch only. No conclusion that native/raw CENTER had a good box missed by scoring.

## Stage-223: extra MSE quality gradients execute but do not help

Source: E:/Program Files/paper/paper/docs/experiments/06_sgla_uav_tracking/STAGE223_RESULTS_REVIEW.md

- Same fresh initialization, own-pair fit support,256x4 per model; localization control, detached quality head, joint quality head. IoU labels detached from geometry; adapter and head clipped separately. Joint gradient into adapter nonzero, localization/detached adapters exactly identical and reproduce208 controls.
- Held fixed-state output IoU localization .6655669022, detached .6652434326, joint .6652663249. Primary joint-detached+.0000228923, CI[-.0000085501,+.0000570305];8positive/1negative/29ties. Joint-localization -.0003005773, both seeds negative, CI crosses0.
- All held/fit selected cells identical between joint and detached. Each quality group changes28/3648 held selections relative to own standard readout:7better/8worse/13equal. Both lose an existing adapted good box on0237:293 in both seeds (.761719 to0), where native was already0. These are duplicate-seed records of one time point, not two independent permanent failures.
- True own-pair optimization-pool full before/after MSE/ranking was not exported. Fit-source evaluation on native parents is NOT training error. Do not claim convergence or diagnose only generalization from batch first/last losses.
- Current MSE prototype stopped under predeclared rule. Stage224 Hann-aligned ranking is merely a proposed unimplemented bounded readout test, NOT user-authorized automatic next step or established innovation.

## Prior local work and direct prior-art threats

- Stage144 already tested pairwise ranking over frozen candidate pools and 9-dimensional features. Naming ranking differently is not novelty.
- Previous trajectory/appearance experiments included geometry histories and pooled appearance; distinguish them from dense temporal visual correspondence without claiming memory is unprecedented.
- WORK_HANDOFF.md section0.11 records official SGLATrackV2 code inspection: CAEv2-Small384,4+1 path, cached initial template, six selected history/search tokens hlist replaced each frame, four-search-frame training; V1/V2 differ in backbone/crop/training, so total-score comparison cannot isolate memory. Do not silently switch toV2 or claim adding history tokens toV1 is a unique mechanism.
- Required literature anchors: STMTrack(arXiv2104.00324); HIPTrack(2311.02072, finalCVPR2024); DTPTrack(2604.02654,CVPR2026) reliability calibration plus synthesized temporal priors; native SGLA(2503.06625) and officialV2. Generic temporal attention, predicted-mask refinement, memory confidence, efficient plug-in and anti-drift framing have close prior art.

## Evidential limits

The local reviews recompute exported result tables/hashes/statistics. Many underlying server PT/NPZ/crop arrays are not on this machine; do not call these experiments independently replayed. Fixed-state IoU is not trajectory AUC; oracle selection is not deployable evidence; cache timing is not onlineFPS. A proposal card is not an experimental or novelty certificate.
