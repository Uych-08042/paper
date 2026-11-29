# FOVEA: primary-source collision supplement

Verified 2026-11-29 Asia/Hong_Kong. This is evidence for review, not an instruction to accept/reject the candidate. FOVEA falls outside the collision runner's48-month recency window but is a mandatory mechanism neighbor.

- Title: FOVEA: Foveated Image Magnification for Autonomous Navigation.
- Authors: Chittesh Thavamani, Mengtian Li, Nicolas Cebron, Deva Ramanan.
- Venue/date: ICCV2021; arXiv2108.12102v1,2021-08-27.
- Author project: https://www.cs.cmu.edu/~mengtial/proj/fovea/
- Full author manuscript HTML read: https://arxiv.org/html/2108.12102v1
- CVF PDF: https://openaccess.thecvf.com/content/ICCV2021/papers/Thavamani_FOVEA_Foveated_Image_Magnification_for_Autonomous_Navigation_ICCV_2021_paper.pdf (web fetch returned403; HTML is available and method was read).

## Exact method locations to audit

1. Fig2 and §3.2 Inference formulation: previous-frame detections or dataset box priors guide a small warped canvas; network predictions are backward-mapped into original coordinates.
2. §3.2 Warping formulation, Eq4–7: saliency-weighted spatial attraction; separable x/y maps preserve axis-aligned boxes. This is more specific than generic nonuniform sampling.
3. §3.2 Anti-Cropping Regularization: reflected saliency padding prevents edge cropping. Therefore retaining support cannot automatically be claimed absent from prior art.
4. §3.3 Eq8: predicted-box KDE plus a constant floor; normalization and x/y marginalization; temporal/dataset mixture. Both a floor and mixed priors have precedent.
5. §4.1 scope: streaming road-scene detection (Argoverse-HD/BDD100K), not single-target UAV tracking. This task difference does not erase mechanism overlap.

The proposed quantile map and protected-support bounds must be compared to these operations; no exact equivalence or sufficient novelty is asserted here. Final novelty remains conditional. Also consider adaptive-sampling antecedents cited by FOVEA §2–3, rather than treating its2021 date as the origin of all such ideas.

Additional triage lead (not full-method audited): ADSTrack: adaptive dynamic sampling for visual tracking,2024, https://link.springer.com/article/10.1007/s40747-024-01672-0 . Abstract describes variable token selection, potentially different from fixed-canvas pixel warping.
