# Quality pass: `vision` track

File: `content_src/vision.py` (id prefix `vis-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/vision.py` reports **50 items, 21 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 41 | 50 (limit 33-55) |
| code | 16 (39%) | 21 (42%) |
| recall | 15 | 16 |
| math | 5 | 7 |
| intuition | 3 | 3 |
| puzzle | 2 | 3 |

- All 41 existing items kept with their ids unchanged. None scored below 18 and none had N <= 2. 9 added, each scoring 19-23.
- 1 kept item had a factual error fixed (vis-byol-collapse).
- The existing set was strong on SSL, CLIP/VLMs, detection and multi-view geometry. The gaps were:
  - dense-prediction mechanics (upsampling, segmentation metrics);
  - detection losses;
  - motion (optical flow had no items);
  - depth estimation (no items);
  - modern CNN design;
  - contrastive-learning theory.

## Counts by concept

| concept | before | after | added |
|---|---|---|---|
| CNNs & ResNets | 6 | 7 | vis-efficient-cnns |
| Vision Transformers | 3 | 3 | |
| Self-supervised learning | 8 | 9 | vis-alignment-uniformity |
| CLIP & VLMs | 5 | 5 | |
| Detection | 6 | 7 | vis-focal-loss |
| Segmentation | 2 | 4 | vis-transposed-conv, vis-segmentation-miou |
| Multi-view geometry | 7 | 7 | |
| Depth estimation (new) | - | 2 | vis-depth-ssi-loss, vis-stereo-depth-error |
| Neural rendering | 2 | 2 | |
| Pose & video | 2 | 2 | |
| Motion & optical flow (new) | - | 2 | vis-lucas-kanade, vis-optical-flow |

Every concept has at least 2 items. The important ones (SSL, detection, CNNs, multi-view, CLIP/VLMs, segmentation) have 4 or more.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | Stanford CS231n 2025 assignment 2 https://cs231n.github.io/assignments2025/assignment2/ | BN, dropout, CNN layers, PyTorch CIFAR, RNN captioning. All dl-owned or dated |
| S2 | Stanford CS231n 2025 assignment 3 https://cs231n.github.io/assignments2025/assignment3/ | transformer captioning, SSL, DDPM, CLIP and DINO. Confirms existing coverage |
| S3 | Stanford CS231A course notes, optical and scene flow https://stanford.edu/class/cs231a/course_notes/09-optical-flow.pdf | brightness constancy, aperture problem, Lucas-Kanade least squares, motion field vs optical flow |
| S4 | Stanford CS231A course notes, epipolar geometry https://stanford.edu/class/cs231a/course_notes/03-epipolar-geometry.pdf | confirms epipolar/stereo coverage |
| S5 | UBC CPSC 425 Assignment 5 (stereo and optical flow) https://www.cs.ubc.ca/~lsigal/425_2025W2/Assignment5.html | SSD/NCC block matching, disparity maps, end-point error, LK |
| S6 | devinterview-io computer-vision interview questions https://github.com/devinterview-io/computer-vision-interview-questions | 15 fundamentals questions; relevance calibration (mostly low R) |
| S7 | Lilian Weng, "Contrastive representation learning" https://lilianweng.github.io/posts/2021-05-31-contrastive/ | losses (triplet, N-pair, NCE, InfoNCE), hard-negative mining, Barlow Twins, SwAV, SupCon; the Wang & Isola setup |
| S8 | hengkiardo/MLQuestions (search result only) https://github.com/hengkiardo/MLQuestions | "implement NMS efficiently": relevance signal only |
| S9 | Papers (arXiv abstract pages fetched to confirm ids): FCN 1411.4038, RetinaNet 1708.02002, conv arithmetic 1603.07285, MiDaS 1907.01341, Eigen 1406.2283, MobileNetV2 1801.04381, EfficientNet 1905.11946, ConvNeXt 2201.03545, SE 1709.01507, RAFT 2003.12039, FlowNet 1504.06852, PWC-Net 1709.02371, SimSiam 2011.10566 (PDF text read for the fix), alignment/uniformity 2005.10242, Depth Anything 2401.10891 | claims in new items and the SimSiam fix |
| S10 | Distill, "Deconvolution and checkerboard artifacts" https://distill.pub/2016/deconv-checkerboard/ | checkerboard mechanism and fixes |

Tried without yield:
- MIT 6.8300 problem sets (OCW page 404; course psets behind Canvas).
- CS231A PS4 (the URL serves HTML, not the PDF).
- opencv.org interview list (HTTP 403).

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| vis-conv-layer-stats | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| vis-receptive-field-calc | code | 4 | 3 | 5 | 3 | 5 | 20 | keep (N 3: dl-receptive-field, see cross-track) |
| vis-resnet-basic-block | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| vis-shift-equivariance | code | 3 | 4 | 5 | 4 | 5 | 21 | keep |
| vis-cnn-equivariance-invariance | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| vis-resnet-design | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| vis-vit-patch-embed | code | 5 | 2 | 5 | 4 | 5 | 21 | keep |
| vis-vit-deit-swin | recall | 5 | 3 | 4 | 4 | 4 | 20 | keep |
| vis-vit-resolution-flops | puzzle | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| vis-simclr-nt-xent | code | 5 | 3 | 5 | 3 | 5 | 21 | keep (N 3: dl-infonce) |
| vis-mae-masking-loss | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| vis-dino-loss-centering | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| vis-simclr-findings | recall | 5 | 3 | 4 | 3 | 5 | 20 | keep (twin of vis-simclr-nt-xent) |
| vis-invent-moco | intuition | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| vis-byol-collapse | intuition | 4 | 5 | 4 | 5 | 3 | 21 | keep, **fixed** (K 3 -> 5) |
| vis-dino-dinov2 | recall | 4 | 4 | 4 | 3 | 4 | 19 | keep (twin of vis-dino-loss-centering) |
| vis-mae-beit | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| vis-clip-zero-shot | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| vis-clip-training-failures | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| vis-siglip-loss | math | 4 | 4 | 4 | 5 | 5 | 22 | keep |
| vis-vlm-architectures | recall | 5 | 4 | 4 | 5 | 4 | 22 | keep |
| vis-visual-tokenization | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| vis-box-iou-giou | code | 5 | 2 | 5 | 5 | 5 | 22 | keep |
| vis-nms | code | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| vis-average-precision | code | 5 | 4 | 5 | 5 | 5 | 24 | keep |
| vis-detection-families | recall | 5 | 3 | 4 | 4 | 4 | 20 | keep |
| vis-detr-hungarian-loss | math | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| vis-invent-fpn | intuition | 4 | 3 | 4 | 5 | 5 | 21 | keep |
| vis-bilinear-sample | code | 4 | 3 | 5 | 5 | 5 | 22 | keep |
| vis-segmentation-unet-maskrcnn-sam | recall | 5 | 3 | 3 | 5 | 4 | 20 | keep |
| vis-pinhole-projection | code | 4 | 2 | 5 | 5 | 5 | 21 | keep |
| vis-triangulation-dlt | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| vis-homography-dlt | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| vis-epipolar-geometry | math | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| vis-homography-panorama | math | 3 | 4 | 4 | 4 | 5 | 20 | keep |
| vis-sfm-pipeline | recall | 4 | 3 | 4 | 5 | 4 | 20 | keep |
| vis-ransac-iterations | puzzle | 3 | 2 | 5 | 3 | 5 | 18 | keep (the formula also appears in vis-homography-dlt's answer) |
| vis-nerf-volume-rendering | math | 5 | 4 | 4 | 5 | 5 | 23 | keep |
| vis-gaussian-splatting | recall | 5 | 3 | 4 | 5 | 4 | 21 | keep |
| vis-pose-heatmaps-smpl | recall | 3 | 3 | 3 | 5 | 4 | 18 | keep (four sub-questions in one prompt; C 3) |
| vis-video-models | recall | 3 | 3 | 4 | 5 | 4 | 19 | keep |

Code/concept twins kept on purpose: SimCLR, DINO and MAE (code + recall each), shift equivariance (code + recall). New twins: vis-lucas-kanade / vis-optical-flow.

## Judge: web candidates (64 collected, 9 added)

"dup" means an existing item covers it. "xtrack" means another track owns it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| V01 | BatchNorm forward/backward | S1 | 5 | 3 | 5 | 1 | 5 | 19 | xtrack (dl-batchnorm-*) |
| V02 | Dropout train/test scaling | S1 | 4 | 2 | 5 | 1 | 5 | 17 | xtrack (dl) |
| V03 | Naive conv forward/backward | S1 | 4 | 3 | 5 | 1 | 5 | 18 | xtrack (dl-conv2d-forward) |
| V04 | Max-pool backward | S1 | 3 | 2 | 5 | 1 | 5 | 16 | xtrack (dl-maxpool-fwd-bwd) |
| V05 | Spatial BN / GroupNorm | S1 | 3 | 3 | 5 | 1 | 5 | 17 | xtrack (dl) |
| V06 | RNN image captioning | S1 | 2 | 2 | 4 | 4 | 5 | 17 | reject (dated) |
| V07 | Transformer captioning | S2 | 3 | 2 | 3 | 3 | 4 | 15 | reject (covered by VLM items) |
| V08 | SimCLR SSL pipeline | S2 | 5 | 3 | 5 | 1 | 5 | 19 | dup vis-simclr-* |
| V09 | DDPM implementation | S2 | 5 | 3 | 5 | 1 | 5 | 19 | xtrack (generative) |
| V10 | CLIP and DINO implementation | S2 | 5 | 3 | 5 | 1 | 5 | 19 | dup vis-clip-*, vis-dino-* |
| V11 | Derive the flow constraint, aperture problem, LK, pyramids, RAFT | S3, S5 | 3 | 4 | 4 | 5 | 5 | 21 | **add** vis-optical-flow |
| V12 | Implement LK for a window with the aperture check | S3, S5 | 3 | 4 | 5 | 5 | 5 | 22 | **add** vis-lucas-kanade |
| V13 | Normal flow / aperture problem alone | S3 | 3 | 3 | 4 | 2 | 5 | 17 | merged into V11 |
| V14 | Horn-Schunck smoothness | S3 | 2 | 3 | 4 | 4 | 4 | 17 | folded into V11 |
| V15 | Motion field vs optical flow (rotating sphere) | S3 | 2 | 2 | 4 | 4 | 5 | 17 | reject |
| V16 | Scene flow | S3 | 2 | 3 | 3 | 5 | 3 | 16 | reject |
| V17 | Epipolar constraint | S4 | 4 | 4 | 4 | 1 | 5 | 18 | dup vis-epipolar-geometry |
| V18 | SSD/NCC block-matching disparity (code) | S5 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| V19 | End-point error | S5 | 2 | 1 | 5 | 3 | 5 | 16 | folded into V11 |
| V20 | Depth from disparity and its error growth | S5, S4 | 3 | 3 | 5 | 3 | 5 | 19 | **add** vis-stereo-depth-error |
| V21 | SIFT pipeline | S6 | 2 | 3 | 3 | 4 | 4 | 16 | reject (low R for research labs) |
| V22 | Edge detection (Sobel/Canny) | S6 | 2 | 2 | 4 | 5 | 5 | 18 | reject |
| V23 | Why augmentation helps | S6 | 3 | 2 | 3 | 3 | 4 | 15 | reject |
| V24 | Mixup/CutMix implementation | S6, S7 | 3 | 2 | 5 | 3 | 5 | 18 | reject (recipes covered in DeiT/ConvNeXt answers) |
| V25 | Color spaces | S6 | 1 | 1 | 4 | 5 | 5 | 16 | reject |
| V26 | Denoising filters | S6 | 1 | 2 | 4 | 5 | 5 | 17 | reject |
| V27 | Effect of image resizing | S6 | 2 | 2 | 3 | 3 | 4 | 14 | reject |
| V28 | Role of CNNs | S6 | 4 | 1 | 3 | 1 | 5 | 14 | dup |
| V29 | Segmentation types | S6 | 4 | 1 | 4 | 1 | 5 | 15 | dup vis-segmentation-unet-maskrcnn-sam |
| V30 | Feature descriptors | S6 | 2 | 2 | 3 | 3 | 4 | 14 | reject |
| V31 | Depth perception in CV | S6 | 2 | 2 | 2 | 4 | 4 | 14 | reject (replaced by V32) |
| V32 | Monocular depth: scale/shift-invariant losses (code) | S9 MiDaS, Eigen | 3 | 4 | 5 | 5 | 5 | 22 | **add** vis-depth-ssi-loss |
| V33 | Harris corner response (code) | S3 | 3 | 3 | 5 | 3 | 5 | 19 | reject (same structure tensor as V12; folded into its answer) |
| V34 | Triplet loss with batch-hard mining | S7 | 3 | 3 | 5 | 4 | 5 | 20 | xtrack (generic metric-learning loss -> dl Losses) |
| V35 | Lifted structured / N-pair loss | S7 | 2 | 3 | 4 | 3 | 4 | 16 | reject |
| V36 | NCE | S7 | 3 | 3 | 4 | 2 | 4 | 16 | xtrack (dl/probability) |
| V37 | Hard-negative mining and debiased contrastive loss | S7 | 3 | 4 | 3 | 4 | 3 | 17 | reject |
| V38 | Barlow Twins loss (code) | S7 | 3 | 3 | 5 | 3 | 5 | 19 | reject (SSL already 9 items; named in vis-byol-collapse) |
| V39 | SwAV / DeepCluster (Sinkhorn) | S7 | 3 | 4 | 3 | 4 | 3 | 17 | reject |
| V40 | Supervised contrastive (SupCon) | S7 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| V41 | Alignment and uniformity; InfoNCE decomposition | S7, S9 | 4 | 5 | 4 | 5 | 4 | 22 | **add** vis-alignment-uniformity |
| V42 | CURL (contrastive RL) | S7 | 2 | 2 | 3 | 4 | 4 | 15 | reject |
| V43 | Instance discrimination with a memory bank | S7 | 3 | 3 | 4 | 1 | 4 | 15 | dup vis-invent-moco |
| V44 | Efficient NMS | S8 | 5 | 3 | 5 | 1 | 5 | 19 | dup vis-nms |
| V45 | Transposed conv, output size, checkerboard (code) | S9 conv arithmetic, S10 | 4 | 4 | 5 | 5 | 5 | 23 | **add** vis-transposed-conv |
| V46 | mIoU from a confusion matrix (code) | S9 FCN | 4 | 3 | 5 | 5 | 5 | 22 | **add** vis-segmentation-miou |
| V47 | Focal loss (code) | S9 RetinaNet | 5 | 3 | 5 | 4 | 5 | 22 | **add** vis-focal-loss |
| V48 | Box delta encoding/decoding (code) | S9 Faster R-CNN | 3 | 2 | 5 | 3 | 5 | 18 | reject |
| V49 | MobileNetV2 / SE / EfficientNet / ConvNeXt | S9 | 4 | 3 | 4 | 4 | 4 | 19 | **add** vis-efficient-cnns |
| V50 | Swin shifted-window attention mask (code) | S9 Swin | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| V51 | ViT registers / attention artifacts | S9 | 3 | 3 | 4 | 2 | 4 | 16 | dup (tf-attention-sinks mentions registers) |
| V52 | I-JEPA latent prediction | S9 | 4 | 3 | 4 | 3 | 4 | 18 | reject |
| V53 | Open-vocabulary detection (OWL-ViT, Grounding DINO) | S9 | 3 | 3 | 3 | 5 | 3 | 17 | reject |
| V54 | Mask classification (MaskFormer/Mask2Former) | S9 | 3 | 4 | 3 | 5 | 3 | 18 | reject |
| V55 | Dice / Lovász losses | S9 FCN | 3 | 3 | 4 | 3 | 4 | 17 | folded into vis-segmentation-miou |
| V56 | NeRF compositing + inverse-CDF sampling (code) | S9 NeRF | 4 | 3 | 5 | 2 | 5 | 19 | reject (N 2: vis-nerf-volume-rendering) |
| V57 | Fold BN into conv weights (code) | S1 | 3 | 2 | 5 | 2 | 5 | 17 | reject (in vis-resnet-basic-block) |
| V58 | RAFT architecture | S9 | 3 | 4 | 3 | 4 | 4 | 18 | folded into V11 |
| V59 | DUSt3R pointmaps | S9 | 3 | 4 | 3 | 5 | 3 | 18 | reject |
| V60 | Grad-CAM | S6 | 3 | 3 | 4 | 3 | 4 | 17 | xtrack (interp attribution) |
| V61 | Knowledge distillation for ViTs | S9 DeiT | 3 | 2 | 4 | 2 | 5 | 16 | dup vis-vit-deit-swin |
| V62 | PnP / P3P | S4 | 3 | 3 | 4 | 2 | 4 | 16 | dup vis-sfm-pipeline |
| V63 | 8-point fundamental matrix (code) | S4 | 3 | 3 | 5 | 2 | 5 | 18 | reject (same SVD pattern as vis-homography-dlt; 8-point in vis-epipolar-geometry) |
| V64 | Train the best CIFAR-10 CNN | S1 | 2 | 2 | 2 | 2 | 4 | 12 | reject |

## Removed items

None. Every existing item scored at least 18, and none had N <= 2.

## Merged items

| from | into | what moved |
|---|---|---|
| V13, V14, V19, V58 (web) | vis-optical-flow | normal flow, Horn-Schunck, end-point error, RAFT |
| V33 (web) | vis-lucas-kanade | the structure-tensor eigenvalue criterion is the Shi-Tomasi/Harris test |
| V55 (web) | vis-segmentation-miou | Dice = 2 IoU / (1 + IoU); Dice/Lovász losses |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| vis-transposed-conv | code (medium) | Segmentation | https://arxiv.org/abs/1603.07285 | 23 |
| vis-segmentation-miou | code (easy) | Segmentation | https://arxiv.org/abs/1411.4038 | 22 |
| vis-focal-loss | code (medium) | Detection | https://arxiv.org/abs/1708.02002 | 22 |
| vis-lucas-kanade | code (medium) | Motion & optical flow | https://stanford.edu/class/cs231a/course_notes/09-optical-flow.pdf | 22 |
| vis-alignment-uniformity | math (hard) | Self-supervised learning | https://lilianweng.github.io/posts/2021-05-31-contrastive/ | 22 |
| vis-depth-ssi-loss | code (medium) | Depth estimation | https://arxiv.org/abs/1907.01341 | 22 |
| vis-optical-flow | math | Motion & optical flow | https://stanford.edu/class/cs231a/course_notes/09-optical-flow.pdf | 21 |
| vis-efficient-cnns | recall | CNNs & ResNets | https://arxiv.org/abs/2201.03545 | 19 |
| vis-stereo-depth-error | puzzle | Depth estimation | https://www.cs.ubc.ca/~lsigal/425_2025W2/Assignment5.html | 19 |

Every added item has a `source` field. Link chips point to arXiv abstracts, the CS231A notes PDF, Distill and Lilian Weng's post. The UBC per-term course page appears only as `source`, with no link chip.

**Code-item tests and mutation testing.** Each new code item has 2 visible and 4-6 hidden tests. Expected values come from independent computations:

| item | how the expected values were obtained |
|---|---|
| vis-transposed-conv | hand-computed examples (block upsampling, a 1×2 case, the padded crop, the `[1,1,2,1,2,1,1]` checkerboard overlap); a separate gather-form loop reference; an **adjoint identity** $\langle\mathrm{conv}(z), x\rangle = \langle z, \mathrm{conv}^\top(x)\rangle$ against a loop `conv2d` reference, with stride, padding and output_padding |
| vis-segmentation-miou | hand-computed confusion matrices (an absent class gives nan, a predicted-only class gives 0, ignore pixels, dataset-level accumulation); a pure-Python loop reference on random multi-image data |
| vis-focal-loss | hand values ($0.0625\log 2$; plain BCE at $\gamma = 0$; 1000 at $\lvert x\rvert = 1000$); a scalar reference that computes $p = \sigma(x)$ directly (a different formulation) |
| vis-lucas-kanade | the quadratic-image case solved by hand (exact flow, $\lambda_{\min} = 200$); a degenerate ramp and a flat image (aperture: nan); an `lstsq` reference on per-pixel stacked equations; an analytic sub-pixel shift of Gaussian blobs recovered to within 0.05 px |
| vis-depth-ssi-loss | an exact affine relation; a constant prediction (degenerate system); an `lstsq` reference; masked-out garbage values; a hand-computed scale-invariant log loss of $16/9$ |

Planted bugs (every one fails at least one test):

| item | planted bug | failing tests |
|---|---|---|
| vis-transposed-conv | assign instead of accumulate | 1, 3, 4, 5 |
| vis-transposed-conv | output_padding ignored | 4, 7 |
| vis-transposed-conv | padding cropped only at bottom/right | 2, 4, 5, 6 |
| vis-transposed-conv | Conv2d weight layout `(C_out, C_in)` | 4, 5, 6 |
| vis-segmentation-miou | mean of per-image mIoU | 2, 3 |
| vis-segmentation-miou | absent classes counted as 0 | 1, 4, 5 |
| vis-segmentation-miou | ignore label clipped into a class instead of removed | 0, 1, 3, 5 |
| vis-focal-loss | mean over all elements instead of /num_pos | 1-5 |
| vis-focal-loss | $(1-p)^\gamma$ instead of $(1-p_t)^\gamma$ | 2-5 |
| vis-focal-loss | $\alpha$ applied to both classes | 2, 3 |
| vis-focal-loss | naive `log(sigmoid)` | 2 |
| vis-lucas-kanade | sign of the temporal term | 0, 2, 3, 4 |
| vis-lucas-kanade | forward differences | 0, 2, 3, 4 |
| vis-lucas-kanade | no aperture check (`lstsq`) | 1, 5 |
| vis-lucas-kanade | u/v swapped | 0, 2, 3, 4 |
| vis-depth-ssi-loss | scale-only fit | 0, 2, 3 |
| vis-depth-ssi-loss | mask ignored in the fit | 2, 3 |
| vis-depth-ssi-loss | second SI term divided by n instead of n² | 1, 5 |

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| vis-byol-collapse | Claimed that fixing SimSiam's predictor at random init "also collapses". The SimSiam paper (2011.10566, Sec. 4.2, Table 1b) says the model "does not work", but "this failure is not about collapsing. The training does not converge". | Now: "a trained predictor (removing it collapses; fixing it at random init also fails, though by non-convergence rather than collapse)". |

All other kept items were spot-checked against their papers. Checked claims:
- SimCLR: >10% gain from pre-head features.
- MoCo: m = 0 fails.
- MAE: 87.8% ViT-H.
- CLIP: 88% on MNIST, 76.2% for ViT-L/14@336, logit-scale clip at 100.
- SigLIP: b = -10, saturation at 32K.
- VLM connectors: LLaVA, BLIP-2 and Flamingo numbers.
- DETR: λ values and the 0.1 weight on the no-object class.
- RANSAC: 1177 / 146 / 72 iterations.
- SMPL dimensions.
- 3DGS: λ = 0.2.
- VideoMAE: 90-95% masking.

No other errors were found.

## Concepts that were missing (now filled)

- **Motion / optical flow**: no item before. Now vis-optical-flow (derivation, aperture problem, LK, pyramids, RAFT) and vis-lucas-kanade (code).
- **Depth estimation**: no monocular or stereo depth item before; only a $Z^2$ remark inside the triangulation answer. Now vis-depth-ssi-loss (MiDaS alignment + Eigen loss) and vis-stereo-depth-error.
- **Dense-prediction mechanics**: Segmentation had only 2 recall/code items and nothing on learned upsampling or metrics. Now vis-transposed-conv and vis-segmentation-miou.
- **Detection losses**: focal loss was named but never derived or implemented. Now vis-focal-loss.
- **Modern and efficient CNN design** (inverted residuals, SE, compound scaling, ConvNeXt): now vis-efficient-cnns.
- **Theory of contrastive learning**: now vis-alignment-uniformity. The MI-bound view stays in dl-infonce.
- Not added, by scope:
  - triplet / metric-learning losses (a generic loss: dl);
  - Grad-CAM (interp);
  - BN, dropout and conv backprop (dl).

## Cross-track duplicates (for the other tracks' passes)

- `dl-receptive-field` (dl, puzzle) vs vis-receptive-field-calc (vision, code with jump/center/dilation). Same recurrence. Neither the brief nor the ownership list names convolution arithmetic. Recommendation: dl keeps the puzzle as a quick check, or drops it since the vision code item subsumes it.
- `dl-depthwise-separable` (dl, math) overlaps vis-conv-layer-stats (grouped/depthwise params and MACs) and the new vis-efficient-cnns, which points to the dl item for the FLOP arithmetic. No action needed.
- `dl-infonce` (dl, code: symmetric CLIP-style InfoNCE) vs vis-simclr-nt-xent (vision, code: NT-Xent over 2N views). The brief gives the InfoNCE loss to dl and SSL methods to vision. They are distinct implementations, so both stay. The dl item's MI-bound paragraph and vis-alignment-uniformity are complementary.
- `dl-attention-vs-conv` (dl) overlaps vis-cnn-equivariance-invariance on translation equivariance. Different focus, so no action is needed.
- `tf-attention-sinks` (transformers) mentions ViT registers. Candidate V51 was rejected as a duplicate.
- `gen-*` (generative) owns diffusion and VAEs. vis-visual-tokenization (VQ tokenizers) stays in vision, and gen-ar-models references it in prose only.
