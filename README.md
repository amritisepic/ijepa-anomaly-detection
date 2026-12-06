# Defect detection with I-JEPA (closed)

I tried to detect factory defects on [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) using I-JEPA, a self-supervised vision model, as the feature extractor. After finding a leak in my own evaluation, I ran a test with its rules fixed in advance, where frozen I-JEPA features scored 3 to 4 points below frozen DINOv2-base on both image AUROC and AUPRO, so I closed the project.

The same test disproved the reason I had first given for shelving it – I-JEPA is more tolerant of shifted images than DINOv2, not less.

Paper-style write-up: [amritisepic.github.io/projects/ijepa-anomaly-detection](https://amritisepic.github.io/projects/ijepa-anomaly-detection/)

![MVTec AD test images with defects outlined](figures/ijepa-defects.jpg)

*MVTec AD test images from screw, grid, carpet, and transistor (CC BY-NC-SA 4.0), modified to outline each defect from its ground-truth mask.*

## Result

Each score is the mean over all 15 MVTec AD categories, using frozen backbones, training-free nearest-neighbor scoring, and one layer per backbone that I chose before the run:

| Backbone (layer) | Image AUROC | AUPRO | Pixel AUROC |
| --- | ---: | ---: | ---: |
| I-JEPA ViT-H/14 (block 21 of 32) | 93.2 | 80.6 | 96.3 |
| DINOv2-base (block 7 of 12) | 96.2 | 84.6 | 95.3 |
| DINOv2-large (block 15 of 24) | 96.5 | 85.7 | 96.0 |

The rule I wrote before the run was to stop if I-JEPA's best layer, chosen with hindsight, trailed DINOv2-base by more than 1 point of image AUROC and more than 2 points of AUPRO. Its best layers reached 93.2 and 80.9, gaps of 3.1 and 3.7, so the verdict was to stop.

![Per-category gap between I-JEPA and DINOv2-base](figures/gap_chart.png)

The loss is concentrated in textures, where I-JEPA is 7.0 image AUROC and 14.2 AUPRO points behind on average over the 5 texture categories, while on the 10 object categories it is within about a point. On `screw` it wins by a wide margin, with 77.9 AUPRO against 16.6.

![Accuracy lost under half-patch shifts](figures/shift_chart.png)

When I shifted every test image by half a patch (7 px at 224 px), I-JEPA lost 5.1 image AUROC points on average, against 10.2 for DINOv2-base and 11.2 for DINOv2-large.

## How I got here

1. **First pipeline** ([`notebooks/pipeline_predictor_june2026.ipynb`](notebooks/pipeline_predictor_june2026.ipynb)). I paired the frozen I-JEPA ViT-H/14 encoder with a trained 24.1M-parameter transformer predictor, pretrained on all 15 categories and fine-tuned per category with the top 6 encoder blocks unfrozen. It fused features from blocks 18 and 31 and scored images with a learned combination of six prediction-error statistics, taking 388 ms per image with coarse-to-fine masking.
2. **The leak.** I fit the final scorer and the layer-fusion weight on the same 35 validation images I then evaluated the pipeline on, and on `transistor` the scorer reported 99.3 AUROC on those images against 97.0 on the test set. Fine-tuning also collapsed the features (effective rank fell from 7.7 to 1.5 of 1,280 on `transistor`), and a training-free nearest-neighbor score on the frozen encoder reached 97.6, beating my trained pipeline's 97.0.
3. **The kill test** ([`notebooks/kill_test_ijepa_vs_dinov2.ipynb`](notebooks/kill_test_ijepa_vs_dinov2.ipynb)). Instead of patching the pipeline, I tested whether the frozen features were competitive at all. I used no training and no validation split, used test labels only for the final metrics, and fixed the layers and decision rule in advance. Before the run, I checked my metric code against scikit-learn and a brute-force AUPRO.

## Lessons

- On my next project, I will test the cheapest decisive question first, as 11 minutes of training-free scoring settled this one.
- I will keep the data a scorer is fit on separate from the data I evaluate it on.
- I will check the stated reason as well as the outcome – my first explanation, that I-JEPA was sensitive to shifted images, was wrong.
- Layer choice matters, as I-JEPA's last block, which my first pipeline used, was its worst (48.9 AUPRO against 80.9 at block 18).

## Reproduce

Open `notebooks/kill_test_ijepa_vs_dinov2.ipynb` in Google Colab with an A100, put MVTec AD at `/content/drive/MyDrive/mvtec_anomaly_detection`, and run all cells. In my run, the layer sweep took 8.1 minutes and the shift test 2.8 minutes. The notebook writes per-category, per-layer results to CSV.

## Files

| Path | Contents |
| --- | --- |
| `notebooks/kill_test_ijepa_vs_dinov2.ipynb` | The decisive test, executed, with all outputs |
| `notebooks/pipeline_predictor_june2026.ipynb` | My first trained-predictor pipeline (June 2026) |
| `results/killtest_results_s224_pool1_ln0_sub1.csv` | Every run: backbone x category x layer (section `main`) and the shift test (section `shift`), with image AUROC (max and top-1%), pixel AUROC, AUPRO, and memory-bank size |
| `results/layer_means_s224_pool1_ln0_sub1.csv` | Mean over categories per backbone and layer |
| `results/per_category_prereg_s224_pool1_ln0_sub1.csv` | Per-category scores at the pre-registered layers |
| `results/translation_drops_s224_pool1_ln0_sub1.csv` | Points lost per backbone and shift |
| `figures/` | Charts above, plus the notebook's own plots |

The CSVs are the notebook's own output from my run, the one shown in the executed notebook.

## Models and data

- I-JEPA: [`facebook/ijepa_vith14_1k`](https://huggingface.co/facebook/ijepa_vith14_1k)
- DINOv2: [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base), [`facebook/dinov2-large`](https://huggingface.co/facebook/dinov2-large)
- MVTec AD is distributed by MVTec under CC BY-NC-SA 4.0 and is not included here.
