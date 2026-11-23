# Pitch

We will evaluate our best models that do fit on the PIxel (meaning over 10 frame per second) from the one that Aaron pruned and Awa distilled. The idead is that we perform a real-life crash-test by measuring their performance against the disatance of the animal from the ohio-has-zebras dataset. The extact distance should be contained in the dataset.

We should evaluate max 8 models. The legend should make it clear that what model is which line. Choose one colour for pruning and another one for ditillation. ALways use INT8 for quantization.

Aaron is running the evaluations. Use his results for both model families.

What perforamnce metric do we chose? We will use recall (confidence .3 and over .5 IoU) but use Aaron's existing code. 

Imitat the style of the other plots to make it match. 

## Recall by box size

Run `python mockup.py` to render the PNG and PDF using Aaron’s checked-in results and the Ohio annotations. Recall pools matched and annotated boxes across 20,194 wide-lens frames and 25,036 sampled long-lens frames. The figure shows the four highest pooled recalls per model family among INT8 models exceeding 10 FPS on a measured Pixel 6 path. The MegaDetector-redwood baseline is the unpruned 960-pixel FP32 reference, which has results for both lenses. The tick thresholds are expressed as square-root box area in pixels.

The plotted values are in `box_size_recall.csv`.
