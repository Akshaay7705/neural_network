# MNIST C++17 MLP run report

## Dataset and configuration

Loaded the MNIST IDX files the user added. The loader read 60,000 training images and 10,000 test images, normalized pixel bytes into `[0,1]`, and used 54,000 examples for training and 6,000 for validation. Test-set scoring was deferred until the final evaluation phase, after all main and ablation training runs had finished. No test metrics were used to choose settings.

Main configuration: 784-128-64-10, Adam, learning rate `1e-3`, batch size 64, 15 epochs, seed 123, no dropout or weight decay. Reported final metrics use the final epoch weights. This is a single-seed run.

## Correctness checks

The program ran these checks before training, and all passed:

- Double central-difference gradient check, epsilon `1e-5`: layer 1 max relative error `1.411519997e-10`; layer 2 `2.114652077e-11`.
- Softmax on large logits: row sums normalized and all outputs finite.
- XOR 2-4-1: 4/4 correct.
- 32-sample overfit check: 100% training accuracy after 120 epochs.

The full actual console output, including all epoch rows and ablations, is in [terminal_output.txt](terminal_output.txt). The earlier synthetic fallback run is retained in [terminal_output_synthetic.txt](terminal_output_synthetic.txt).

## Main training results

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Time (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.133920 | 0.960111 | 0.119717 | 0.967333 | 15.583766 |
| 2 | 0.080998 | 0.976407 | 0.094179 | 0.969833 | 12.540847 |
| 3 | 0.060372 | 0.981278 | 0.078508 | 0.977500 | 13.018827 |
| 4 | 0.050897 | 0.984370 | 0.084030 | 0.973500 | 12.755383 |
| 5 | 0.050691 | 0.983259 | 0.109038 | 0.968000 | 14.198314 |
| 6 | 0.024984 | 0.992741 | 0.072888 | 0.978833 | 14.044949 |
| 7 | 0.021002 | 0.993556 | 0.076062 | 0.979500 | 11.873041 |
| 8 | 0.014832 | 0.995759 | 0.075087 | 0.977667 | 11.718896 |
| 9 | 0.014257 | 0.995444 | 0.086454 | 0.977833 | 14.377890 |
| 10 | 0.011493 | 0.996593 | 0.076155 | 0.980500 | 11.605428 |
| 11 | 0.010680 | 0.996296 | 0.089386 | 0.979500 | 11.539351 |
| 12 | 0.014518 | 0.995370 | 0.096398 | 0.975500 | 11.775319 |
| 13 | 0.012401 | 0.995815 | 0.098511 | 0.977333 | 11.535327 |
| 14 | 0.005098 | 0.998463 | 0.082683 | **0.981500** | 11.982282 |
| 15 | 0.008113 | 0.997333 | 0.092264 | 0.981000 | 11.800544 |

The final model test loss was **0.110243** and test accuracy was **0.977200** (9,772/10,000). Main training time was **190.350164 s**, averaging **12.690011 s per epoch**. Inference throughput on the 10,000-image test set was **64,862.410611 samples/s**. Total time for the main run plus all ablations was **474.741659 s** (about 7.91 minutes).

### Confusion matrix

Rows are true classes and columns are predicted classes, ordered 0–9:

```text
971 0 0 1 0 0 4 0 3 1
0 1126 1 2 0 1 1 1 3 0
3 1 999 2 2 0 3 6 15 1
0 0 1 991 0 1 0 5 6 6
1 1 5 0 957 0 4 0 1 13
3 0 0 18 0 854 7 0 4 6
3 2 1 2 4 3 940 0 3 0
1 5 7 1 2 0 0 997 6 9
3 0 1 6 5 2 2 4 947 4
2 3 0 3 8 0 1 0 2 990
```

| Class | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0 | 0.983789 | 0.990816 | 0.987290 |
| 1 | 0.989455 | 0.992070 | 0.990761 |
| 2 | 0.984236 | 0.968023 | 0.976063 |
| 3 | 0.965887 | 0.981188 | 0.973477 |
| 4 | 0.978528 | 0.974542 | 0.976531 |
| 5 | 0.991870 | 0.957399 | 0.974330 |
| 6 | 0.977131 | 0.981211 | 0.979167 |
| 7 | 0.984205 | 0.969844 | 0.976972 |
| 8 | 0.956566 | 0.972279 | 0.964358 |
| 9 | 0.961165 | 0.981169 | 0.971064 |
| **Macro average** | **0.977283** | **0.976854** | **0.977001** |

### Ten most confident errors

Index is the zero-based position in the MNIST test IDX file. Confidence is the predicted-class softmax probability.

| Index | True | Predicted | Confidence |
|---:|---:|---:|---:|
| 3520 | 6 | 4 | 1.000000 |
| 445 | 6 | 0 | 0.999996 |
| 1549 | 4 | 6 | 0.999995 |
| 9729 | 5 | 6 | 0.999992 |
| 2654 | 6 | 1 | 0.999991 |
| 8522 | 8 | 6 | 0.999990 |
| 7216 | 0 | 3 | 0.999986 |
| 9009 | 7 | 2 | 0.999985 |
| 3808 | 7 | 8 | 0.999967 |
| 4176 | 2 | 7 | 0.999959 |

## Ablations

Each ablation ran for two epochs with one seed. Training and validation used the MNIST train/validation partitions above. The test scores were computed only in the final evaluation phase after every configuration finished training. The primary configuration was specified in advance; these results were not used to tune it. Times are ablation training wall-clock seconds.

| Configuration | Validation accuracy | Test accuracy | Time (s) |
|---|---:|---:|---:|
| Baseline, no regularization | 0.969833 | 0.968600 | 21.386316 |
| SGD + momentum | 0.926167 | 0.914100 | 18.076968 |
| Adam | 0.969833 | 0.968600 | 21.250569 |
| Learning rate 1e-1 | 0.699833 | 0.695200 | 21.195726 |
| Learning rate 1e-2 | 0.968833 | 0.963700 | 21.102677 |
| Learning rate 1e-3 | 0.969833 | 0.968600 | 21.831271 |
| Learning rate 1e-4 | 0.944833 | 0.930100 | 21.461576 |
| Hidden size 32 | 0.952667 | 0.940800 | 3.453311 |
| Hidden size 128 | 0.971167 | 0.965000 | 20.377061 |
| Hidden size 256 | 0.972000 | 0.970000 | 38.149764 |
| One hidden layer (64) | 0.962667 | 0.954700 | 10.517647 |
| Two hidden layers (64, 64) | 0.968000 | 0.963000 | 11.105291 |
| Three hidden layers (64, 64, 64) | 0.969000 | 0.962900 | 11.629895 |
| Dropout 0.2 | 0.972667 | 0.966400 | 21.523460 |
| Weight decay 1e-4 | 0.971167 | 0.968800 | 21.329963 |

Only one seed was used, so the ablations have no mean or standard deviation. Each is a short two-epoch comparison and should be read as directional evidence, not a robust ranking.

## Build, files, and rerunning

The self-contained C++17 implementation uses STL only. It compiles cleanly with `g++ -O2 -std=c++17 -Wall -Wextra`; see [build_output.txt](build_output.txt). Run from this folder with:

```sh
make
./nn
```

The four uncompressed IDX files used for this run are included under `data/`. The program writes [training_curves.csv](training_curves.csv) with columns `epoch,train_loss,val_loss,train_acc,val_acc`.

## Limitations and next improvements

This is a single seed and a basic fully-connected MLP; the 97.72% test accuracy is a measured result from this run, not a guarantee. The high-confidence errors show that softmax confidence is not calibrated. The ablations use only two epochs and one seed.

Ranked next improvements:

1. Add best-validation-epoch checkpoint selection and calibration evaluation, then report the selected checkpoint once on the test set.
2. Repeat the main run and ablations with at least three seeds and summarize mean and standard deviation.
3. Compare a small convolutional network or add augmentation such as small translations; these are likely to improve image-specific generalization over a plain MLP.
