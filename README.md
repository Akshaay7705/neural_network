# Neural Network from Scratch in C++17 (MNIST)

A fully connected neural network written in C++17 using only the standard library (no ML frameworks). It is trained on MNIST and reaches **97.72% test accuracy** (9,772 of 10,000) with a 784-128-64-10 architecture. The project also covers verifying the implementation (gradient checks and sanity tests) and a set of short ablations.

**Single seed, basic MLP.** The accuracy is a measured result from one run, not a guarantee. See [Limitations](#limitations).

## Results at a glance

| Metric | Value |
|---|---|
| Test accuracy | **97.72%** (9,772 / 10,000) |
| Test loss | 0.1102 |
| Best validation accuracy | 98.15% (epoch 14) |
| Final validation accuracy | 98.10% (epoch 15) |
| Macro precision / recall / F1 | 0.9773 / 0.9769 / 0.9770 |
| Training time (15 epochs) | 190.4 s (about 12.7 s per epoch) |
| Inference throughput | about 64,900 samples/s on the 10,000-image test set |

Reported metrics use the final-epoch weights, not the best-validation epoch.

## Setup

- **Data:** 60,000 training and 10,000 test images from the MNIST IDX files (included under `data/`). Pixel bytes are normalized to `[0, 1]`. The training set is split into 54,000 for training and 6,000 for validation.
- **No test leakage:** the test set was scored only after all main and ablation runs had finished. No test metric was used to choose settings, and the main configuration was fixed in advance.
- **Architecture:** 784-128-64-10 fully connected.
- **Training:** Adam, learning rate `1e-3`, batch size 64, 15 epochs, seed 123, no dropout and no weight decay.
- **Implementation details:** [fill in: activation function, weight initialization, loss function].

## Correctness checks

These run before training, and all passed:

| Check | Result |
|---|---|
| Central-difference gradient check (epsilon `1e-5`), layer 1 | max relative error `1.41e-10` |
| Central-difference gradient check (epsilon `1e-5`), layer 2 | max relative error `2.11e-11` |
| Softmax on large logits | rows normalize, all outputs finite |
| XOR (2-4-1 network) | 4 / 4 correct |
| Overfit 32 samples | 100% training accuracy after 120 epochs |

## Training curve

Full per-epoch values are in [`training_curves.csv`](training_curves.csv) (columns: `epoch,train_loss,val_loss,train_acc,val_acc`). Selected epochs:

| Epoch | Train acc | Val acc | Train loss | Val loss |
|---:|---:|---:|---:|---:|
| 1 | 96.01% | 96.73% | 0.1339 | 0.1197 |
| 5 | 98.33% | 96.80% | 0.0507 | 0.1090 |
| 10 | 99.66% | 98.05% | 0.0115 | 0.0762 |
| 14 | 99.85% | 98.15% | 0.0051 | 0.0827 |
| 15 | 99.73% | 98.10% | 0.0081 | 0.0923 |

Training accuracy keeps rising while validation loss stays roughly flat after about epoch 6, so the model is fitting the training set more closely than it generalizes.

## Per-class results

The weakest class is 8 (F1 0.964). The most common confusion is true 5 predicted as 3 (18 cases), followed by true 2 predicted as 8 (15 cases).

| Class | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0 | 0.9838 | 0.9908 | 0.9873 |
| 1 | 0.9895 | 0.9921 | 0.9908 |
| 2 | 0.9842 | 0.9680 | 0.9761 |
| 3 | 0.9659 | 0.9812 | 0.9735 |
| 4 | 0.9785 | 0.9745 | 0.9765 |
| 5 | 0.9919 | 0.9574 | 0.9743 |
| 6 | 0.9771 | 0.9812 | 0.9792 |
| 7 | 0.9842 | 0.9698 | 0.9770 |
| 8 | 0.9566 | 0.9723 | 0.9644 |
| 9 | 0.9612 | 0.9812 | 0.9711 |

The full confusion matrix and the ten most confident errors are in [`terminal_output.txt`](terminal_output.txt). Those errors have softmax confidence above 0.999 even though they are wrong, so the model's confidence is not calibrated.

## Ablations

Each ablation trains for **two epochs** with **one seed**. Treat them as directional evidence, not a robust ranking. Test scores were computed after every configuration had finished training.

| Configuration | Val acc | Test acc | Time (s) |
|---|---:|---:|---:|
| Baseline (Adam, lr 1e-3, no regularization) | 96.98% | 96.86% | 21.4 |
| SGD + momentum | 92.62% | 91.41% | 18.1 |
| Learning rate 1e-1 | 69.98% | 69.52% | 21.2 |
| Learning rate 1e-2 | 96.88% | 96.37% | 21.1 |
| Learning rate 1e-4 | 94.48% | 93.01% | 21.5 |
| Hidden size 32 | 95.27% | 94.08% | 3.5 |
| Hidden size 128 | 97.12% | 96.50% | 20.4 |
| Hidden size 256 | 97.20% | 97.00% | 38.1 |
| One hidden layer (64) | 96.27% | 95.47% | 10.5 |
| Two hidden layers (64, 64) | 96.80% | 96.30% | 11.1 |
| Three hidden layers (64, 64, 64) | 96.90% | 96.29% | 11.6 |
| Dropout 0.2 | 97.27% | 96.64% | 21.5 |
| Weight decay 1e-4 | 97.12% | 96.88% | 21.3 |

Observations, all from short single-seed runs:

- The learning rate matters most: `1e-1` fails to train well (69.5% test), while `1e-3` and `1e-2` are close.
- Adam clearly beats SGD with momentum at this budget.
- Wider and deeper networks help only slightly over the baseline in two epochs.
- Dropout and weight decay change test accuracy by a few tenths of a percent, which is within what one seed cannot separate from noise.

## Build and run

Requires a C++17 compiler (tested with `g++ -O2 -std=c++17 -Wall -Wextra`, which compiles without warnings; see [`build_output.txt`](build_output.txt)).

```sh
make
./nn
```

The program runs the correctness checks, trains the main model, runs the ablations, prints test metrics, and writes `training_curves.csv`. A full run takes about 8 minutes (main run plus ablations).

## Files

| File | Contents |
|---|---|
| `data/` | The four uncompressed MNIST IDX files |
| `terminal_output.txt` | Full console output, including all epochs and ablations |
| `terminal_output_synthetic.txt` | Earlier run on synthetic data, kept for reference |
| `build_output.txt` | Compiler output |
| `training_curves.csv` | Per-epoch train and validation loss and accuracy |

## Limitations

- **One seed.** The main result and every ablation use a single seed, so there are no means or standard deviations. Differences of a few tenths of a percent should not be read as real.
- **Short ablations.** Each ablation is two epochs, so rankings may change with longer training.
- **Final-epoch weights.** The reported test accuracy uses the last epoch, not the best-validation epoch.
- **Plain MLP.** A fully connected network does not use the image structure of MNIST, so convolutional networks are expected to do better.
- **Uncalibrated confidence.** Confident wrong predictions show that softmax probabilities should not be read as reliability estimates.

## Next steps

1. Select the best-validation checkpoint, evaluate calibration, and report that checkpoint once on the test set.
2. Repeat the main run and the ablations with at least three seeds and report the mean and standard deviation.
3. Compare against a small convolutional network, or add augmentation such as small translations.
