# C++17 MLP run report

## Dataset and run scope

No MNIST IDX files were available when this run was made. The executable therefore used its fixed-seed synthetic 10-class, 784-feature fallback: class-coded prototype features plus Gaussian noise, clipped to `[0,1]`. It generated 2,800 examples, split into 2,000 training, 400 validation, and 400 main test examples. The main test set was evaluated once, after the ablations. Ablation test scores use a separate 400-example synthetic holdout. These measurements say nothing about MNIST accuracy.

Main configuration: 784-128-64-10, Adam, learning rate 0.001, batch size 64, 15 epochs, seed 123, no dropout or weight decay. Final epoch weights were used.

## Correctness checks

All requested correctness checks passed before the benchmark:

- Double central-difference gradient check at epsilon `1e-5`: layer 1 max relative error `1.411519997e-10`; layer 2 `2.114652077e-11`.
- Softmax with large logits: row sums normalized and all values finite.
- XOR 2-4-1: 4/4 correct.
- 32-example overfit: 100% training accuracy after 120 epochs.

The full real program output is in [terminal_output.txt](terminal_output.txt). The compiler output is in [build_output.txt](build_output.txt).

## Main run results

Final synthetic holdout loss was `0.000103`; accuracy was `1.000000` (400/400). Every class had precision, recall, and F1 of `1.000000`, so all three macro averages were `1.000000`. The confusion matrix, rows=true and columns=predicted, was:

```text
38 0 0 0 0 0 0 0 0 0
0 35 0 0 0 0 0 0 0 0
0 0 46 0 0 0 0 0 0 0
0 0 0 45 0 0 0 0 0 0
0 0 0 0 38 0 0 0 0 0
0 0 0 0 0 45 0 0 0 0
0 0 0 0 0 0 47 0 0 0
0 0 0 0 0 0 0 34 0 0
0 0 0 0 0 0 0 0 32 0
0 0 0 0 0 0 0 0 0 40
```

There were no wrong predictions, so there are no confident-error examples to list. Main training took `8.364796 s` total (`0.557653 s/epoch` mean); measured inference throughput on the 400-example test batch was `60012.752710 samples/s`.

## Ablations

Each row changes the named setting and trains for two epochs with one seed. All used the same training and validation subsets; the separately generated ablation holdout supplied `test_acc`. Times are measured wall-clock seconds. The task saturates at 100% on almost every setting after two epochs, so these rows are not a useful basis for choosing MNIST hyperparameters.

| Configuration | Validation accuracy | Ablation test accuracy | Time (s) |
|---|---:|---:|---:|
| Baseline, no regularization | 1.000000 | 1.000000 | 0.926270 |
| SGD + momentum | 1.000000 | 1.000000 | 0.870248 |
| Adam | 1.000000 | 1.000000 | 0.947839 |
| Learning rate 1e-1 | 1.000000 | 1.000000 | 1.006871 |
| Learning rate 1e-2 | 1.000000 | 1.000000 | 1.607178 |
| Learning rate 1e-3 | 1.000000 | 1.000000 | 0.952440 |
| Learning rate 1e-4 | 1.000000 | 1.000000 | 0.778271 |
| Hidden size 32 | 1.000000 | 1.000000 | 0.125484 |
| Hidden size 128 | 1.000000 | 1.000000 | 0.747229 |
| Hidden size 256 | 1.000000 | 1.000000 | 1.412661 |
| One hidden layer (64) | 1.000000 | 1.000000 | 0.384365 |
| Two hidden layers (64, 64) | 1.000000 | 1.000000 | 0.403084 |
| Three hidden layers (64, 64, 64) | 1.000000 | 1.000000 | 0.422925 |
| Dropout 0.2 | 1.000000 | 1.000000 | 0.799374 |
| Weight decay 1e-4 | 1.000000 | 1.000000 | 0.783550 |

One seed was used. No validation-based or test-based tuning was performed from these saturated synthetic results.

## Build and run

The deliverable includes `main.cpp`, `matrix.h`, `layers.h`, `optimizer.h`, `data.h`, `network.h`, and a Makefile. From this directory:

```sh
make
./nn
```

To use MNIST, place the four **uncompressed** IDX files under `data/` with these exact names:

```text
data/train-images-idx3-ubyte
data/train-labels-idx1-ubyte
data/t10k-images-idx3-ubyte
data/t10k-labels-idx1-ubyte
```

The program reads 60,000 train and 10,000 test examples, uses the first 54,000 train examples for training and the final 6,000 for validation, and evaluates the test set only after training and ablations. If downloading gzip copies, decompress them while retaining the names above. For example, with copies in the current directory ending in `.gz`, run `mkdir -p data && gunzip -c train-images-idx3-ubyte.gz > data/train-images-idx3-ubyte` (repeat for the other three files).

The training curve is saved as [training_curves.csv](training_curves.csv), with columns `epoch,train_loss,val_loss,train_acc,val_acc`.

## Limitations and next improvements

The fallback is an intentionally simple synthetic classification problem, not handwriting. Perfect accuracy is expected from learnable class prototypes and must not be compared to the usual MNIST 97–98% range. The ablations use one seed and two epochs, and synthetic holdout saturation hides most differences. The MNIST path is implemented but was not exercised in this environment.

Ranked next steps by likely impact:

1. Run the same program with real MNIST IDX files and verify the end-to-end 54k/6k/10k path and actual image difficulty.
2. Add deterministic multi-seed runs and report mean and standard deviation for validation metrics and ablations.
3. Add checkpointing of the best validation epoch and an optional learning-rate schedule, then compare using validation only.

## Compile issue encountered and resolved

The first compilation exposed missing dataset inclusion and an optimizer signature that rejected the temporary layer-pointer vector. Those were fixed by including the dataset header and accepting the pointer vector by const reference. The final `g++ -O2 -std=c++17 -Wall -Wextra` build completed successfully; see `build_output.txt`.
