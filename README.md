# Fashion-MNIST Image Classification: From Simple Models to Deep Learning

This project compares multiple machine learning models on the Fashion-MNIST image classification task
to understand how model complexity and architecture affect performance.

The models follow a clear progression:
- Logistic Regression (simple baseline)
- Multi-Layer Perceptron (MLP)
- Convolutional Neural Network (CNN)

The goal is not only to achieve good accuracy, but to understand *why* certain models perform better on image data.

---

## Dataset
Fashion-MNIST consists of 28×28 grayscale images across 10 clothing categories
(e.g., T-shirt/top, sneaker, bag). The dataset is split into training, validation,
and test sets to ensure fair evaluation and generalization.

---

## Model Overview and Intuition

### Logistic Regression (Baseline)
Logistic Regression treats each pixel independently by flattening the image into a vector.
It learns a linear decision boundary and does not account for spatial relationships
between pixels. This model serves as a baseline to establish how well a simple approach performs
before introducing neural networks.

---

### Multi-Layer Perceptron (MLP)
The MLP extends Logistic Regression by adding hidden layers and nonlinear activations.
It learns combinations of pixels and captures more complex relationships,
but still ignores spatial structure in images.This model demonstrates how increased complexity improves performance through
nonlinear feature learning.

---

### Convolutional Neural Network (CNN)
The CNN is designed specifically for image data. It processes small regions of the image
using convolutional filters, allowing it to learn spatial patterns such as edges and shapes.
Deeper layers combine these features into higher-level representations. CNNs are well-suited for images because they preserve spatial information and reuse learned features.

---

## Training and Evaluation Workflow (MLP + CNN)

Both the MLP and CNN follow the same training pipeline:

1. Define the model architecture
   - MLP: fully connected layers
   - CNN: convolution layers + fully connected layers
   This defines how the network processes an image and what kinds of patterns it can learn.

2. Write a training function
   Runs the learning process on batches of training images:
   - forward pass (make predictions)
   - compute loss (how wrong the predictions are)
   - backpropagation + optimizer step (update weights to reduce loss)

3. Write an evaluation/testing function
   Evaluates the model without updating weights:
   - computes accuracy
   - creates a confusion matrix (shows which classes are most often mixed up)

4. Write a model-saving function
   Saves the model checkpoint (weights) to a `.pt` file when validation performance improves.
   This keeps the best version of the model during training.

5. Load and prepare data
   Load Fashion-MNIST and create **train / validation / test** splits, then feed data in batches using DataLoaders.

6. Train in an epoch loop
   For each epoch:
   - train on the training set
   - evaluate on the validation set
   - save the model if validation accuracy improves

7. Evaluate the best saved model on the test set
   After training, reload the best checkpoint and evaluate once on the test set to estimate real-world performance.

8. Report results for all splits
   Display accuracy and confusion matrices for **train, validation, and test** sets to understand both overall performance and error patterns.

This workflow helps prevent **test-set leakage** and makes performance comparisons fair.


---

## Results

| Model | Train Accuracy | Validation Accuracy | Test Accuracy |
|------|----------------|---------------------|---------------|
| LR  | 0.995 | 0.805 | 0.790 |
| MLP | 0.988 | 0.826 | 0.813 |
| CNN | 0.984 | 0.815 | 0.808 |

Confusion matrices were used to analyze class-level performance for each dataset split.

---

## Key Takeaways: Choosing the Right Model

- **Starting simple (Logistic Regression):**  
  Establishes a baseline and confirms the task is learnable.

- **Increasing complexity (MLP):**  
  Nonlinear layers improve the model’s ability to learn richer patterns.

- **Using the right tool for the data (CNN):**  
  Images contain spatial structure, and CNNs are specifically designed to exploit it.

This progression highlights why model choice should be guided by both data structure
and problem requirements.

---

## Repository Structure
- `dataset.ipynb` — data loading and preprocessing
- `LR.ipynb` — Logistic Regression training and evaluation
- `MLP.ipynb` — MLP training and evaluation
- `CNN.ipynb` — CNN training and evaluation
- `models/` — saved model checkpoints

---

## Technologies Used
Python, PyTorch, scikit-learn, NumPy, Matplotlib
