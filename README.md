🖼️ Natural Scene Classification: Custom CNN vs. MobileNetV2 Transfer Learning
📌 Overview
This project investigates whether pretrained visual features improve six-class natural scene recognition compared with learning all features from scratch. Both models use the same data split, image dimensions (128×128), optimizer (Adam), loss function (sparse categorical cross-entropy), and training budget (10 epochs).

Author: Maryam Mehry
Course: Deep Learning Lab Project
Tech Stack: TensorFlow / Keras (Kaggle Notebook)

📊 Dataset: Intel Image Classification
Six scene classes: buildings, forest, glacier, mountain, sea, street

Partition	Images	Purpose
Training	12,631	Update trainable weights
Validation	1,403	Monitor generalization (10% split, seed 42)
Test	3,000	Final evaluation (shuffling disabled for image-by-image comparison)
Raw pixel values (0–255) are scaled to a small range for stable, faster gradient-based training.

Challenging class pairs: glacier vs. mountain (similar rock/snow/blue-grey textures) and buildings vs. street (co-occurring urban elements).

🏗️ Model Architectures
1. Custom CNN (From Scratch)
Input: 128×128×3, Rescaling(1/255) → pixels in [0, 1]

Architecture: 3 × Conv2D blocks (32→64→64 filters) + MaxPooling → Flatten (50,176) → Dropout(0.3) → Dense(64, ReLU) → Dense(6, logits)

Trainable Parameters: 3,268,038 (98.3% concentrated in the first dense layer)

Own modification: Added Dropout(0.3) after Flatten to reduce overfitting.

2. MobileNetV2 (Transfer Learning)
ImageNet weights, include_top=False, frozen base (training=False)

Preprocessing: preprocess_input → pixels in [-1, 1]

Frozen feature map 4×4×1,280 → GlobalAveragePooling → Dropout(0.2) → Dense(6, logits)

Trainable Parameters: 7,686 (0.34% of total; ~425× fewer than CNN)

🔑 Key Results
Measure	Custom CNN	MobileNetV2
Test Accuracy	78.27%	92.07%
Test Loss	0.9400	0.2270
Total Parameters	3,268,038	2,265,670
Trainable Parameters	3,268,038	7,686
Train–Val Gap (Epoch 10)	16.68 pp	1.76 pp
Test Errors	652 / 3,000	~238 / 3,000
Main Conclusion: Transfer learning delivered a 13.80 percentage point improvement in test accuracy over the custom CNN, while training far fewer parameters.

📈 Learning Behaviour & Error Analysis
Custom CNN (Overfitting Observed)
Training accuracy climbed to 96.08%, while validation peaked at 80.47% (epoch 6) and fell to 79.40%.

Lowest validation loss: 0.6023 at epoch 3, rising to 0.8988 while training loss kept dropping.

Confusion Matrix insights (652 errors):

Highest recall: Forest (90.9%), Street (85.8%)

Lowest recall: Mountain (67.0%), Buildings (69.8%)

43.7% of all errors (285/652) came from just two confused pairs: buildings ↔ street and glacier ↔ mountain.

MobileNetV2 (Strong Generalization)
At epoch 1, validation accuracy was already 90.95% — higher than the CNN's best epoch.

Final epoch: Train 93.56% / Val 91.80% (gap of 1.76 pp).

In the qualitative 6-image comparison, MobileNetV2 classified all 6 correctly, while the CNN misclassified one snowy glacier as street.

💡 Why Transfer Learning Won
Pretrained representations: MobileNetV2 reuses ImageNet-learned edges, textures, shapes, and object parts — providing a strong starting point without random initialization.

Fewer trainable parameters: Freezing the base prevented the model from memorizing training-specific noise.

Better generalization: Small train-validation gap and lower test loss.

Note: The advantage reflects both pretrained knowledge and the different model architecture, under this specific 10-epoch experimental setup.

🛠️ Tech Stack
Python 3

TensorFlow / Keras — model building, training, preprocessing

NumPy / Matplotlib / Seaborn — data handling and visualization

Scikit-learn — confusion matrix & classification metrics
