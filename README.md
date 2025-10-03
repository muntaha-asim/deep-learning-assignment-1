# Deep Learning Assignment 1: Facial Expression Recognition Using CNNs

## Overview
This project implements a multitask CNN approach for facial expression recognition using two state-of-the-art architectures: ResNet-50 and EfficientNet-B0. The models are trained to perform both classification (8-way expression recognition) and regression (valence/arousal prediction) tasks simultaneously.

## Project Structure
```
deep-learning-assignment-1/
├── i221868_assignment1.ipynb    # Main implementation notebook
├── runs/                        # Saved model checkpoints
│   ├── resnet50_best.pt
│   └── efficientnet_b0_best.pt
├── image_dataset/              # Dataset directory
│   ├── images/                 # Image files
│   └── annotations/            # Annotation files (_exp.npy, _val.npy, _aro.npy)
└── README.md
```

## Implementation Details

### Models
1. **ResNet-50**
   - Pretrained on ImageNet
   - Modified with custom heads for classification and regression
   - Fine-tuned in two phases (frozen backbone + full model)

2. **EfficientNet-B0**
   - Pretrained on ImageNet
   - Similar modification strategy as ResNet-50
   - Optimized for mobile/edge deployment

### Training Strategy
- **Two-Phase Training:**
  1. First 3 epochs: Train only the heads (backbone frozen)
  2. Next 7 epochs: Fine-tune entire network
- **Loss Function:** Combined loss (CrossEntropy + MSE)
  - Classification: 8-way CrossEntropy with class weights
  - Regression: MSE for valence/arousal prediction

### Hyperparameters
- Batch Size: 32
- Learning Rate:
  - Frozen phase: 1e-3
  - Fine-tuning phase: 3e-4
- Weight Decay: 1e-4
- Input Size: 224x224
- Data Augmentation:
  - Random Crop (scale: 0.8-1.0)
  - Random Horizontal Flip
  - Color Jittering

## Results

### ResNet-50 Performance
- Test Accuracy: 45.83%
- F1-Score (macro): 0.4601
- Cohen's Kappa: 0.3793
- Valence RMSE: 0.3830
- Arousal RMSE: 0.3439
- Valence CCC: 0.4571
- Arousal CCC: 0.4112

### EfficientNet-B0 Performance
- Test Accuracy: 41.67%
- F1-Score (macro): 0.4162
- Cohen's Kappa: 0.3321
- Valence RMSE: 0.3620
- Arousal RMSE: 0.3535
- Valence CCC: 0.5665
- Arousal CCC: 0.3107

## Key Features
1. Multi-task learning approach
2. Efficient data loading and preprocessing
3. Comprehensive evaluation metrics
4. GPU/MPS acceleration support
5. Transfer learning from ImageNet
6. Robust data augmentation pipeline

## Dependencies
- PyTorch
- torchvision
- scikit-learn
- matplotlib
- numpy
- PIL

## Usage
1. Install required packages:
```bash
pip install torch torchvision scikit-learn matplotlib
```

2. Organize your dataset in the required structure:
```
image_dataset/
├── images/
│   └── {id}.jpg/png
└── annotations/
    ├── {id}_exp.npy  # Expression label
    ├── {id}_val.npy  # Valence value
    └── {id}_aro.npy  # Arousal value
```

3. Run the Jupyter notebook:
```bash
jupyter notebook i221868_assignment1.ipynb
```

## Author
Muntaha Asim (22i-1868)