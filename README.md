# VAE, WGAN-GP, Siamese GAN, and Pix2Pix cGAN

This repository contains implementations for Advanced Topics in Generative AI Assignment 2.

The assignment focuses on advanced generative modeling using Variational Autoencoders, Wasserstein GANs with Gradient Penalty, Siamese GANs, and Conditional GANs for image generation and image-to-image translation.

## Assignment Overview

This repository contains three tasks:

1. Signature generation using VAE and WGAN-GP
2. CIFAR-10 cat/dog generation using a custom Siamese GAN
3. Sketch-to-face translation using a Pix2Pix-style Conditional GAN

## Repository Structure

```text
vae-wgan-siamesegan-pix2pix-generative-ai/
├── README.md
├── requirements.txt
├── .gitignore
├── reports/
│   └── GenAI_A2_Atlas.pdf
│
├── Q1-Signature-VAE-WGAN/
│   └── q1_signature_vae_wgan_Atlas.ipynb
│
├── Q2-CIFAR10-Siamese-GAN/
│   └── q2_cifar10_similarity_gan_pytorch.ipynb
│
└── Q3-Sketch-to-Face-cGAN/
    └── q3_person_face_sketches_cgan_Atlas.ipynb
```

## Q1: Signature Generation using VAE and WGAN-GP

This task implements two generative models for fake signature generation:

- Convolutional Variational Autoencoder
- Wasserstein GAN with Gradient Penalty

The models are trained on genuine signatures from the Signature Verification Dataset. The VAE focuses on reconstruction and latent-space sampling, while WGAN-GP focuses on sharper adversarial generation.

### Dataset

Dataset used:

```text
Signature Verification Dataset
```

Dataset link:

```text
https://www.kaggle.com/datasets/robinreni/signature-verification-dataset
```

### Implemented Methods

- Signature image preprocessing
- Grayscale image loading
- Image inversion
- Image resizing to 128 x 128
- Data augmentation
- Convolutional VAE
- WGAN-GP with gradient penalty
- Latent-space sampling
- Generated signature visualization

### Key Results

| Model | Main Result |
|---|---|
| VAE | Final reconstruction MSE: 0.0027 |
| WGAN-GP | Generator loss converged to approximately 4.00 at epoch 100 |

## Q2: CIFAR-10 Cat/Dog Generation using Siamese GAN

This task implements a custom GAN for CIFAR-10 cat and dog image generation.

Instead of using a standard discriminator that only predicts real or fake, this implementation uses a Siamese-style discriminator that compares generated and real images and predicts a similarity/dissimilarity score.

### Dataset

Dataset used:

```text
CIFAR-10
```

Dataset link:

```text
https://www.cs.toronto.edu/~kriz/cifar.html
```

Classes used:

```text
Cat and Dog
```

### Implemented Methods

- CIFAR-10 loading
- Cat/dog class filtering
- DCGAN-style generator
- Siamese discriminator
- Similarity-based adversarial training
- Generated cat/dog image visualization
- Loss and similarity curve tracking

## Q3: Sketch-to-Face Translation using Pix2Pix cGAN

This task implements a Conditional GAN for sketch-to-face translation using the Person Face Sketches dataset.

The model follows the Pix2Pix framework with a U-Net generator and PatchGAN discriminator. The sketch image is used as a condition, and the model generates a realistic face image aligned with the input sketch.

### Dataset

Dataset used:

```text
Person Face Sketches
```

Dataset link:

```text
https://www.kaggle.com/datasets/almightyj/person-face-sketches
```

### Implemented Methods

- Paired sketch/photo dataset loading
- Image resizing to 256 x 256
- Synchronized augmentation for paired images
- U-Net generator
- PatchGAN discriminator
- Adversarial loss
- L1 reconstruction loss
- PSNR and SSIM evaluation
- Sketch-generated-real visualization

### Key Results

| Split | PSNR | SSIM |
|---|---:|---:|
| Validation | 17.65 dB | 0.494 |
| Test | 17.68 dB | 0.499 |

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Notes

Large datasets and trained model checkpoints are not included in this repository.

Do not upload:

```text
Signature Verification Dataset/
CIFAR-10 raw dataset files/
Person Face Sketches/
*.pt
*.pth
*.h5
*.keras
*.ckpt
.venv/
venv/
__pycache__/
.ipynb_checkpoints/
outputs/
checkpoints/
```

Download datasets from the links above and update notebook paths if required.

## Report

The final technical report is available in:

```text
reports/GenAI_A2_Atlas.pdf
```

## Author

Muhammad Atlas Malik  
Department of AI & Data Science  
FAST NUCES Islamabad
