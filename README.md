# AtomSR

AtomSR adapts [DIVAESR](https://doi.org/10.1002/advs.202408629) to resolve overlapping atomic columns in scanning transmission electron microscopy (STEM) images. It retains DIVAESR’s two-stage architecture, in which a variational autoencoder (VAE) estimates the noise and an EDSR network upsamples the corrected image by 2×.

## What AtomSR changes

- **A deeper encoder for larger fields of view.** Seven convolutional layers reduce a 256 × 256 patch to a 2 × 2 feature map, allowing the VAE to model noise across nearly the entire patch. Training uses latent dropout (20%) and KL regularization. At inference, the model uses the latent mean for repeatable predictions.
- **Greater emphasis on atomic columns.** We used spatial weights derived from the training labels to give errors at atomic columns more weight in the L1 super-resolution loss. This helps preserve weak oxygen signals against a large background.
- **Domain adaptation for 4D-STEM.** We pretrained AtomSR on simulated iDPC images, then fine-tuned it on a mixture of simulated iDPC images and 4D-STEM reconstructions to adapt to the noise and contrast of ptychographic images.

Figures S7–S8 of [our paper](https://doi.org/10.1002/smtd.71305) show how AtomSR resolves distinct intensity peaks for closely spaced oxygen columns in zirconia, even at low electron dose.
