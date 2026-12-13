import torch
from .base import BaseVAE
from torch import nn
from torch.nn import functional as F
from .types_ import *
import math


class VanillaVAE(BaseVAE):

    def __init__(self,
                 in_channels: int,
                 latent_dim: int,
                 input_size: List = None,
                 training: bool = True,
                 **kwargs) -> None:
        super(VanillaVAE, self).__init__()

        self.latent_dim = latent_dim
        self.training = training

        # Default input size, can be overridden by kwargs
        if input_size is None:
            self.in_size = [64, 64]
        
        self.in_size = input_size # Default to (128, 128) if not provided
        self.input_height, self.input_width = self.in_size

        # Adjust hidden_dims based on the input size
        self.hidden_dims = self.set_dynamic_hidden_dims(self.input_height, self.input_width)

        # Calculate the number of layers dynamically based on input size
        self.num_layers = self.calculate_layers(self.input_height, self.input_width)

        # Build Encoder
        in_channels = in_channels
        modules = []
        for h_dim in self.hidden_dims[:self.num_layers]:  # Adjust number of layers based on input size
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels=h_dim,
                              kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU())
            )
            in_channels = h_dim

        self.encoder = nn.Sequential(*modules)

        # Calculate the final feature map size after convolutions
        final_feature_map_size = self.calculate_feature_map_size(self.input_height, self.input_width)
        self.fc_mu = nn.Linear(final_feature_map_size, latent_dim)
        self.fc_var = nn.Linear(final_feature_map_size, latent_dim)
        self.latent_dropout = nn.Dropout1d(p=0.2)   # 20% 通道随机屏蔽，可调

        # Build Decoder
        self.decoder_input = nn.Linear(latent_dim, self.hidden_dims[-1]*4)

        # Reverse hidden_dims for decoder
        self.hidden_dims.reverse()

        modules = []
        for i in range(len(self.hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(self.hidden_dims[i],
                                       self.hidden_dims[i + 1],
                                       kernel_size=3,
                                       stride=2,
                                       padding=1,
                                       output_padding=1),
                    nn.BatchNorm2d(self.hidden_dims[i + 1]),
                    nn.LeakyReLU())
            )

        self.decoder = nn.Sequential(*modules)

        self.final_layer = nn.Sequential(
                            nn.ConvTranspose2d(self.hidden_dims[-1],
                                               self.hidden_dims[-1],
                                               kernel_size=3,
                                               stride=2,
                                               padding=1,
                                               output_padding=1),
                            nn.BatchNorm2d(self.hidden_dims[-1]),
                            nn.LeakyReLU(),
                            nn.Conv2d(self.hidden_dims[-1], out_channels=1,
                                      kernel_size=3, padding=1),
                            nn.Tanh())

    def set_dynamic_hidden_dims(self, height, width):
        """
        Dynamically adjust hidden_dims based on input size.
        """
        if height == 64 and width == 64:
            return [32, 64, 128, 256, 512]
        elif height == 128 and width == 128:
            return [32, 64, 128, 256, 512, 1024]
        elif height == 256 and width == 256:
            return [32, 64, 128, 256, 512, 1024, 2048]
        else:
            raise ValueError("Input size not supported. Only (128, 128), (256, 256), and (512, 512) are allowed.")

    def calculate_layers(self, height, width):
        """
        Dynamically calculate the number of convolution layers based on input height and width.
        """
        # Based on downsampling rate of 2 (stride=2), we calculate how many layers are needed
        num_layers = 0
        while height > 2 and width > 2:
            num_layers += 1
            height = math.ceil(height / 2)
            width = math.ceil(width / 2)
        return num_layers

    def calculate_feature_map_size(self, height, width):
        """
        Calculate the final feature map size after passing through all the layers.
        This depends on the input size and the number of layers.
        """
        for _ in range(self.num_layers):
            height = math.ceil(height / 2)
            width = math.ceil(width / 2)
        return height * width * self.hidden_dims[-1]  # Final feature map size (channels * height * width)

    def encode(self, input: Tensor) -> List[Tensor]:
        """
        Encodes the input by passing through the encoder network
        and returns the latent codes.
        :param input: (Tensor) Input tensor to encoder [N x C x H x W]
        :return: (Tensor) List of latent codes
        """
        result = self.encoder(input)
        result = torch.flatten(result, start_dim=1)

        # Split the result into mu and var components
        # of the latent Gaussian distribution
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)

        return [mu, log_var]

    def decode(self, z: Tensor) -> Tensor:
        """
        Maps the given latent codes
        onto the image space.
        :param z: (Tensor) [B x D]
        :return: (Tensor) [B x C x H x W]
        """
        result = self.decoder_input(z)
        result = result.view(-1, self.hidden_dims[0], 2, 2)  # Ensure the input to the decoder is of shape (B, 512, 1, 1)
        result = self.decoder(result)
        result = self.final_layer(result)
        return result

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """
        Reparameterization trick to sample from N(mu, var) from
        N(0,1).
        :param mu: (Tensor) Mean of the latent Gaussian [B x D]
        :param logvar: (Tensor) Standard deviation of the latent Gaussian [B x D]
        :return: (Tensor) [B x D]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu
    
    def forward(self, input: Tensor, label: Tensor, **kwargs):
        "训练阶段保证正则化，推理阶段保持一致性，尝试使其推理效果更固定一些，但是不至于退化到AE，使其过拟合"
        mu, log_var = self.encode(input)
        print(self.training)
        
        if self.training:
            z = self.reparameterize(mu, log_var)
            z = self.latent_dropout(z.unsqueeze(-1)).squeeze(-1)  # (B, D)
        else:
            print('run inference')
            z = mu   # 评估/推理直接用均值，已消除随机采样
            
        return [self.decode(z), input, label, mu, log_var]


    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        """
        Computes the VAE loss function.
        KL(N(\mu, \sigma), N(0, 1)) = \log \frac{1}{\sigma} + \frac{\sigma^2 + \mu^2}{2} - \frac{1}{2}
        :param args:
        :param kwargs:
        :return:
        """
        recons = args[0]
        input = args[1]
        label = args[2]
        mu = args[3]
        log_var = args[4]
        noise = input - label

        kld_weight = kwargs['M_N']  # Account for the minibatch samples from the dataset
        recons_loss = F.mse_loss(recons, noise)

        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim=1), dim=0)

        loss = recons_loss + kld_weight * kld_loss
        return {'loss': loss, 'Reconstruction_Loss': recons_loss.detach(), 'KLD': -kld_loss.detach()}

    def sample(self,
               num_samples: int,
               current_device: int, **kwargs) -> Tensor:
        """
        Samples from the latent space and return the corresponding
        image space map.
        :param num_samples: (Int) Number of samples
        :param current_device: (Int) Device to run the model
        :return: (Tensor)
        """
        z = torch.randn(num_samples, self.latent_dim)

        z = z.to(current_device)

        samples = self.decode(z)
        return samples

    def generate(self, x: Tensor, label: Tensor, **kwargs) -> Tensor:
        """
        Given an input image x, returns the reconstructed image
        :param x: (Tensor) [B x C x H x W]
        :return: (Tensor) [B x C x H x W]
        """
        return self.forward(x, label)[0]
