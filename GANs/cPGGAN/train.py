""" Training of ProGAN using WGAN-GP loss"""

from cProfile import label
import torch
import numpy as np
import os
import torch.optim as optim
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils import (
    gradient_penalty,
    plot_to_tensorboard,
    save_checkpoint,
    load_checkpoint,
    get_times_stamp,
    update_average,
    seed_everything
)
from loss_functions import Hinge, StandardLoss
from model import Discriminator, Generator
from math import log2
from tqdm import tqdm
import config
import copy

seed_everything()
torch.backends.cudnn.benchmarks = True



def get_loader(image_size):
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            # transforms.RandomHorizontalFlip(p=0.5),
            transforms.Normalize(
                [0.5 for _ in range(config.CHANNELS_IMG)],
                [0.5 for _ in range(config.CHANNELS_IMG)],
            ),
        ]
    )
    batch_size = config.BATCH_SIZES[int(log2(image_size / 4))]
    dataset = datasets.ImageFolder(root=config.DATASET, transform=transform)
    # print("index", dataset.class_to_idx)
    # print("labels", dataset.classes)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )
    return loader, dataset

label_oh_encoder = nn.Embedding(config.num_classes, config.num_classes)
label_oh_encoder.weight.data = torch.eye(config.num_classes)


def train_fn(critic,gen,loader,dataset,step,alpha,opt_critic,opt_gen,tensorboard_step,writer,scaler_gen,scaler_critic,loss_fun,use_ema=False):
    # loop = tqdm(loader, leave=True)
    for batch_idx, (real, labels) in enumerate(loader):
        real = real.to(config.DEVICE)
        cur_batch_size = real.shape[0]
        labels = labels.view(-1, 1)
        

        # Train Critic: max E[critic(real)] - E[critic(fake)] <-> min -E[critic(real)] + E[critic(fake)]
        # which is equivalent to minimizing the negative of the expression
        #noise = torch.randn(cur_batch_size, config.Z_DIM, 1, 1).to(config.DEVICE)

        # setup the ema for the generator
        if use_ema:
            gen_shadow = copy.deepcopy(gen)
            update_average(gen_shadow,gen,beta=0)

        # create the input to the Generator
        label_information = label_oh_encoder(labels.view(-1)).cuda()
        latent_vector = torch.randn(cur_batch_size, config.Z_DIM - config.num_classes).cuda()
        gan_input = torch.cat((label_information, latent_vector), dim=-1)
        gan_input = gan_input.view(gan_input.size(0), gan_input.size(1), 1, 1)

        with torch.cuda.amp.autocast():
            fake = gen(gan_input, alpha, step)
            # loss_critic = loss_fun.critic_loss(real, fake, labels,alpha, step)
            critic_real = critic(real, labels,  alpha, step)
            critic_fake = critic(fake.detach(), labels,  alpha, step)
            # loss_critic = (torch.mean(nn.ReLU()(1 - critic_real)) + torch.mean(nn.ReLU()(1 + critic_fake)))

            #critic_real = critic(real, alpha, step)
            #critic_fake = critic(fake.detach(), alpha, step)
            gp = gradient_penalty(critic, real, fake, alpha, step, labels, device=config.DEVICE)
            loss_critic = (
                -(torch.mean(critic_real) - torch.mean(critic_fake))
                + config.LAMBDA_GP * gp
                + (0.001 * torch.mean(critic_real ** 2))
            )

        opt_critic.zero_grad()
        scaler_critic.scale(loss_critic).backward()
        scaler_critic.step(opt_critic)
        scaler_critic.update()

        # Train Generator: max E[critic(gen_fake)] <-> min -E[critic(gen_fake)]
        with torch.cuda.amp.autocast():
            gen_fake = critic(fake,labels, alpha, step)
            loss_gen = -torch.mean(gen_fake)

        opt_gen.zero_grad()
        scaler_gen.scale(loss_gen).backward()
        scaler_gen.step(opt_gen)
        scaler_gen.update()

        # Update alpha and ensure less than 1
        alpha += cur_batch_size / (
            (config.PROGRESSIVE_EPOCHS[step] * 0.5) * len(dataset)
        )
        alpha = min(alpha, 1)

        if batch_idx % 500 == 0:
            with torch.no_grad():
                fixed_labels = torch.range(0, config.num_classes-1, dtype=torch.int32)
                label_information = label_oh_encoder(fixed_labels).cuda()
                latent_vector = torch.randn(config.num_classes, config.Z_DIM - config.num_classes).cuda()
                gan_input = torch.cat((label_information, latent_vector), dim=-1)
                gan_input = gan_input.view(gan_input.size(0), gan_input.size(1), 1, 1)
                
                fixed_fakes = gen(gan_input, alpha, step) * 0.5 + 0.5

            plot_to_tensorboard(
                writer,
                loss_critic.item(),
                loss_gen.item(),
                real.detach(),
                fixed_fakes.detach(),
                tensorboard_step,
            )
            tensorboard_step += 1

        # loop.set_postfix(
        #     gp=gp.item(),
        #     loss_critic=loss_critic.item(),
        # )

    return tensorboard_step, alpha


def main():
    # initialize gen and disc, note: discriminator should be called critic,
    # according to WGAN paper (since it no longer outputs between [0, 1])
    # but really who cares..
    gen = Generator(config.Z_DIM, config.IN_CHANNELS, img_channels=config.CHANNELS_IMG).to(config.DEVICE)
    if (config.DEVICE.type == 'cuda') and (config.ngpu > 1):
        gen = nn.DataParallel(gen, list(range(config.ngpu)))
    critic = Discriminator(config.Z_DIM, config.IN_CHANNELS, img_channels=config.CHANNELS_IMG).to(config.DEVICE)
    if (config.DEVICE.type == 'cuda') and (config.ngpu > 1):
        critic = nn.DataParallel(critic, list(range(config.ngpu)))

    #loss funtion for critic
    loss_function = Hinge(critic)

    # initialize optimizers and scalers for FP16 training
    opt_gen = optim.Adam(gen.parameters(), lr=config.LEARNING_RATE, betas=(0.0, 0.99))
    opt_critic = optim.Adam(critic.parameters(), lr=config.LEARNING_RATE, betas=(0.0, 0.99))
    scaler_critic = torch.cuda.amp.GradScaler()
    scaler_gen = torch.cuda.amp.GradScaler()

    # for tensorboard plotting
    timestamp=get_times_stamp()
    writer = SummaryWriter(f"/home/vault/iwi5/iwi5047h/ConditionalProGAN/Results/tb_logs/{timestamp}")
    # for checkpoints
    CHECKPOINT_DIR = f"/home/vault/iwi5/iwi5047h/ConditionalProGAN/Results/checkpoints/{timestamp}"
    if not os.path.isdir(CHECKPOINT_DIR):
        os.mkdir(CHECKPOINT_DIR)
    
    if config.LOAD_MODEL:
        load_checkpoint(config.LOAD_GEN_DIR, gen, opt_gen, config.LEARNING_RATE,)
        load_checkpoint(config.LOAD_CRITIC_DIR, critic, opt_critic, config.LEARNING_RATE, )

    gen.train()
    critic.train()

    tensorboard_step = 0
    # start at step that corresponds to img size that we set in config
    step = int(log2(config.START_TRAIN_AT_IMG_SIZE / 4))
    for num_epochs in config.PROGRESSIVE_EPOCHS[step:]:
        alpha = 1e-5  # start with very low alpha
        cur_img_size = 4 * 2 ** step
        loader, dataset = get_loader(cur_img_size)  # 4->0, 8->1, 16->2, 32->3, 64 -> 4
        print(f"Current image size: {cur_img_size}")

        for epoch in range(num_epochs):
            print(f"Epoch [{epoch+1}/{num_epochs}]")
            tensorboard_step, alpha = train_fn(
                critic,
                gen,
                loader,
                dataset,
                step,
                alpha,
                opt_critic,
                opt_gen,
                tensorboard_step,
                writer,
                scaler_gen,
                scaler_critic,
                loss_fun=loss_function

            )

            if config.SAVE_MODEL:
                
                cur_img_chkpoint = os.path.join(CHECKPOINT_DIR,str(cur_img_size))
                if not os.path.isdir(cur_img_chkpoint):
                    os.mkdir(cur_img_chkpoint)
                gen_name = cur_img_chkpoint+"/generator.pth"
                disc_name = cur_img_chkpoint+"/critic.pth"
                save_checkpoint(gen, opt_gen, filename=gen_name)
                save_checkpoint(critic, opt_critic, filename=disc_name)

            
        step += 1  # progress to the next img size


if __name__ == "__main__":
    main()
