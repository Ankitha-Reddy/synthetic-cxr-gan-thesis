""" Training of ProGAN using WGAN-GP loss"""

import torch
import torch.optim as optim
import torch.nn as nn
from utils import generate_examples
from model import Generator
from math import log2
import config

print("########## Running ##########")
LOAD_MODEL = True
ngpu=1
DEVICE = torch.device("cuda" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
LOAD_GEN_DIR = '/home/vault/iwi5/iwi5047h/pggan_nopl/Results/model_load_gen/generator.pth'
torch.backends.cudnn.benchmarks = True
cur_batch_size = 8
START_TRAIN_AT_IMG_SIZE = 512
step = int(log2(START_TRAIN_AT_IMG_SIZE / 4))

print('Device is ', DEVICE)

gen = Generator(config.Z_DIM, config.IN_CHANNELS, img_channels=config.CHANNELS_IMG).to(DEVICE)
if (config.DEVICE.type == 'cuda') and (config.ngpu > 1):
    gen = nn.DataParallel(gen, list(range(config.ngpu)))

# initialize optimizers and scalers for FP16 training
opt_gen = optim.Adam(gen.parameters(), lr=config.LEARNING_RATE, betas=(0.0, 0.99))

#load generator checkpoint
checkpoint = torch.load(LOAD_GEN_DIR)
gen.load_state_dict(checkpoint["state_dict"])

#generatre examples
generate_examples(gen=gen,steps=step,n=20000)



