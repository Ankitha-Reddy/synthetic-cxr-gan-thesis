from importlib.resources import path
from locale import normalize
from matplotlib.colors import Normalize
import torch
import torch.optim as optim
import pandas as pd
import torch.nn as nn
import os
import shutil
from torchvision.utils import save_image
from utils import seed_everything

from model import Generator
from math import log2
import config
seed_everything()

TARGET_DIR = '/home/woody/iwi5/iwi5047h/cPRO_a0715'
if not os.path.exists(TARGET_DIR):
    os.mkdir(TARGET_DIR)

print("########## Running ##########")
LOAD_MODEL = True
ngpu=1
DEVICE = torch.device("cuda" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
# LOAD_GEN_DIR = '/home/vault/iwi5/iwi5047h/pggan_nopl/Results/model_load_gen/generator.pth'
LOAD_GEN_DIR = '/home/vault/iwi5/iwi5047h/ConditionalProGAN/Results/checkpoints/29042022_001332/512/generator.pth'
torch.backends.cudnn.benchmarks = True
cur_batch_size = 1
START_TRAIN_AT_IMG_SIZE = 512
step = int(log2(START_TRAIN_AT_IMG_SIZE / 4))

#label one hot encoder
label_oh_encoder = nn.Embedding(config.num_classes, config.num_classes)
label_oh_encoder.weight.data = torch.eye(config.num_classes)
print('Device is ', DEVICE)

#initilize generator
gen = Generator(config.Z_DIM, config.IN_CHANNELS, img_channels=config.CHANNELS_IMG).to(DEVICE)
if (config.DEVICE.type == 'cuda') and (config.ngpu > 1):
    gen = nn.DataParallel(gen, list(range(config.ngpu)))

# initialize optimizers
opt_gen = optim.Adam(gen.parameters(), lr=config.LEARNING_RATE, betas=(0.0, 0.99))

#load generator checkpoint
checkpoint = torch.load(LOAD_GEN_DIR)
gen.load_state_dict(checkpoint["state_dict"])

def generate_examples_with_class(gen, label_idx, alpha, sample_dir, steps, grayscale = False, truncation=0.7, n=100):
    gen.eval()
    alpha = alpha
    label_information = label_oh_encoder(label_idx.view(-1)).cuda()
    
    for i in range(n):
        with torch.no_grad():
            latent_vector = torch.randn(cur_batch_size, config.Z_DIM - config.num_classes).cuda()
            gan_input = torch.cat((label_information, latent_vector), dim=-1)
            gan_input = gan_input.view(gan_input.size(0), gan_input.size(1), 1, 1)
            #gan_input = torch.tensor(truncnorm.rvs(-truncation, truncation, size=(gan_input.size(0), gan_input.size(1), 1, 1)), device=config.DEVICE, dtype=torch.float32)
            img = gen(gan_input, alpha, steps)*0.5+0.5
            
            print(f"Saving img no {i}")
            save_image(img, f"{sample_dir}/img_{i}.png")


#this data frame consiste number images to be generated per label based on chextX-14 dataset lable count
num_sample_gen_df = pd.read_excel("/home/vault/iwi5/iwi5047h/ConditionalProGAN/cPRO_classmap.xlsx")

label_names=num_sample_gen_df['label_name'].tolist()
num_smaples=num_sample_gen_df['num_smaples'].tolist()
alpha = 0.715
print(f'Alpha {alpha} is used for for this sythetic image generation')
for i in range(len(label_names)):   
    label_dir = os.path.join(TARGET_DIR,label_names[i])
    generate_examples_with_class(gen=gen,label_idx = torch.tensor([i]),alpha=alpha,sample_dir=label_dir, steps=step, n=num_smaples[i])


