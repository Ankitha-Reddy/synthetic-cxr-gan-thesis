import torch
from math import log2


use_ema=False
num_classes=15
ngpu = 1
DEVICE = torch.device("cuda" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
START_TRAIN_AT_IMG_SIZE = 128
DATASET = '/home/vault/iwi5/iwi5047h/Lung_Disease_Classification_Network/CheXNet/PGGAN/images/'
SAVE_MODEL = True
LOAD_MODEL = True
LEARNING_RATE = 1e-3
BATCH_SIZES = [16, 16, 16, 16, 16, 16, 14, 8, 3]
CHANNELS_IMG = 3
Z_DIM = 256  # should be 512 in original paper
IN_CHANNELS = 256  # should be 512 in original paper
CRITIC_ITERATIONS = 1
LAMBDA_GP = 10
PROGRESSIVE_EPOCHS = [150] * len(BATCH_SIZES)
FIXED_NOISE = torch.randn(8, Z_DIM, 1, 1).to(DEVICE)
NUM_WORKERS = 4
LOAD_GEN_DIR = '/home/vault/iwi5/iwi5047h/ConditionalProGAN/Results/checkpoints/12052022_212706/128/generator.pth'
LOAD_CRITIC_DIR = '/home/vault/iwi5/iwi5047h/ConditionalProGAN/Results/checkpoints/12052022_212706/128/critic.pth'
CLASS_NAMES = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia']