import torch
from math import log2



ngpu = 4
DEVICE = torch.device("cuda" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
START_TRAIN_AT_IMG_SIZE = 128
DATASET = '/home/vault/iwi5/iwi5047h/Lung_Disease_Classification_Network/CheXNet/PGGAN/images/'
SAVE_MODEL = True
LOAD_MODEL = False
LEARNING_RATE = 1e-3
BATCH_SIZES = [32, 32, 32, 16, 16, 16, 16, 8, 4]
CHANNELS_IMG = 3
Z_DIM = 256  # should be 512 in original paper
IN_CHANNELS = 256  # should be 512 in original paper
CRITIC_ITERATIONS = 1
LAMBDA_GP = 10
PROGRESSIVE_EPOCHS = [100] * len(BATCH_SIZES)
FIXED_NOISE = torch.randn(8, Z_DIM, 1, 1).to(DEVICE)
NUM_WORKERS = 4
LOAD_GEN_DIR = '/home/vault/iwi5/iwi5047h/pggan_nopl/Results/checkpoints/26032022_185615/512/generator.pth'
LOAD_CRITIC_DIR = '/home/vault/iwi5/iwi5047h/pggan_nopl/Results/checkpoints/26032022_185615/512/critic.pth'