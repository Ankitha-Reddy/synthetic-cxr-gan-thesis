from pyexpat import model
from tkinter import image_names
import torch
import os
import torch.nn as nn
import pandas as pd
from torchvision.io import read_image
from torchvision import transforms, utils
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
from torchvision.transforms import Resize
import sklearn
import sklearn.metrics as sklm
from torch.autograd import Variable
import numpy as np
import time
import eval_model as E
from PIL import Image
from eval_model import make_pred_multilabel


ngpu = 1
device = torch.device("cuda" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
IMAGE_SIZE = 256
BATCH_SIZE = 16
 # use imagenet mean,std for normalization
classifier_mean = [0.485, 0.456, 0.406]
classifier_std = [0.229, 0.224, 0.225]

gen_mean=[0.5,0.5,0.5]
gen_std=[0.5,0.5,0.5]


data_transforms = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(classifier_mean, classifier_std)])


class CXRDataset(Dataset):

    def __init__(self,path_to_images,transform=None):

        self.transform = transform
        self.path_to_images = path_to_images
        self.image_list = os.listdir(path_to_images)
        self.df=pd.DataFrame({'Image_Index':self.image_list})
        self.df['label']=0
        self.df = self.df.set_index("Image_Index")
        self.PRED_LABEL = [
            'Atelectasis',
            'Cardiomegaly',
            'Effusion',
            'Infiltration',
            'Mass',
            'Nodule',
            'Pneumonia',
            'Pneumothorax',
            'Consolidation',
            'Edema',
            'Emphysema',
            'Fibrosis',
            'Pleural_Thickening',
            'Hernia']
        RESULT_PATH = "results/"

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image = Image.open(os.path.join(self.path_to_images,self.image_list[idx]))
        image = image.convert('RGB')
        label = np.zeros(len(self.PRED_LABEL), dtype=int)
        if self.transform:
            image = self.transform(image)

        return image, label




# PATH_TO_IMAGES = "/home/vault/iwi5/iwi5047h/pggan_nopl/Results/saved_imgs"
# PATH_TO_IMAGES = "//home/vault/iwi5/iwi5047h/pggan_nopl/Results/20k_by_classname/Atelectasis" - Synthetic non conditional images
# PATH_TO_IMAGES = "/home/vault/iwi5/iwi5047h/Lung_Disease_Classification_Network/CheXNet/PGGAN/images/Pneumothorax"
# PATH_TO_IMAGES = "/home/woody/iwi5/iwi5047h/cPro_Syn_Img/Pneumothorax"
PATH_TO_IMAGES = "/home/woody/iwi5/iwi5047h/Synthetic_CXR/Synthetic_CXRs/Truncated_Sampling/Images"
#PATH_TO_IMAGES = "/home/vault/iwi5/iwi5047h/Lung_Disease_Classification_Network/CheXNet/ChestX-ray14/images/images"
checkpoint_best = torch.load('/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/results/checkpoint',map_location='cuda')
model = checkpoint_best['model']

model.train(False)

# create dataloader
dataset = CXRDataset(path_to_images=PATH_TO_IMAGES,transform=data_transforms)
dataloader = torch.utils.data.DataLoader(dataset, BATCH_SIZE, shuffle=False, num_workers=8)

# create empty dfs
pred_df = pd.DataFrame(columns=["Image_Index","Predicted_Label"])

 # iterate over dataloader
for i, data in enumerate(dataloader):

    inputs, labels = data
    inputs, labels = Variable(inputs.cuda()), Variable(labels.cuda())

    true_labels = labels.cpu().data.numpy()
    batch_size = true_labels.shape

    outputs = model(inputs)
    probs = outputs.cpu().data.numpy()

    # get predictions and true values for each item in batch
    for j in range(0, batch_size[0]):
        thisrow = {}
        thisrow["Image_Index"] = dataset.df.index[BATCH_SIZE * i + j]
        thisrow["Predicted_Label"]=dataset.PRED_LABEL[np.argmax(probs[j])]
        for k in range(len(dataset.PRED_LABEL)):
            thisrow["prob_" + dataset.PRED_LABEL[k]] = probs[j, k]
        pred_df = pred_df.append(thisrow, ignore_index=True)

    if(i % 10 == 0):
        print(str(i * BATCH_SIZE))

timestamp = time.strftime("%H%M%S") + '_' + time.strftime("%d%m%Y")
file_name=f'/home/vault/iwi5/iwi5047h/PGGAN/Results/predictions/prediction_{timestamp}.csv'

pred_df.to_csv(file_name, index=False)




