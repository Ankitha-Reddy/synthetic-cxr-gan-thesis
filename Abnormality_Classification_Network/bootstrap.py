from statistics import mode
import numpy as np
import pandas as pd
from sklearn import metrics
from torchvision import transforms, utils
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from torch.autograd import Variable
import os
from PIL import Image
import torch
import time
import scipy.stats as st

timestampDate = time.strftime("%d%m%Y%H%M%S")


# checkpoint_best = torch.load('/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/results/checkpoint_synth_a0715',map_location='cuda')
checkpoint_best = torch.load('/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/results/checkpoint',map_location='cuda')
num_of_bootstrap = 400
file_name =  'AUC_Synth_images_bootstrapped_on_real_model_'+timestampDate+'.txt'
file_name_CI = 'AUC_Mean_CI_Synth_images_bootstrapped_on_real_model_'+timestampDate+'.txt'
path_to_labels = '/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/cPro_A0715_synthetic_img_labels_all_fold.csv'
path_to_images = '/home/woody/iwi5/iwi5047h/cPRO_a0715_Syn_Img_all'
# path_to_labels = "/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/nih_labels.csv"
# path_to_images = "/home/vault/iwi5/iwi5047h/Lung_Disease_Classification_Network/CheXNet/ChestX-ray14/images/images"

 # use imagenet mean,std for normalization
classifier_mean = [0.485, 0.456, 0.406]
classifier_std = [0.229, 0.224, 0.225]

data_transforms = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(classifier_mean, classifier_std)])

class CXRDataset(Dataset):

    def __init__(self,path_to_images,df,transform,path_to_labels=None,fold='test'):

        self.transform = transform
        self.path_to_images = path_to_images
        self.df=df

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
        self.image_labels=self.df[self.PRED_LABEL]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        image = Image.open(os.path.join(self.path_to_images,self.df.index[idx]))
        image = image.convert('RGB')

        if self.transform:
            image = self.transform(image)

        label = np.array(self.image_labels.iloc[idx,:])

        return (image, label)





def make_pred_multilabel(data_transforms, model, PATH_TO_IMAGES, num_of_bootstrap, path_to_labels, file_name, file_name_CI):

    # calc preds in batches of 16, can reduce if your GPU has less RAM
    BATCH_SIZE = 64

    # create dataloader
    print(f'Reading data from {path_to_labels}')

    start_time=time.time()
    df = pd.read_csv(path_to_labels)
    df = df[df['fold']!='train'].reset_index(drop=True)
    dataset = CXRDataset(path_to_images=PATH_TO_IMAGES,df=df,path_to_labels=path_to_labels,transform=data_transforms)
    print(f'time to load dataset {time.time()-start_time} seconds')

    # create empty dfs
    label_names=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis',  'Pleural_Thickening','Hernia']
    auc_dict={}
    for col in label_names:
       auc_dict[col]=[] 

    
    #bootstrapped_scores = []
    #f = open("/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/results/bootstrap/" + file_name , "w+")
    # f.write('AUC_bootstrapped\n')

    bt_time=time.time()
    for b_num in range(num_of_bootstrap):

        bt_in_time=time.time()
        pred_df = pd.DataFrame(columns=["Image_Index"])
        true_df = pd.DataFrame(columns=["Image_Index"])
        # iterate over dataloader
    
        print(f'Bootstrap iteration {b_num} started')

        str_data,_ = train_test_split(df, test_size=0.15,stratify=df['Finding_Labels'])
        sr_sampler = SubsetRandomSampler(str_data.index.tolist())
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE,num_workers=8,sampler=sr_sampler)
         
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
                truerow = {}
                thisrow["Image_Index"] = dataset.df.index[BATCH_SIZE * i + j]
                truerow["Image_Index"] = dataset.df.index[BATCH_SIZE * i + j]

                # iterate over each entry in prediction vector; each corresponds to
                # individual label
                for k in range(len(dataset.PRED_LABEL)):
                    thisrow["prob_" + dataset.PRED_LABEL[k]] = probs[j, k]
                    truerow[dataset.PRED_LABEL[k]] = true_labels[j, k]

                pred_df = pred_df.append(thisrow, ignore_index=True)
                true_df = true_df.append(truerow, ignore_index=True)
    
            # if(i % 100 == 0):
            #     print(str(i * BATCH_SIZE))

        print(f'Calculating AUC for boostrap iteration {b_num}')

        # calc AUCs
        for column in label_names:
            # true_df.to_csv("/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/results/bootstrap/dummy_file.csv")

            actual = true_df[column]
            predicted = pred_df["prob_" + column]
            auc_dict[column].append(metrics.roc_auc_score(actual.values.astype(int), predicted.values))
        print(f'time take to finsh iteration {b_num} is {time.time()-bt_in_time} seconds')


    
    print('Calculating AUC statistics')
   

    #AUC confidence intervals
    auc_label_mean=[]
    confidence_lower=[]
    confidence_upper=[]
    for col in label_names:
        auc_vals=auc_dict[col]
        avg=np.mean(auc_vals)
        auc_ci_lower,auc_ci_upper=st.norm.interval(alpha=0.95, loc=avg, scale=st.sem(auc_vals))
        auc_label_mean.append(avg)
        confidence_lower.append(auc_ci_lower)
        confidence_upper.append(auc_ci_upper)

    auc_df=pd.DataFrame(auc_dict)
    auc_ci=pd.DataFrame({'Labels':label_names,'AUC_Mean':auc_label_mean,'Confidence_Lower':confidence_lower,'Confidence_Upper':confidence_upper})
    
    print( f'Writing AUC and AUC CI to files {file_name} and {file_name_CI} in folder /home/vault/iwi5/iwi5047h/reproduce-chexnet-master/results/bootstrap/')
    auc_df.to_csv('/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/results/bootstrap/'+file_name,index=False)
    auc_ci.to_csv('/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/results/bootstrap/'+file_name_CI,index=False)

    print(f'time take to finsh {num_of_bootstrap} bootstrap iterations is {time.time()-bt_time} seconds')
    print(' Bootstrap Job is finished')
        


if __name__ == '__main__':
    model = checkpoint_best['model']
    model.train(False)
    make_pred_multilabel(data_transforms=data_transforms, model=model, 
    PATH_TO_IMAGES=path_to_images,num_of_bootstrap=num_of_bootstrap, path_to_labels=path_to_labels, 
    file_name=file_name, file_name_CI=file_name_CI)