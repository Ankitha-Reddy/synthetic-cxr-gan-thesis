import cxr_dataset as CXR
import eval_model as E
import model as M


# you will need to customize PATH_TO_IMAGES to where you have uncompressed
# NIH images
# PATH_TO_IMAGES = "/home/vault/iwi5/iwi5047h/Lung_Disease_Classification_Network/CheXNet/ChestX-ray14/images/images"
# CSV_FILE = '/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/nih_labels.csv'
PATH_TO_IMAGES = '/home/woody/iwi5/iwi5047h/cPRO_a0715_Syn_Img_all'
CSV_FILE='/home/vault/iwi5/iwi5047h/reproduce-chexnet-master/cPro_A0715_synthetic_img_labels_all_fold.csv'
WEIGHT_DECAY = 1e-4
LEARNING_RATE = 0.01
preds, aucs = M.train_cnn(PATH_TO_IMAGES, CSV_FILE,LEARNING_RATE, WEIGHT_DECAY)

