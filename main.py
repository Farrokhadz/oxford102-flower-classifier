import numpy as np 
import matplotlib.pyplot as plt 
import scipy.io
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import tensorflow as tf
from PIL import Image  #برای فرخوانی کردن تصاویر از ش استفاده میکنیم

IMAGE_DIR = "jpg"

# لود کردن فایل‌های استاد
labels_mat = scipy.io.loadmat("imagelabels.mat")
setid_mat  = scipy.io.loadmat("setid.mat")

all_labels = labels_mat['labels'][0] - 1  # برچسب هر تصویر (0 تا 101)
train_ids  = setid_mat['trnid'][0]        # شناسه تصاویر train
valid_ids  = setid_mat['valid'][0]        # شناسه تصاویر validation  
test_ids   = setid_mat['tstid'][0]        # شناسه تصاویر test

sample_ids = np.random.choice(train_ids, 15, replace=False)

fig, axes = plt.subplots(3, 5, figsize=(15, 9))
fig.suptitle('Sample of images oxford 102 Flower Dataset', fontsize=14)

for ax, img_id in zip(axes.flatten(), sample_ids):
    img = Image.open(f"jpg/image_{img_id:05d}.jpg")
    ax.imshow(img)
    ax.set_title(f"class {all_labels[img_id - 1]+1}")
    ax.axis('off')

plt.tight_layout()
plt.savefig("Outputs/01_sample_images.png")
plt.show()