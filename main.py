import numpy as np 
import matplotlib.pyplot as plt 
import scipy.io
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import tensorflow as tf
from PIL import Image  #برای فرخوانی کردن تصاویر از ش استفاده میکنیم
from tensorflow.keras.preprocessing.image import ImageDataGenerator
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

# برای train - با تغییرات
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.5, 1.5],  # روشنایی تصادفی
)

# برای test و validation - فقط نرمال‌سازی، بدون تغییر
test_datagen = ImageDataGenerator(rescale=1./255)
# یه تصویر نمونه از train بگیر
sample_img = np.array(Image.open(f"jpg/image_{train_ids[0]:05d}.jpg").resize((224, 224)))
sample_img = sample_img.reshape((1,) + sample_img.shape)

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Data Augmentation', fontsize=13)

# تصویر اصلی
axes[0, 0].imshow(sample_img[0].astype('uint8'))
axes[0, 0].set_title('Original')
axes[0, 0].axis('off')

# 9 نسخه Augmentation شده
aug_gen = train_datagen.flow(sample_img, batch_size=1)
for i, ax in enumerate(axes.flatten()[1:]):
    aug_img = next(aug_gen)[0]
    ax.imshow(aug_img)
    ax.set_title(f'Augmented {i+1}')
    ax.axis('off')

plt.tight_layout()
plt.savefig("Outputs/02_augmentation.png")
plt.show()