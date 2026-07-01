import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers
from tensorflow.keras.applications import ResNet50
from collections import Counter
import os

# load data
labels_mat = scipy.io.loadmat("imagelabels.mat")
setid_mat  = scipy.io.loadmat("setid.mat")

all_labels = labels_mat['labels'][0] - 1
train_ids  = setid_mat['trnid'][0]
valid_ids  = setid_mat['valid'][0]
test_ids   = setid_mat['tstid'][0]

print(f"train: {len(train_ids)} | valid: {len(valid_ids)} | test: {len(test_ids)}")

# show sample images
sample_ids = np.random.choice(train_ids, 15, replace=False)

fig, axes = plt.subplots(3, 5, figsize=(15, 9))
fig.suptitle('Sample Images - Oxford 102 Flower Dataset', fontsize=14)

for ax, img_id in zip(axes.flatten(), sample_ids):
    img = Image.open(f"jpg/image_{img_id:05d}.jpg")
    ax.imshow(img)
    ax.set_title(f"class {all_labels[img_id - 1] + 1}")
    ax.axis('off')

plt.tight_layout()
plt.savefig("Outputs/01_sample_images.png")
plt.show()

# data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.5, 1.5],
)

test_datagen = ImageDataGenerator(rescale=1./255)

sample_img = np.array(Image.open(f"jpg/image_{train_ids[0]:05d}.jpg").resize((224, 224)))
sample_img = sample_img.reshape((1,) + sample_img.shape)

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Data Augmentation', fontsize=13)

axes[0, 0].imshow(sample_img[0].astype('uint8'))
axes[0, 0].set_title('Original')
axes[0, 0].axis('off')

aug_gen = train_datagen.flow(sample_img, batch_size=1)
for i in range(9):
    ax = axes.flatten()[i + 1]
    aug_img = aug_gen[0][0]
    ax.imshow(aug_img)
    ax.set_title(f'Augmented {i+1}')
    ax.axis('off')

plt.tight_layout()
plt.savefig("Outputs/02_augmentation.png")
plt.show()

# prepare dataset
IMAGE_SIZE  = 224
BATCH_SIZE  = 32
NUM_CLASSES = 102

def load_dataset(ids, labels, shuffle=False):
    paths = [f"jpg/image_{i:05d}.jpg" for i in ids if os.path.exists(f"jpg/image_{i:05d}.jpg")]
    lbls  = [labels[i - 1] for i in ids if os.path.exists(f"jpg/image_{i:05d}.jpg")]

    def load_image(path, label):
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE])
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, lbls))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(buffer_size=2000)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = load_dataset(train_ids, all_labels, shuffle=True)
valid_ds = load_dataset(valid_ids, all_labels)
test_ds  = load_dataset(test_ids,  all_labels)

# build model - ResNet50 with transfer learning
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
base_model.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
output = layers.Dense(NUM_CLASSES, activation='softmax')(x)

model = tf.keras.Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# train
NUM_EPOCHS = 15

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2),
]

history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=NUM_EPOCHS,
    callbacks=callbacks,
    verbose=1
)

model.save('Outputs/flower_model.keras')

# plot loss and accuracy
hist = history.history
epochs_range = range(1, len(hist['loss']) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Training Results - ResNet50', fontsize=14)

ax1.plot(epochs_range, hist['loss'],     'b-o', label='Train Loss')
ax1.plot(epochs_range, hist['val_loss'], 'r-o', label='Validation Loss')
ax1.set_title('Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(epochs_range, [a*100 for a in hist['accuracy']],     'b-o', label='Train Accuracy')
ax2.plot(epochs_range, [a*100 for a in hist['val_accuracy']], 'r-o', label='Validation Accuracy')
ax2.set_title('Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("Outputs/03_loss_accuracy.png")
plt.show()

# evaluate on test set
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"Test Accuracy: {test_acc*100:.2f}%")

# confusion matrix
all_preds, all_true = [], []
for images, labels_batch in test_ds:
    preds = model.predict(images, verbose=0)
    all_preds.extend(np.argmax(preds, axis=1))
    all_true.extend(labels_batch.numpy())

all_preds = np.array(all_preds)
all_true  = np.array(all_true)

N    = 20
mask = (all_true < N) & (all_preds < N)
cm   = confusion_matrix(all_true[mask], all_preds[mask])

fig, ax = plt.subplots(figsize=(14, 12))
disp = ConfusionMatrixDisplay(cm, display_labels=[f'class {i+1}' for i in range(N)])
disp.plot(ax=ax, cmap='Blues', colorbar=True, xticks_rotation=45)
ax.set_title(f'Confusion Matrix (first 20 classes) - Accuracy: {test_acc*100:.2f}%', fontsize=13)
plt.tight_layout()
plt.savefig("Outputs/04_confusion_matrix.png")
plt.show()

# error analysis
wrong_mask  = all_preds != all_true
wrong_true  = all_true[wrong_mask]
total_count = Counter(all_true)
error_count = Counter(wrong_true)

error_rates   = {c: error_count.get(c, 0) / total_count[c] for c in total_count}
worst_classes = sorted(error_rates.items(), key=lambda x: x[1], reverse=True)[:15]

classes_w = [f'class {c+1}' for c, _ in worst_classes]
rates_w   = [r * 100 for _, r in worst_classes]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(classes_w, rates_w, color='salmon', edgecolor='darkred', alpha=0.8)
ax.set_xlabel('Error Rate (%)')
ax.set_title('Top 15 Most Confused Classes', fontsize=13)
ax.axvline(x=50, color='red', linestyle='--', alpha=0.5, label='50%')
ax.legend()
for bar, rate in zip(bars, rates_w):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f'{rate:.1f}%', va='center', fontsize=9)
plt.tight_layout()
plt.savefig("Outputs/05_error_analysis.png")
plt.show()

print(f"\ntrain acc: {hist['accuracy'][-1]*100:.2f}%")
print(f"valid acc: {hist['val_accuracy'][-1]*100:.2f}%")
print(f"test acc:  {test_acc*100:.2f}%")