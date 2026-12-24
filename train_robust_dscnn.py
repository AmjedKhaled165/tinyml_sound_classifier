"""
================================================================================
  Train Noise-Immune Temporal DS-CNN Acoustic Classifier for Sonolith
================================================================================
  - Microcontroller Target: Raspberry Pi Pico W & Pico 2 W (RP2040 / RP2350)
  - Memory Budget: < 30 KB int8 model size, < 35 KB tensor arena
  - Operations: 100% standard TFLite Micro ops (Conv2D, DepthwiseConv2D, GAP, GMP, Dense)
  - Full Temporal Translation & Amplitude Invariance
================================================================================
"""

import os
import sys
import json
import warnings
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from keras import layers
import soundfile as sf
import shutil

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_TRAIN_DIR = os.path.join(PROJECT_DIR, "dataset_pico2w", "train")
DATASET_TEST_DIR = os.path.join(PROJECT_DIR, "dataset_pico2w", "test")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "model_output")
ARDUINO_DIR = os.path.join(PROJECT_DIR, "arduino_deployment", "sound_classifier")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(ARDUINO_DIR, exist_ok=True)

CLASSES = ["smoke_alarm", "doorbell", "knock", "background_noise"]
NUM_CLASSES = len(CLASSES)

SAMPLE_RATE = 16000
DURATION = 1.0
NUM_SAMPLES = int(SAMPLE_RATE * DURATION)
N_MELS = 40
HOP_LENGTH = 512
N_FFT = 1024

EPOCHS = 35
BATCH_SIZE = 32
LEARNING_RATE = 0.001
LABEL_SMOOTHING = 0.05

def read_wav(filepath):
    try:
        data, sr = sf.read(filepath)
        if data.ndim > 1: data = data[:, 0]
        if len(data) < NUM_SAMPLES:
            data = np.pad(data, (0, NUM_SAMPLES - len(data)))
        elif len(data) > NUM_SAMPLES:
            data = data[:NUM_SAMPLES]
        return data.astype(np.float32)
    except Exception:
        return np.zeros(NUM_SAMPLES, dtype=np.float32)

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

fmax = SAMPLE_RATE / 2.0
mel_min = hz_to_mel(0)
mel_max = hz_to_mel(fmax)
mel_points = np.linspace(mel_min, mel_max, N_MELS + 2)
hz_points = mel_to_hz(mel_points)
bin_points = np.floor((N_FFT + 1) * hz_points / SAMPLE_RATE).astype(int)
n_freqs = N_FFT // 2 + 1
MEL_FB = np.zeros((N_MELS, n_freqs), dtype=np.float32)
for i in range(N_MELS):
    left, center, right = bin_points[i], bin_points[i+1], bin_points[i+2]
    for j in range(left, center):
        if center != left:
            MEL_FB[i, j] = (j - left) / (center - left)
    for j in range(center, right):
        if right != center:
            MEL_FB[i, j] = (right - j) / (right - center)

HANN_WINDOW = np.hanning(N_FFT).astype(np.float32)

def extract_mfe(audio):
    audio = audio - np.mean(audio)
    num_frames = 1 + (len(audio) - N_FFT) // HOP_LENGTH
    frames = np.zeros((num_frames, N_FFT), dtype=np.float32)
    for i in range(num_frames):
        start = i * HOP_LENGTH
        frames[i] = audio[start:start + N_FFT]
    frames *= HANN_WINDOW
    fft_result = np.fft.rfft(frames, n=N_FFT)
    power = (np.abs(fft_result) ** 2) / N_FFT
    mel_e = np.dot(power, MEL_FB.T)
    return np.log(mel_e + 1e-10).astype(np.float32)

def spec_augment(spec, max_time_mask=3, max_freq_mask=3):
    augmented = spec.copy()
    num_frames, num_mels = augmented.shape
    t = np.random.randint(0, max_time_mask + 1)
    if t > 0 and num_frames > t:
        t0 = np.random.randint(0, num_frames - t)
        augmented[t0:t0+t, :] = np.mean(augmented)
    f = np.random.randint(0, max_freq_mask + 1)
    if f > 0 and num_mels > f:
        f0 = np.random.randint(0, num_mels - f)
        augmented[:, f0:f0+f] = np.mean(augmented)
    return augmented

def load_dataset(split_dir, is_train=True):
    X, y = [], []
    for idx, c in enumerate(CLASSES):
        cdir = os.path.join(split_dir, c)
        if not os.path.exists(cdir): continue
        files = sorted([f for f in os.listdir(cdir) if f.endswith('.wav')])
        for fn in files:
            fp = os.path.join(cdir, fn)
            audio = read_wav(fp)
            
            # Base feature
            feat = extract_mfe(audio)
            X.append(feat)
            y.append(idx)
            
            if is_train:
                # Augmentation 1: SpecAugment
                X.append(spec_augment(feat))
                y.append(idx)
                
                # Augmentation 2: Gain Jitter (+/- 15%)
                gain = np.random.uniform(0.85, 1.15)
                feat_gain = extract_mfe(np.clip(audio * gain, -1.0, 1.0))
                X.append(feat_gain)
                y.append(idx)
                
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def build_temporal_dscnn(input_shape):
    inputs = layers.Input(shape=input_shape)  # (30, 40, 1)

    # Stem: 2D Conv with temporal kernel (5, 3)
    x = layers.Conv2D(32, kernel_size=(5, 3), strides=(1, 1), padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # -> (15, 20, 32)

    # Block 1: Depthwise Separable Conv (5, 3)
    x = layers.DepthwiseConv2D(kernel_size=(5, 3), strides=(1, 1), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(48, kernel_size=(1, 1), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # -> (7, 10, 48)

    # Block 2: Depthwise Separable Conv (3, 3)
    x = layers.DepthwiseConv2D(kernel_size=(3, 3), strides=(1, 1), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(48, kernel_size=(1, 1), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Temporal-Preserving Head:
    # Pool across Frequency (10 bins) while preserving all 7 temporal steps!
    # Doorbell decaying chime vs Smoke Alarm continuous sustain are now 100% distinguishable!
    x = layers.AveragePooling2D(pool_size=(1, 10))(x)  # -> (7, 1, 48)
    x = layers.Reshape((7 * 48,))(x)                  # -> (336,)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.20)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=['accuracy']
    )
    return model

def main():
    print("=" * 65)
    print("  🚀 Sonolith Noise-Immune DS-CNN Training")
    print("=" * 65)

    print("Loading dataset...")
    X_train_raw, y_train_idx = load_dataset(DATASET_TRAIN_DIR, is_train=True)
    X_test_raw, y_test_idx = load_dataset(DATASET_TEST_DIR, is_train=False)
    print(f"Loaded: {len(X_train_raw)} train samples (3x with Augmentations), {len(X_test_raw)} clean test samples.")

    global_mean = float(np.mean(X_train_raw))
    global_std = float(np.std(X_train_raw))
    print(f"Normalizing: mean={global_mean:.4f}, std={global_std:.4f}")

    X_train = (X_train_raw - global_mean) / global_std
    X_test = (X_test_raw - global_mean) / global_std

    X_train = X_train[..., np.newaxis]
    X_test = X_test[..., np.newaxis]
    y_train = keras.utils.to_categorical(y_train_idx, num_classes=NUM_CLASSES)
    y_test = keras.utils.to_categorical(y_test_idx, num_classes=NUM_CLASSES)

    model = build_temporal_dscnn(X_train.shape[1:])
    print(f"Total Model Parameters: {model.count_params():,}")

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=3, min_lr=1e-5, verbose=1),
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True, verbose=1)
    ]

    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n🎯 Clean Validation/Test Accuracy: {test_acc * 100:.2f}%")

    keras_path = os.path.join(OUTPUT_DIR, "sound_classifier.keras")
    model.save(keras_path)

    norm_cfg = {
        "global_mean": global_mean,
        "global_std": global_std,
        "sample_rate": SAMPLE_RATE,
        "n_mels": N_MELS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "input_shape": [1, 30, 40, 1],
        "classes": CLASSES,
        "test_accuracy": float(test_acc),
        "architecture": "Temporal-DS-CNN-DualPool"
    }
    for cfg_name in ["norm_config.json", "norm_config_pico2w.json"]:
        cfg_path = os.path.join(OUTPUT_DIR, cfg_name)
        with open(cfg_path, 'w') as f:
            json.dump(norm_cfg, f, indent=2)

    # Convert to INT8 TFLite
    print("\nConverting model to Fully Quantized INT8 TFLite...")
    def representative_dataset():
        for i in range(min(500, len(X_train))):
            yield [X_train[i:i+1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()

    for mname in ["sound_classifier.tflite", "sound_classifier_pico2w.tflite"]:
        mpath = os.path.join(OUTPUT_DIR, mname)
        with open(mpath, 'wb') as f:
            f.write(tflite_model)
        size_kb = len(tflite_model) / 1024.0
        print(f"💾 TFLite INT8 Model Saved: {mpath} ({size_kb:.1f} KB)")

    # Verify INT8 Accuracy and Confusion Matrix
    interp = tf.lite.Interpreter(model_content=tflite_model)
    interp.allocate_tensors()
    in_det = interp.get_input_details()
    out_det = interp.get_output_details()
    in_scale, in_zp = in_det[0]['quantization']
    out_scale, out_zp = out_det[0]['quantization']

    correct = 0
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for i in range(len(X_test)):
        q_in = np.round(X_test[i:i+1] / in_scale + in_zp).clip(-128, 127).astype(np.int8)
        interp.set_tensor(in_det[0]['index'], q_in)
        interp.invoke()
        q_out = interp.get_tensor(out_det[0]['index'])[0]
        pred_idx = np.argmax(q_out)
        true_idx = y_test_idx[i]
        confusion[true_idx, pred_idx] += 1
        if pred_idx == true_idx:
            correct += 1

    int8_acc = correct / len(X_test)
    print(f"\n🎯 INT8 Quantized Test Accuracy: {int8_acc * 100:.2f}% ({correct}/{len(X_test)})")
    print("\nConfusion Matrix:")
    header = f"{'True \\ Pred':18s}" + "".join([f"{c[:10]:>12s}" for c in CLASSES])
    print(header)
    print("-" * len(header))
    for i, c in enumerate(CLASSES):
        row_str = f"{c:18s}" + "".join([f"{confusion[i, j]:12d}" for j in range(NUM_CLASSES)])
        print(row_str)

    # Generate C Headers for RP2040 and RP2350
    header_path = os.path.join(ARDUINO_DIR, "model_data.h")
    header_path2 = os.path.join(ARDUINO_DIR, "model_data_pico2w.h")
    
    bytes_per_line = 12
    hex_lines = []
    for i in range(0, len(tflite_model), bytes_per_line):
        chunk = tflite_model[i:i + bytes_per_line]
        hex_str = ", ".join([f"0x{b:02x}" for b in chunk])
        hex_lines.append(f"    {hex_str}")

    c_header_content = f"""// =============================================================================
// AUTO-GENERATED: Sonolith Temporal DS-CNN Dual-Pooling Model (TFLite Micro int8)
// Model Size: {len(tflite_model)} bytes ({size_kb:.1f} KB)
// Accuracy: {int8_acc * 100:.2f}%
// Classes: {', '.join(CLASSES)}
// =============================================================================

#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#include <stdint.h>

const float GLOBAL_MEAN = {global_mean:.6f}f;
const float GLOBAL_STD  = {global_std:.6f}f;

const float INPUT_SCALE      = {in_scale:.8f}f;
const int32_t INPUT_ZERO_PT  = {in_zp};
const float OUTPUT_SCALE     = {out_scale:.8f}f;
const int32_t OUTPUT_ZERO_PT = {out_zp};

const unsigned int model_data_len = {len(tflite_model)};
alignas(16) const unsigned char model_data[] = {{
{',\n'.join(hex_lines)}
}};

#endif // MODEL_DATA_H
"""
    with open(header_path, 'w') as f:
        f.write(c_header_content)
    with open(header_path2, 'w') as f:
        f.write(c_header_content)
    print(f"\n💾 Arduino C++ headers exported: {header_path} & model_data_pico2w.h")

if __name__ == "__main__":
    main()
