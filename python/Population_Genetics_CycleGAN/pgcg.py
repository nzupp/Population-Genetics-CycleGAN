# Adapted from the TensorFlow CycleGAN tutorial:
# https://www.tensorflow.org/tutorials/generative/cyclegan

import random
import time
import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

# Paths on HPC
CH1 = "/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1"
FULL_DIR = f"{CH1}/preprocess/allel_stats/full_all"
SUB_DIR = f"{CH1}/preprocess/allel_stats/subsamples_all"
OUT = f"{CH1}/Population_Genetics_CycleGAN/"

FEATURES = ["pi", "tajima_d", "maf", "seg_sites", "h_mean", "h_std"]
KEYS = ["chrom", "window_start"]
POPS = ["CEU", "CHB", "YRI"]
NS = [5, 10, 15, 20]
REPS = list(range(1, 11))
FOLDS = list(range(1, 11))

# Model params
AUTOTUNE = tf.data.AUTOTUNE
EPOCHS = 30
CAL_EPOCHS = 5
BATCH = 256
LR = 1e-5
TAU = 0.05
SEED = 1

WEIGHTS = ["gen_g_loss", "gen_f_loss", "cycle_loss", "spear_loss", "id_loss_x", "id_loss_y"]

def load_full(pop):
    return pd.read_csv(f"{FULL_DIR}/{pop}.csv").dropna(subset=FEATURES)

def load_sub(pop, n, rep):
    return pd.read_csv(f"{SUB_DIR}/{pop}_subsample{n}_replicate{rep}.csv").dropna(subset=FEATURES)

# Bounding maf, floor is lowest, non zero value and pad both sides
def maf_bounds(ref_maf):
    positive_maf = ref_maf[ref_maf > 0]
    floor = float(positive_maf.min())
    
    lower = floor / 2
    upper = 0.5 + floor / 2
    return floor, lower, upper

def prep(x, maf_params):
    floor, lower, upper = maf_params
    x = x.astype(np.float64).copy()
    
    maf_idx = FEATURES.index("maf")
    maf = x[:, maf_idx]
    
    maf = np.clip(maf, floor, 0.5)
    scaled_maf = (maf - lower) / (upper - lower)
    logit_maf = np.log(scaled_maf / (1 - scaled_maf))
    
    x[:, maf_idx] = logit_maf
    return x.astype(np.float32)

class ResGenerator(tf.keras.Model):
    def __init__(self, input_dim, hidden_dim=512):
        super().__init__()
        
        self.hidden1 = tf.keras.layers.Dense(hidden_dim)
        self.bn1 = tf.keras.layers.LayerNormalization()
        
        self.hidden2 = tf.keras.layers.Dense(hidden_dim // 2)
        self.bn2 = tf.keras.layers.LayerNormalization()
        
        self.hidden3 = tf.keras.layers.Dense(hidden_dim // 4)
        self.bn3 = tf.keras.layers.LayerNormalization()
        
        self.output_layer = tf.keras.layers.Dense(input_dim)
        
    def call(self, x, training=False):
        h = tf.nn.relu(self.bn1(self.hidden1(x), training=training))
        h = tf.nn.relu(self.bn2(self.hidden2(h), training=training))
        h = tf.nn.relu(self.bn3(self.hidden3(h), training=training))
        return x + self.output_layer(h)
    
class Discriminator(tf.keras.Model):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        
        self.hidden1 = tf.keras.layers.Dense(hidden_dim)
        self.dropout1 = tf.keras.layers.Dropout(0.3)
        
        self.hidden2 = tf.keras.layers.Dense(hidden_dim // 2)
        self.dropout2 = tf.keras.layers.Dropout(0.3)
        self.hidden3 = tf.keras.layers.Dense(hidden_dim // 4)
        
        self.dropout3 = tf.keras.layers.Dropout(0.3)
        
        self.output_layer = tf.keras.layers.Dense(1)
        
    def call(self, x, training=False):
        h = self.dropout1(tf.nn.relu(self.hidden1(x)), training=training)
        h = self.dropout2(tf.nn.relu(self.hidden2(h)), training=training)
        h = self.dropout3(tf.nn.relu(self.hidden3(h)), training=training)
        return self.output_layer(h)
    
bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real, generated):
    real_loss = bce(tf.ones_like(real), real)
    generated_loss = bce(tf.zeros_like(generated), generated)
    return (real_loss + generated_loss) / 2

def generator_loss(generated):
    return bce(tf.ones_like(generated), generated)

def l1(a, b):
    diff = tf.abs(a-b)
    return tf.reduce_mean(diff)

# Soft spearman for dependence structure (differentiable)
def soft_spearman(x):
    diff = x[:, None, :] - x[None, :, :]
    soft = tf.sigmoid(diff/ TAU)
    ranks = tf.reduce_sum(soft, axis=1)
    
    ranks = ranks - tf.reduce_mean(ranks, axis=0, keepdims=True)
    norm = tf.norm(ranks, axis=0, keepdims=True)
    ranks = ranks / (norm + 1e-8)
    return tf.matmul(ranks, ranks, transpose_a=True)

def checkpoint(ckpt_dir, gen_g, gen_f, disc_x, disc_y, optims, epoch_var, log):
    if not ckpt_dir:
        return None
    ckpt = tf.train.Checkpoint(gen_g=gen_g, 
                                gen_f=gen_f, 
                                disc_x=disc_x, 
                                disc_y=disc_y, 
                                opt_g=optims[0], 
                                opt_f=optims[1], 
                                opt_dx=optims[2], 
                                opt_dy=optims[3], 
                                epoch=epoch_var)
    cp_manager = tf.train.CheckpointManager(ckpt, ckpt_dir, max_to_keep=1)
    if cp_manager.latest_checkpoint:
        ckpt.restore(cp_manager.latest_checkpoint)
        log.write(f"restored {cp_manager.latest_checkpoint} at epoch {int(epoch_var.numpy())}\n")
    return cp_manager
    
def make_ds(a):
    ds = tf.data.Dataset.from_tensor_slices(a)
    ds = ds.shuffle(len(a), seed=SEED)
    return ds.batch(BATCH).prefetch(AUTOTUNE)

def train(x_full, x_sub, target_spear, scales, epochs, log, ckpt_dir=None):
    tf.random.set_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    gen_g, gen_f = ResGenerator(len(FEATURES)), ResGenerator(len(FEATURES))
    disc_x, disc_y = Discriminator((len(FEATURES))), Discriminator((len(FEATURES)))
    optims = [tf.keras.optimizers.Adam(learning_rate=LR, beta_1=0.5) for _ in range(4)]
    epoch_var = tf.Variable(0)
    cp_manager = checkpoint(ckpt_dir, gen_g, gen_f, disc_x, disc_y, optims, epoch_var, log)
    loss_weights = {loss: tf.constant(float(weight)) for loss, weight in scales.items()}
    tgt = tf.constant(target_spear, dtype=tf.float32)
    
    @tf.function
    def step(real_x, real_y):
        with tf.GradientTape(persistent=True) as tape:
            fake_y = gen_g(real_x, training=True)
            cycled_x = gen_f(fake_y, training=True)
            fake_x = gen_f(real_y, training=True)
            cycled_y = gen_g(fake_x, training=True)
            
            same_x = gen_f(real_x, training=True)
            same_y = gen_g(real_y, training=True)
            
            d_real_x = disc_x(real_x, training=True)    
            d_real_y = disc_y(real_y, training=True) 
            d_fake_x = disc_x(fake_x, training=True)    
            d_fake_y = disc_y(fake_y, training=True) 
            
            raw = {"gen_g_loss": generator_loss(d_fake_y), 
                   "gen_f_loss": generator_loss(d_fake_x), 
                   "cycle_loss": l1(real_x, cycled_x) + l1(real_y, cycled_y),
                   "spear_loss": tf.reduce_mean(tf.square(soft_spearman(fake_x) - tgt)),
                   "id_loss_x": l1(real_x, same_x),
                   "id_loss_y": l1(real_y, same_y)}
            
            g_loss = loss_weights["gen_g_loss"] * raw["gen_g_loss"] + loss_weights["cycle_loss"] * raw["cycle_loss"] + loss_weights["id_loss_y"] * raw["id_loss_y"]
            f_loss = loss_weights["gen_f_loss"] * raw["gen_f_loss"] + loss_weights["cycle_loss"] * raw["cycle_loss"] + loss_weights["spear_loss"] * raw["spear_loss"] + loss_weights["id_loss_x"] * raw["id_loss_x"]
            
            raw["disc_x_loss"] = discriminator_loss(d_real_x, d_fake_x)
            raw["disc_y_loss"] = discriminator_loss(d_real_y, d_fake_y)
            
        for loss, model, opt in ((g_loss, gen_g, optims[0]), (f_loss, gen_f, optims[1]), (raw["disc_x_loss"], disc_x, optims[2]), (raw["disc_y_loss"], disc_y, optims[3])):
            gradients = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(gradients, model.trainable_variables))
            
        return raw
    
    ds_x, ds_y = make_ds(x_full), make_ds(x_sub)
    history = []
    while int(epoch_var.numpy()) < epochs:
        t0 = time.time()
        
        logs = []
        for bx, by in tf.data.Dataset.zip((ds_x, ds_y)):
            raw = step(bx, by)
            losses = {}
            for loss, value in raw.items():
                losses[loss] = float(value)
            logs.append(losses)
        
        epoch_var.assign_add(1)
        m = pd.DataFrame(logs).mean()
        history.append(m)
        epoch = int(epoch_var.numpy())
        elapsed = time.time() - t0
        loss_string = " ".join(f"{loss} {value:.4f}" for loss, value in m.items())
        log.write(f"epoch {epoch}/{epochs} ({elapsed:.0f}s): {loss_string}\n")
        log.flush()
        if cp_manager:
            cp_manager.save()
    
    return gen_f, (pd.DataFrame(history).mean() if history else None)

# Prep full and subsample data for training, hold out rep k
def setup(full_df, pop, n, k):
    src = pd.concat([load_sub(pop, n, r) for r in REPS if r != k])
    maf_params = maf_bounds(full_df["maf"].values)

    x_full = prep(full_df[FEATURES].values, maf_params)
    x_sub = prep(src[FEATURES].values, maf_params)

    scaler = StandardScaler().fit(x_full)
    x_full_scaled = scaler.transform(x_full).astype(np.float32)
    x_subsamples_scaled = scaler.transform(x_sub).astype(np.float32)

    target_spear = spearmanr(full_df[FEATURES].values)[0]

    return x_full_scaled, x_subsamples_scaled, scaler, maf_params, target_spear

# Transform a subsample through gen_f back to original space
def apply_f(gen_f, scaler, maf_params, sub):
    floor, lower, upper = maf_params
    
    x_sub = prep(sub[FEATURES].values, maf_params)
    x_sub_scaled = scaler.transform(x_sub)
    tensor = tf.convert_to_tensor(x_sub_scaled, dtype=tf.float32)
    
    
    z = gen_f(tensor, training=False).numpy()
    x = scaler.inverse_transform(z).astype(np.float64)
    
    maf_idx = FEATURES.index("maf")
    maf = lower + (upper - lower) / (1 + np.exp(-x[:, maf_idx]))
    x[:, maf_idx] = np.clip(maf, floor, 0.5)
    
    out = pd.DataFrame(x, columns=FEATURES)
    out[KEYS] = sub[KEYS].values
    return out

def save_f(path, gen_f, scaler, maf_params):
    w = gen_f.get_weights()
    data = {
        "n_weights": len(w),
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "maf_params": np.array(maf_params)
    }

    for i, weight in enumerate(w):
        data[f"w{i}"] = weight

    np.savez(path, **data)
    
def out_path(pop, n, k, tgt):
    return f"{OUT}/transformed/{pop}_n{n}_fold{k}_to_{tgt}_rep{k}.csv"
    
    
    
    
    
    





