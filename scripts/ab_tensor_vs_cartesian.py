"""A/B: current single-point 'cartesian' merge vs genuine tensor-product 'tensor' merge.

Trains DPN on Heart Disease under both merge modes on identical stratified splits,
same seed and same component initialization, and reports test accuracy per seed.
Prototype only -- not a protocol run.
"""
import os, sys
os.environ["KERAS_BACKEND"] = "torch"
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import keras

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from experiment_utils.data_loaders import load_dataset, split_data
from experiment_utils.kdm_runner import create_kdm_model, initialize_components, train_kdm
from sklearn.metrics import accuracy_score

DATASET = sys.argv[1] if len(sys.argv) > 1 else "heart_disease"
SEEDS = [42, 43, 44, 45, 46]

data = load_dataset(DATASET)
print(f"dataset={DATASET}  cont_dim={data['cont_dim']}  disc_dim={data['disc_dim']}")

def run(mode, split, config_over, seed):
    np.random.seed(seed); keras.utils.set_random_seed(seed)
    model, config = create_kdm_model(DATASET, data["cont_dim"], data["disc_dim"], config_over)
    model.merge_mode = mode                      # <-- the only difference
    initialize_components(model, split, config, seed=seed)
    res = train_kdm(model, split, config, verbose=0)
    return accuracy_score(res["y_true"], res["y_pred"])

rows = []
for seed in SEEDS:
    split = split_data(data, seed=seed, test_size=0.2)
    acc_cart = run("cartesian", split, None, seed)
    acc_tens = run("tensor",    split, None, seed)
    rows.append((seed, acc_cart, acc_tens))
    print(f"seed {seed}:  cartesian={acc_cart:.4f}   tensor={acc_tens:.4f}   delta={acc_tens-acc_cart:+.4f}")

c = np.array([r[1] for r in rows]); t = np.array([r[2] for r in rows])
print("\n=== summary (mean over %d seeds) ===" % len(SEEDS))
print(f"cartesian (current, single-point): {c.mean():.4f} +/- {c.std():.4f}")
print(f"tensor    (genuine measure):       {t.mean():.4f} +/- {t.std():.4f}")
print(f"mean delta (tensor - cartesian):   {(t-c).mean():+.4f}")
