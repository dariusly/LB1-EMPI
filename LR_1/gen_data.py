# Службовий скрипт: файлів data_multivar_nb.txt та data_metrics.csv у матеріалах немає,
# тому тут створюються їх аналоги. Замініть їх оригіналами від викладача.
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
centers = [(2.5, 7.0), (7.0, 7.0), (7.0, 2.5), (2.5, 2.5)]
rows = []
for c, (cx, cy) in enumerate(centers):
    pts = rng.normal([cx, cy], 1.7, size=(100, 2))
    rows.append(np.c_[pts, np.full(100, c)])
data = np.vstack(rows); rng.shuffle(data)
np.savetxt('data_multivar_nb.txt', data, delimiter=',', fmt='%.5f')

n = 15758
y = (rng.random(n) < 0.5).astype(int)
def score(sep, noise):
    s = 0.5 + sep*(y-0.5) + rng.normal(0, noise, n)
    return np.clip(s, 0.001, 0.999)
pd.DataFrame({'actual_label': y, 'model_RF': score(0.27, 0.27),
              'model_LR': score(0.17, 0.27)}).to_csv('data_metrics.csv', index=False)
