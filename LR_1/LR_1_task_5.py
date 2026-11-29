import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, accuracy_score, recall_score,
                             precision_score, f1_score, roc_curve, roc_auc_score)

df = pd.read_csv('data_metrics.csv')
print(df.head())

thresh = 0.5
df['predicted_RF'] = (df.model_RF >= thresh).astype('int')
df['predicted_LR'] = (df.model_LR >= thresh).astype('int')
print(df.head())

print(confusion_matrix(df.actual_label.values, df.predicted_RF.values))


def find_TP(y_true, y_pred):
    # y_true = 1, y_pred = 1
    return sum((y_true == 1) & (y_pred == 1))


def find_FN(y_true, y_pred):
    # y_true = 1, y_pred = 0
    return sum((y_true == 1) & (y_pred == 0))


def find_FP(y_true, y_pred):
    # y_true = 0, y_pred = 1
    return sum((y_true == 0) & (y_pred == 1))


def find_TN(y_true, y_pred):
    # y_true = 0, y_pred = 0
    return sum((y_true == 0) & (y_pred == 0))


print('TP:', find_TP(df.actual_label.values, df.predicted_RF.values))
print('FN:', find_FN(df.actual_label.values, df.predicted_RF.values))
print('FP:', find_FP(df.actual_label.values, df.predicted_RF.values))
print('TN:', find_TN(df.actual_label.values, df.predicted_RF.values))


def find_conf_matrix_values(y_true, y_pred):
    TP = find_TP(y_true, y_pred)
    FN = find_FN(y_true, y_pred)
    FP = find_FP(y_true, y_pred)
    TN = find_TN(y_true, y_pred)
    return TP, FN, FP, TN


def lytvynenko_confusion_matrix(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return np.array([[TN, FP], [FN, TP]])


print(lytvynenko_confusion_matrix(df.actual_label.values, df.predicted_RF.values))

assert np.array_equal(lytvynenko_confusion_matrix(df.actual_label.values, df.predicted_RF.values),
                      confusion_matrix(df.actual_label.values, df.predicted_RF.values)), \
    'confusion_matrix() is not correct for RF'
assert np.array_equal(lytvynenko_confusion_matrix(df.actual_label.values, df.predicted_LR.values),
                      confusion_matrix(df.actual_label.values, df.predicted_LR.values)), \
    'confusion_matrix() is not correct for LR'


def lytvynenko_accuracy_score(y_true, y_pred):
    # частка правильно передбачених: (TP + TN) / (TP + TN + FP + FN)
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return (TP + TN) / (TP + TN + FP + FN)


def lytvynenko_recall_score(y_true, y_pred):
    # повнота: TP / (TP + FN)
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FN)


def lytvynenko_precision_score(y_true, y_pred):
    # точність: TP / (TP + FP)
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FP)


def lytvynenko_f1_score(y_true, y_pred):
    # F1 = 2 * (precision * recall) / (precision + recall)
    recall = lytvynenko_recall_score(y_true, y_pred)
    precision = lytvynenko_precision_score(y_true, y_pred)
    return 2 * (precision * recall) / (precision + recall)


y_t = df.actual_label.values
for name, fn, sk in [('accuracy', lytvynenko_accuracy_score, accuracy_score),
                     ('recall', lytvynenko_recall_score, recall_score),
                     ('precision', lytvynenko_precision_score, precision_score),
                     ('f1', lytvynenko_f1_score, f1_score)]:
    for m in ('RF', 'LR'):
        assert np.isclose(fn(y_t, df['predicted_' + m].values),
                          sk(y_t, df['predicted_' + m].values)), f'{name} failed on {m}'

print('Accuracy RF: %.3f' % lytvynenko_accuracy_score(y_t, df.predicted_RF.values))
print('Accuracy LR: %.3f' % lytvynenko_accuracy_score(y_t, df.predicted_LR.values))
print('Recall RF: %.3f' % lytvynenko_recall_score(y_t, df.predicted_RF.values))
print('Recall LR: %.3f' % lytvynenko_recall_score(y_t, df.predicted_LR.values))
print('Precision RF: %.3f' % lytvynenko_precision_score(y_t, df.predicted_RF.values))
print('Precision LR: %.3f' % lytvynenko_precision_score(y_t, df.predicted_LR.values))
print('F1 RF: %.3f' % lytvynenko_f1_score(y_t, df.predicted_RF.values))
print('F1 LR: %.3f' % lytvynenko_f1_score(y_t, df.predicted_LR.values))

for t in (0.5, 0.25):
    p = (df.model_RF >= t).astype('int').values
    print(f'\nscores with threshold = {t}')
    print('Accuracy RF: %.3f' % lytvynenko_accuracy_score(y_t, p))
    print('Recall RF: %.3f' % lytvynenko_recall_score(y_t, p))
    print('Precision RF: %.3f' % lytvynenko_precision_score(y_t, p))
    print('F1 RF: %.3f' % lytvynenko_f1_score(y_t, p))

# ROC-криві
fpr_RF, tpr_RF, thresholds_RF = roc_curve(y_t, df.model_RF.values)
fpr_LR, tpr_LR, thresholds_LR = roc_curve(y_t, df.model_LR.values)
auc_RF = roc_auc_score(y_t, df.model_RF.values)
auc_LR = roc_auc_score(y_t, df.model_LR.values)
print('AUC RF:%.3f' % auc_RF)
print('AUC LR:%.3f' % auc_LR)

plt.plot(fpr_RF, tpr_RF, 'r-', label='RF')
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR')
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend(); plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.show()

plt.plot(fpr_RF, tpr_RF, 'r-', label='RF AUC: %.3f' % auc_RF)
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR AUC: %.3f' % auc_LR)
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend(); plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.show()