import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import pandas as pd


class NaiveBayesNumbersRecognizer:
    def __init__(self):
        self.num_classes = 10
        self.num_pixels = 28 * 28
        self.prior = np.zeros(self.num_classes)  # 先验概率 P(C)
        # 条件概率 P(e_ij=f|C)，维度：[类别, 像素位置, 像素值]
        self.cond_prob = np.zeros((self.num_classes, self.num_pixels, 256))

    def train(self, X_train, y_train):
        """
        训练模型：计算先验概率和条件概率
        """
        # 计算先验概率 P(C)
        for c in range(self.num_classes):
            self.prior[c] = np.sum(y_train == c) / len(y_train)

        # 计算条件概率 P(e_ij=f|C)，使用加1平滑
        for c in range(self.num_classes):
            mask = (y_train == c)
            X_c = X_train[mask]
            if len(X_c) == 0:
                continue
            for pixel in range(self.num_pixels):
                pixel_values = X_c[:, pixel]
                for f in range(256):
                    count = np.sum(pixel_values == f)
                    self.cond_prob[c, pixel, f] = (count + 1) / (len(X_c) + 256)

    def predict_single(self, x):
        """预测单个样本的类别"""
        posteriors = np.zeros(self.num_classes)
        for c in range(self.num_classes):
            log_posterior = np.log(self.prior[c] + 1e-10)  # 防止log(0)
            for pixel in range(self.num_pixels):
                f = x[pixel]
                log_posterior += np.log(self.cond_prob[c, pixel, f] + 1e-10)
            posteriors[c] = log_posterior
        return np.argmax(posteriors)

    def validate(self, X_val, y_val, sample_size=100):
        """
        验证模型准确性
        sample_size: 验证样本数量（最多为X_val的长度）
        """
        if sample_size > len(X_val):
            sample_size = len(X_val)
        X_sample = X_val[:sample_size]
        y_sample = y_val[:sample_size]

        y_pred = [self.predict_single(x) for x in X_sample]
        accuracy = np.sum(np.array(y_pred) == y_sample) / sample_size
        return accuracy

    def predict(self, X_test):
        """预测多个样本的类别"""
        return np.array([self.predict_single(x) for x in X_test])


# 加载并预处理MNIST数据集
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, parser='auto')
X = X.values if isinstance(X, pd.DataFrame) else X
y = y.values if isinstance(y, pd.Series) else y
X = X.astype('int')
y = y.astype('int')

# 划分训练集、验证集和测试集
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# 初始化并训练模型
model = NaiveBayesNumbersRecognizer()
model.train(X_train, y_train)

# 验证模型（使用100个样本）
val_accuracy = model.validate(X_val, y_val, sample_size=100)
print(f"验证集准确率（100个样本）：{val_accuracy:.4f}")

# 预测测试集并评估
y_pred = model.predict(X_test)
test_accuracy = np.sum(y_pred == y_test) / len(y_test)
print(f"测试集准确率：{test_accuracy:.4f}")