
import tensorflow as tf
import numpy as np

class HybridBERT_N6mA:
    def __init__(self, input_dim):
        self.model = self.build_model(input_dim)

    def build_model(self, input_dim):
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Dense(512, activation='relu', input_shape=(input_dim,)))
        model.add(tf.keras.layers.Dropout(0.3))
        model.add(tf.keras.layers.Dense(256, activation='relu'))
        model.add(tf.keras.layers.Dropout(0.3))
        model.add(tf.keras.layers.Dense(128, activation='relu'))
        model.add(tf.keras.layers.Dense(64, activation='relu'))
        model.add(tf.keras.layers.Dense(32, activation='relu'))
        model.add(tf.keras.layers.Dense(1, activation='sigmoid'))
        model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                      loss='binary_crossentropy',
                      metrics=['accuracy'])
        return model

    def train(self, X, y, epochs=100, batch_size=32):
        return self.model.fit(X, y, epochs=epochs, batch_size=batch_size, validation_split=0.2)

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X, y):
        return self.model.evaluate(X, y)
