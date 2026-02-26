import numpy as np


def train_save():
    feats = np.load('features.npy')
    labels = np.load('labels.npy')
    # For simple k-NN we'll just persist the features+labels
    np.savez('model.npz', features=feats, labels=labels)
    print(f"Model gespeichert: model.npz ({feats.shape[0]} samples)")


if __name__ == '__main__':
    train_save()
