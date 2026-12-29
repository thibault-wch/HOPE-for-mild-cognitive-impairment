import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm


def test_data(model, test_dataloaders):
    '''
    test process
    :param model: the corresponding model
    :param test_dataloaders: the smci/pmci test loader
    :return:
    '''
    start = time.time()
    y_val_true = []
    y_val_pred = []
    val_prob_all = []
    with torch.no_grad():
        model.eval()
        for ii, (images, labels) in enumerate(tqdm(test_dataloaders)):
            images, labels = images.cuda(), labels.cuda()
            _, _, outputs = model(images)
            _, val_predicted = torch.max(outputs.data, 1)
            y_val_true.extend(np.ravel(np.squeeze(labels.cpu().detach().numpy())).tolist())
            y_val_pred.extend(np.ravel(np.squeeze(val_predicted.cpu().detach().numpy())).tolist())
            val_prob_all.extend(outputs[:, 1].cpu().detach().numpy())

    val_acc = accuracy_score(y_val_true, y_val_pred)
    val_auc = roc_auc_score(y_val_true, val_prob_all, average='weighted')

    print(
        'Val Accuracy:{:.3f}...'.format(val_acc),
        'Val AUC:{:.3f}...'.format(val_auc),
    )

    end = time.time()
    runing_time = end - start
    print('Testing time is {:.0f}m {:.0f}s'.format(runing_time // 60, runing_time % 60))
