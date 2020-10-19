# DenseNet121_Chexpert_CWBCE_E10_B32_C1_N14_Masked_NoNan
Version: 1

Trained DenseNet121 architecture using the 'Chexpert_CWBCE_E10_B32_C1_N14_Masked_NoNan' benchmark. The benchmark was initialized for the chexpert_preprocessed-256-crop dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
The training was done for 10 epochs using the Adam optimizer and weighted_binary_crossentropy loss.
A total of 14 labels/pathologies were included in the training and encoded using the 'uzeroes' method.
The traing set included 142320 number of sample, the validation set 36162, and the test set 44932. 

```python
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
import json
import os
import re
import pprint

basepath = Path(os.getcwd())
if basepath.name != "idp-radio-1":
    os.chdir(basepath.parent.parent)
    print(os.getcwd())
load_dotenv(find_dotenv())

from src.preprocessing.split.train_test_split import train_test_split
```

    /srv/idp-radio-1



```python
data = json.loads(os.environ['EXP_DATA'])
history = data['history']
```

# Model and Benchmark Summary


```python
for s in data["description"].split(".")[:-1]:
    print(s + ".\n")
```

    Trained DenseNet121 architecture using the 'Chexpert_CWBCE_E10_B32_C1_N14_Masked_NoNan' benchmark.
    
     The benchmark was initialized for the chexpert_preprocessed-256-crop dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
    
    
    The training was done for 10 epochs using the Adam optimizer and weighted_binary_crossentropy loss.
    
    
    A total of 14 labels/pathologies were included in the training and encoded using the 'uzeroes' method.
    
    
    The traing set included 142320 number of sample, the validation set 36162, and the test set 44932.
    


## Extract and format metrics to be plotted


```python
# if there are any metrics that were renamed, add this new name here as ("default_name":"new_name")
metric_custom_names={"auc":"AUC_ROC"}

metric_names = [re.sub("([a-z0-9])([A-Z])","\g<1> \g<2>",name) for name in data["benchmark"]["metrics"]]
metric_keys = [re.sub("([a-z0-9])([A-Z])","\g<1>_\g<2>",name).lower() for name in data["benchmark"]["metrics"]]

for default_name, custom_name in metric_custom_names.items():
    if not default_name in history.keys() and default_name in metric_keys:
        #replace default name with custom name
        metric_keys[metric_keys.index(default_name)]=custom_name

```

## Plot training & validation accuracy values


```python
def print_or_plot_metric(metric_key, metric_name, figure_name):
    if len(history[metric_key]) == 1:
        print("Data for {m_name} only available for a single epoch. \nSkipping plot and printing data...".format(m_name=metric_name))
        print('Train {}: '.format(metric_name), history[metric_key])
        print('Validation {}: '.format(metric_name), history['val_'+metric_key])
        print()        
    else:
        plot_epoch_metric(metric_key, metric_name, figure_name)
        
def plot_epoch_metric(metric_key, metric_name, figure_name):
    figure(num=None, figsize=(10, 6))
    plt.plot(history[metric_key])
    if 'val_'+metric_key in history.keys():
        plt.plot(history['val_'+metric_key])
    plt.title(figure_name)
    plt.ylabel(metric_name)
    plt.xlabel('Epoch')
    if 'val_'+metric_key in history.keys():
        plt.legend(['Train', 'Validation'], loc='upper left')
    plt.show()

for i, metric_key in enumerate(metric_keys):
    print_or_plot_metric(metric_key, metric_names[i], "Model "+metric_names[i])
```


![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_7_0.png)



![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_7_1.png)



![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_7_2.png)



![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_7_3.png)



![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_7_4.png)


## Plot training & validation loss values


```python
print_or_plot_metric("loss", "Loss", "Model loss")
```


![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_9_0.png)



```python
if "lr" in history.keys():
    plot_epoch_metric("lr", "Learning Rate", "Learning Rate")
```


![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_10_0.png)


## Classification Report


```python
if 'classification_report' in data.keys() and data['classification_report']:
    print(data['classification_report'])
```

                                precision    recall  f1-score   support
    
                    No Finding       0.10      0.28      0.15      4479
    Enlarged Cardiomediastinum       0.05      0.34      0.09      2214
                  Cardiomegaly       0.12      0.28      0.17      5294
                  Lung Opacity       0.48      0.57      0.52     21324
                   Lung Lesion       0.04      0.20      0.07      1901
                         Edema       0.23      0.41      0.30     10461
                 Consolidation       0.07      0.50      0.12      3063
                     Pneumonia       0.03      0.31      0.05      1225
                   Atelectasis       0.15      0.50      0.23      6912
                  Pneumothorax       0.09      0.15      0.11      3894
              Pleural Effusion       0.39      0.50      0.44     17656
                 Pleural Other       0.02      0.18      0.04       747
                      Fracture       0.04      0.18      0.06      1863
               Support Devices       0.52      0.56      0.54     23648
    
                     micro avg       0.22      0.47      0.30    104681
                     macro avg       0.17      0.36      0.21    104681
                  weighted avg       0.33      0.47      0.37    104681
                   samples avg       0.21      0.44      0.27    104681
    


## Test Scores


```python
if 'test' in data.keys() and data['test']:
    for score_name, score in data["test"].items():
        print('Test {}: '.format(score_name), score)


```

    Test loss:  1.1615327596664429
    Test auc:  0.7779523730278015
    Test precision:  0.3637995719909668
    Test recall:  0.7684584856033325
    Test f2_score:  0.628615140914917
    Test binary_accuracy:  0.7378385066986084


## Benchmark Details


```python
pp = pprint.PrettyPrinter(indent=4)
if "benchmark" in data.keys():
    pp.pprint(data["benchmark"])
```

    {   'batch_size': 32,
        'benchmark_name': 'Chexpert_CWBCE_E10_B32_C1_N14_Masked_NoNan',
        'crop': False,
        'dataset_folder': 'data/chexpert/preprocessed-256-crop',
        'dataset_name': 'chexpert_preprocessed-256-crop',
        'dim': [256, 256],
        'drop_last': True,
        'epochs': 10,
        'label_columns': [   'No Finding',
                             'Enlarged Cardiomediastinum',
                             'Cardiomegaly',
                             'Lung Opacity',
                             'Lung Lesion',
                             'Edema',
                             'Consolidation',
                             'Pneumonia',
                             'Atelectasis',
                             'Pneumothorax',
                             'Pleural Effusion',
                             'Pleural Other',
                             'Fracture',
                             'Support Devices'],
        'loss': 'weighted_binary_crossentropy',
        'metrics': ['auc', 'precision', 'recall', 'f2_score', 'binary_accuracy'],
        'models_dir': 'models',
        'n_channels': 3,
        'nan_replacement': 0,
        'negative_weights': [   1.1111596822738647,
                                1.050268292427063,
                                1.137822151184082,
                                1.892944574356079,
                                1.043062686920166,
                                1.3037351369857788,
                                1.0706230401992798,
                                1.0274509191513062,
                                1.176318883895874,
                                1.096865177154541,
                                1.6219383478164673,
                                1.0159201622009277,
                                1.0415892601013184,
                                2.0655500888824463],
        'optimizer': 'Adam',
        'path_column': 'Path',
        'path_column_prefix': '',
        'positive_weights': [   9.996066093444824,
                                20.893260955810547,
                                8.255728721618652,
                                2.1198904514312744,
                                24.22195816040039,
                                4.292341709136963,
                                15.159688949584961,
                                37.4287223815918,
                                6.671542644500732,
                                11.323625564575195,
                                2.6078765392303467,
                                63.813453674316406,
                                25.044702529907227,
                                1.9384825229644775],
        'shuffle': True,
        'split_seed': 6122156,
        'test_num_samples': 44932,
        'train_num_samples': 142320,
        'u_enc': 'uzeroes',
        'unc_value': -1,
        'use_class_weights': False,
        'valid_num_samples': 36162}


# Data Distribution


```python
if 'benchmark' in data.keys() and 'split_seed' in data['benchmark']:
    benchmark = data['benchmark']

    dataset_path = Path(benchmark['dataset_folder'])
    train_labels = benchmark['train_labels'] if 'train_labels' in benchmark.keys() else 'train.csv'
    split_test_size =  benchmark['split_test_size'] if 'split_test_size' in benchmark.keys() else 0.2
    split_valid_size =  benchmark['split_valid_size'] if 'split_valid_size' in benchmark.keys() else 0.2
    split_group = benchmark['split_group'] if 'split_group' in benchmark.keys() else 'patient_id'
    split_seed = benchmark['split_seed']

    all_labels = pd.read_csv(dataset_path / train_labels)
    train_labels, test_labels = train_test_split(all_labels, test_size=split_test_size, group=split_group, seed=split_seed)
    train_labels, validation_labels = train_test_split(train_labels, test_size=split_valid_size, group=split_group, seed=split_seed)

```


```python
from src.datasets.u_encoding import uencode

def get_distribution(labels):
    if 'nan_replacement' in benchmark.keys():
        labels = labels.fillna(benchmark['nan_replacement'])
    data = labels.to_numpy()
    data = uencode(benchmark['u_enc'], data, unc_value=benchmark['unc_value'])
    data = pd.DataFrame(data, columns=labels.columns)

    labels = data[benchmark['label_columns']]

    d = {'Pathology': [], 'Positive': [], 'Positive %': [], 'Negative': [], 'Negative %': [],}
    for label in labels.columns:
        values = labels.groupby(label)
        d['Pathology'].append(label)

        positive = values.size()[1.0] if 1.0 in values.size() else 0
        positive_percent = positive / labels.shape[0] * 100
        d['Positive'].append(positive)
        d['Positive %'].append(round(positive_percent))

        negative = values.size()[-0.0] if -0.0 in values.size() else 0
        negative_percent = negative / labels.shape[0] * 100
        d['Negative'].append(negative)
        d['Negative %'].append(round(negative_percent))
    
    df = pd.DataFrame(d)
    df = df.set_index('Pathology')

    return df
```


```python
if 'benchmark' in data.keys() and 'split_seed' in data['benchmark']:
    train = get_distribution(train_labels)
    val = get_distribution(validation_labels)
    test = get_distribution(test_labels)
    
    positives = train[['Positive %']].merge(val[['Positive %']], left_index=True, right_index=True).merge(test[['Positive %']], left_index=True,  right_index=True).rename(columns={"Positive %_x": "Positives Train", "Positive %_y": "Positives Validation", "Positive %": "Positives Test", })
    positives.copy().plot(kind='bar', figsize=(10,7), title="Positive Labels Distribution")
    
    negatives = train[['Negative %']].merge(val[['Negative %']], left_index=True, right_index=True).merge(test[['Negative %']], left_index=True,  right_index=True).rename(columns={"Negative %_x": "Negative Train", "Negative %_y": "Negative Validation", "Negative %": "Negative Test", })
    negatives.copy().plot(kind='bar', figsize=(10,7), title="Negative Labels Distribution")

    train[['Positive %', 'Negative %']].copy().plot(kind='bar', figsize=(10,7), title="Training set")
    val[['Positive %', 'Negative %']].copy().plot(kind='bar', figsize=(10,7), title="Validation set")
    test[['Positive %', 'Negative %']].copy().plot(kind='bar', figsize=(10,7), title="Test set")
```


![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_20_0.png)



![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_20_1.png)



![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_20_2.png)



![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_20_3.png)



![png](../uploads/a661a4b2-cb7f-11ea-b0ce-0242ac110007_20_4.png)



```python

```


```python

```


```python

```


```python

```
