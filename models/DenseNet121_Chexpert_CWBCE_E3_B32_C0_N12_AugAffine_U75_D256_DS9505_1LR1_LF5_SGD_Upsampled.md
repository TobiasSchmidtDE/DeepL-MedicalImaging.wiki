# DenseNet121_Chexpert_CWBCE_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_1LR1_LF5_SGD_Upsampled
Version: 1

Trained DenseNet121 architecture using the 'Chexpert_CWBCE_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_1LR1_LF5_SGD_Upsampled' benchmark. The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
The training was done for 3 epochs using the SGD optimizer and weighted_binary_crossentropy loss.
A total of 12 labels/pathologies were included in the training and encoded using the '[['Cardiomegaly', 'Enlarged Cardiomediastinum', 'Lung Opacity', 'Lung Lesion', 'Consolidation', 'Pneumothorax', 'Pleural Effusion'], ['Edema', 'Atelectasis', 'Fracture', 'Pleural Other', 'Pneumonia']]' method.
The traing set included 266998 number of sample, the validation set 11596, and the test set 234. 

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

%load_ext autoreload
%autoreload 2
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

    Trained DenseNet121 architecture using the 'Chexpert_CWBCE_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_1LR1_LF5_SGD_Upsampled' benchmark.
    
     The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
    
    
    The training was done for 3 epochs using the SGD optimizer and weighted_binary_crossentropy loss.
    
    
    A total of 12 labels/pathologies were included in the training and encoded using the '[['Cardiomegaly', 'Enlarged Cardiomediastinum', 'Lung Opacity', 'Lung Lesion', 'Consolidation', 'Pneumothorax', 'Pleural Effusion'], ['Edema', 'Atelectasis', 'Fracture', 'Pleural Other', 'Pneumonia']]' method.
    
    
    The traing set included 266998 number of sample, the validation set 11596, and the test set 234.
    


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

```

## Plot training & validation loss values


```python
print_or_plot_metric("loss", "Loss", "Model loss")
```


![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_8_0.png)



```python
if "lr" in history.keys():
    plot_epoch_metric("lr", "Learning Rate", "Learning Rate")
```


![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_9_0.png)


## Validation Scores


```python
for name, scores in history.items():
    if "val_" in name:
        print('Valid {}: '.format(name.replace("val_", "")), scores[-1])
```

    Valid loss:  0.9914352297782898
    Valid auc:  0.7857189178466797
    Valid precision:  0.3733467161655426
    Valid recall:  0.7266137003898621
    Valid f2_score:  0.610988199710846
    Valid binary_accuracy:  0.7528316378593445
    Valid accuracy_enlarged_cardiomediastinum:  0.7310319542884827
    Valid accuracy_cardiomegaly:  0.7719524502754211
    Valid accuracy_lung_opacity:  0.6775137782096863
    Valid accuracy_lung_lesion:  0.8266471028327942
    Valid accuracy_edema:  0.7614783644676208
    Valid accuracy_consolidation:  0.7081037163734436
    Valid accuracy_pneumonia:  0.7353650331497192
    Valid accuracy_atelectasis:  0.6362201571464539
    Valid accuracy_pneumothorax:  0.8427743911743164
    Valid accuracy_pleural_effusion:  0.7862431406974792
    Valid accuracy_pleural_other:  0.8071051239967346
    Valid accuracy_fracture:  0.7493399381637573
    Valid auc_enlarged_cardiomediastinum:  0.6646164655685425
    Valid auc_cardiomegaly:  0.8678292632102966
    Valid auc_lung_opacity:  0.7445434927940369
    Valid auc_lung_lesion:  0.766408383846283
    Valid auc_edema:  0.853426456451416
    Valid auc_consolidation:  0.753791093826294
    Valid auc_pneumonia:  0.7382417321205139
    Valid auc_atelectasis:  0.719826340675354
    Valid auc_pneumothorax:  0.8531703948974609
    Valid auc_pleural_effusion:  0.8722513318061829
    Valid auc_pleural_other:  0.804146945476532
    Valid auc_fracture:  0.7903751730918884
    Valid precision_enlarged_cardiomediastinum:  0.08760064095258713
    Valid precision_cardiomegaly:  0.3466409742832184
    Valid precision_lung_opacity:  0.64271080493927
    Valid precision_lung_lesion:  0.12215627729892731
    Valid precision_edema:  0.5600165724754333
    Valid precision_consolidation:  0.1295423060655594
    Valid precision_pneumonia:  0.21599264442920685
    Valid precision_atelectasis:  0.43203112483024597
    Valid precision_pneumothorax:  0.3082877993583679
    Valid precision_pleural_effusion:  0.6927459239959717
    Valid precision_pleural_other:  0.08354978263378143
    Valid precision_fracture:  0.11528497189283371
    Valid recall_enlarged_cardiomediastinum:  0.49009010195732117
    Valid recall_cardiomegaly:  0.8228757977485657
    Valid recall_lung_opacity:  0.6955477595329285
    Valid recall_lung_lesion:  0.5103305578231812
    Valid recall_edema:  0.8092105388641357
    Valid recall_consolidation:  0.6549789905548096
    Valid recall_pneumonia:  0.5802469253540039
    Valid recall_atelectasis:  0.7094339728355408
    Valid recall_pneumothorax:  0.6901121139526367
    Valid recall_pleural_effusion:  0.8092280626296997
    Valid recall_pleural_other:  0.6126984357833862
    Valid recall_fracture:  0.6666666865348816
    Valid f2_score_enlarged_cardiomediastinum:  0.25539907813072205
    Valid f2_score_cardiomegaly:  0.6455086469650269
    Valid f2_score_lung_opacity:  0.6842966079711914
    Valid f2_score_lung_lesion:  0.3120262622833252
    Valid f2_score_edema:  0.7430800199508667
    Valid f2_score_consolidation:  0.36162304878234863
    Valid f2_score_pneumonia:  0.43389958143234253
    Valid f2_score_atelectasis:  0.6286978721618652
    Valid f2_score_pneumothorax:  0.5531045794487
    Valid f2_score_pleural_effusion:  0.7828998565673828
    Valid f2_score_pleural_other:  0.27030813694000244
    Valid f2_score_fracture:  0.3407350778579712


## Test Scores


```python
if 'test' in data.keys() and data['test']:
    for score_name, score in data["test"].items():
        print('Test {}: '.format(score_name), score)

```

    Test loss:  1.3355445861816406
    Test auc:  0.7267406582832336
    Test precision:  0.45013850927352905
    Test recall:  0.5952380895614624
    Test f2_score:  0.5591879487037659
    Test binary_accuracy:  0.7799142599105835
    Test accuracy_enlarged_cardiomediastinum:  0.5299145579338074
    Test accuracy_cardiomegaly:  0.7777777910232544
    Test accuracy_lung_opacity:  0.7863247990608215
    Test accuracy_lung_lesion:  0.811965823173523
    Test accuracy_edema:  0.8247863054275513
    Test accuracy_consolidation:  0.8547008633613586
    Test accuracy_pneumonia:  0.7905982732772827
    Test accuracy_atelectasis:  0.7649572491645813
    Test accuracy_pneumothorax:  0.8547008633613586
    Test accuracy_pleural_effusion:  0.8760683536529541
    Test accuracy_pleural_other:  0.7777777910232544
    Test accuracy_fracture:  0.7094017267227173
    Test auc_enlarged_cardiomediastinum:  0.5780917406082153
    Test auc_cardiomegaly:  0.7837083339691162
    Test auc_lung_opacity:  0.9104570150375366
    Test auc_lung_lesion:  0.28969958424568176
    Test auc_edema:  0.9238682985305786
    Test auc_consolidation:  0.9132368564605713
    Test auc_pneumonia:  0.8697455525398254
    Test auc_atelectasis:  0.8254464864730835
    Test auc_pneumothorax:  0.789823055267334
    Test auc_pleural_effusion:  0.92264723777771
    Test auc_pleural_other:  0.9141631126403809
    Test auc_fracture:  0.0
    Test precision_enlarged_cardiomediastinum:  0.4901960790157318
    Test precision_cardiomegaly:  0.6666666865348816
    Test precision_lung_opacity:  0.9318181872367859
    Test precision_lung_lesion:  0.0
    Test precision_edema:  0.5263158082962036
    Test precision_consolidation:  0.4897959232330322
    Test precision_pneumonia:  0.09803921729326248
    Test precision_atelectasis:  0.6262626051902771
    Test precision_pneumothorax:  0.09375
    Test precision_pleural_effusion:  0.796875
    Test precision_pleural_other:  0.01886792480945587
    Test precision_fracture:  0.0
    Test recall_enlarged_cardiomediastinum:  0.2293577939271927
    Test recall_cardiomegaly:  0.47058823704719543
    Test recall_lung_opacity:  0.6507936716079712
    Test recall_lung_lesion:  0.0
    Test recall_edema:  0.8888888955116272
    Test recall_consolidation:  0.7272727489471436
    Test recall_pneumonia:  0.625
    Test recall_atelectasis:  0.7749999761581421
    Test recall_pneumothorax:  0.375
    Test recall_pleural_effusion:  0.7611940503120422
    Test recall_pleural_other:  1.0
    Test recall_fracture:  0.0
    Test f2_score_enlarged_cardiomediastinum:  0.2566734850406647
    Test f2_score_cardiomegaly:  0.5
    Test f2_score_lung_opacity:  0.6925675272941589
    Test f2_score_lung_lesion:  0.0
    Test f2_score_edema:  0.7812500596046448
    Test f2_score_consolidation:  0.6629834175109863
    Test f2_score_pneumonia:  0.3012048304080963
    Test f2_score_atelectasis:  0.7398568391799927
    Test f2_score_pneumothorax:  0.234375
    Test f2_score_pleural_effusion:  0.7680723071098328
    Test f2_score_pleural_other:  0.08771930634975433
    Test f2_score_fracture:  0.0


## Classification Report


```python
if 'classification_report' in data.keys() and data['classification_report']:
    print(data['classification_report'])
```

                                precision    recall  f1-score   support
    
    Enlarged Cardiomediastinum       0.57      0.27      0.36       109
                  Cardiomegaly       0.31      0.22      0.26        68
                  Lung Opacity       0.50      0.35      0.41       126
                   Lung Lesion       0.00      0.00      0.00         1
                         Edema       0.22      0.38      0.28        45
                 Consolidation       0.20      0.30      0.24        33
                     Pneumonia       0.04      0.25      0.07         8
                   Atelectasis       0.32      0.40      0.36        80
                  Pneumothorax       0.03      0.12      0.05         8
              Pleural Effusion       0.27      0.25      0.26        67
                 Pleural Other       0.00      0.00      0.00         1
                      Fracture       0.00      0.00      0.00         0
    
                     micro avg       0.23      0.31      0.26       546
                     macro avg       0.21      0.21      0.19       546
                  weighted avg       0.38      0.31      0.32       546
                   samples avg       0.18      0.20      0.17       546
    


## Benchmark Details


```python
pp = pprint.PrettyPrinter(indent=4)
if "benchmark" in data.keys():
    pp.pprint(data["benchmark"])
```

    {   'augmentation': 'affine',
        'batch_size': 32,
        'benchmark_name': 'Chexpert_CWBCE_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_1LR1_LF5_SGD_Upsampled',
        'class_weights': [   10.361611366271973,
                             8.525656700134277,
                             2.118124008178711,
                             12.161702156066895,
                             3.7890329360961914,
                             15.490716934204102,
                             9.257905960083008,
                             3.4407401084899902,
                             11.557854652404785,
                             2.754800319671631,
                             11.586946487426758,
                             7.908942699432373],
        'crop': False,
        'dataset_folder': 'data/chexpert/full',
        'dataset_name': 'chexpert_full',
        'dim': [256, 256],
        'drop_last': False,
        'epochs': 3,
        'label_columns': [   'Enlarged Cardiomediastinum',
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
                             'Fracture'],
        'learning_rate': 0.1,
        'loss': 'weighted_binary_crossentropy',
        'lr_factor': 0.5,
        'metrics': [   'auc',
                       'precision',
                       'recall',
                       'f2_score',
                       'binary_accuracy',
                       'accuracy_enlarged_cardiomediastinum',
                       'accuracy_cardiomegaly',
                       'accuracy_lung_opacity',
                       'accuracy_lung_lesion',
                       'accuracy_edema',
                       'accuracy_consolidation',
                       'accuracy_pneumonia',
                       'accuracy_atelectasis',
                       'accuracy_pneumothorax',
                       'accuracy_pleural_effusion',
                       'accuracy_pleural_other',
                       'accuracy_fracture',
                       'auc_enlarged_cardiomediastinum',
                       'auc_cardiomegaly',
                       'auc_lung_opacity',
                       'auc_lung_lesion',
                       'auc_edema',
                       'auc_consolidation',
                       'auc_pneumonia',
                       'auc_atelectasis',
                       'auc_pneumothorax',
                       'auc_pleural_effusion',
                       'auc_pleural_other',
                       'auc_fracture',
                       'precision_enlarged_cardiomediastinum',
                       'precision_cardiomegaly',
                       'precision_lung_opacity',
                       'precision_lung_lesion',
                       'precision_edema',
                       'precision_consolidation',
                       'precision_pneumonia',
                       'precision_atelectasis',
                       'precision_pneumothorax',
                       'precision_pleural_effusion',
                       'precision_pleural_other',
                       'precision_fracture',
                       'recall_enlarged_cardiomediastinum',
                       'recall_cardiomegaly',
                       'recall_lung_opacity',
                       'recall_lung_lesion',
                       'recall_edema',
                       'recall_consolidation',
                       'recall_pneumonia',
                       'recall_atelectasis',
                       'recall_pneumothorax',
                       'recall_pleural_effusion',
                       'recall_pleural_other',
                       'recall_fracture',
                       'f2_score_enlarged_cardiomediastinum',
                       'f2_score_cardiomegaly',
                       'f2_score_lung_opacity',
                       'f2_score_lung_lesion',
                       'f2_score_edema',
                       'f2_score_consolidation',
                       'f2_score_pneumonia',
                       'f2_score_atelectasis',
                       'f2_score_pneumothorax',
                       'f2_score_pleural_effusion',
                       'f2_score_pleural_other',
                       'f2_score_fracture'],
        'models_dir': 'models',
        'n_channels': 3,
        'nan_replacement': 0,
        'negative_weights': [   1.1068192720413208,
                                1.1328787803649902,
                                1.8943551778793335,
                                1.0895920991897583,
                                1.3585472106933594,
                                1.0690096616744995,
                                1.121096134185791,
                                1.4097117185592651,
                                1.094716191291809,
                                1.5698654651641846,
                                1.0944559574127197,
                                1.1447399854660034],
        'num_samples_test': 234,
        'num_samples_train': 266998,
        'num_samples_validation': 11596,
        'optimizer': 'SGD',
        'path_column': 'Path',
        'path_column_prefix': '',
        'positive_weights': [   10.361611366271973,
                                8.525656700134277,
                                2.118124008178711,
                                12.161702156066895,
                                3.7890329360961914,
                                15.490716934204102,
                                9.257905960083008,
                                3.4407401084899902,
                                11.557854652404785,
                                2.754800319671631,
                                11.586946487426758,
                                7.908942699432373],
        'shuffle': True,
        'split_seed': 6122156,
        'u_enc': [   [   'Cardiomegaly',
                         'Enlarged Cardiomediastinum',
                         'Lung Opacity',
                         'Lung Lesion',
                         'Consolidation',
                         'Pneumothorax',
                         'Pleural Effusion'],
                     [   'Edema',
                         'Atelectasis',
                         'Fracture',
                         'Pleural Other',
                         'Pneumonia']],
        'unc_value': -1,
        'upsample_factors': {   'Enlarged Cardiomediastinum': 1,
                                'Fracture': 2,
                                'Lung Lesion': 1,
                                'Pleural Other': 2},
        'use_class_weights': False}


# Data Distribution


```python
from src.architectures.benchmarks.benchmark_definitions import benchmark_from_logs

def get_distribution(labels):
    labels_df = pd.DataFrame(labels, columns=benchmark.label_columns)


    d = {'Pathology': [], 'Positive': [], 'Positive %': [], 'Negative': [], 'Negative %': [],}
    for label in labels_df.columns:
        values = labels_df.groupby(label)
        d['Pathology'].append(label)

        positive = values.size()[1.0] if 1.0 in values.size() else 0
        positive_percent = positive / labels_df.shape[0] * 100
        d['Positive'].append(positive)
        d['Positive %'].append(round(positive_percent, 2))

        negative = values.size()[-0.0] if -0.0 in values.size() else 0
        negative_percent = negative / labels_df.shape[0] * 100
        d['Negative'].append(negative)
        d['Negative %'].append(round(negative_percent, 2))
    
    df = pd.DataFrame(d)
    df = df.set_index('Pathology')

    return df
```


```python
if 'benchmark' in data.keys() and 'split_seed' in data['benchmark']:
    benchmark = benchmark_from_logs(data["benchmark"])

    train_labels = benchmark.traingen.get_labels()
    valid_labels = benchmark.valgen.get_labels()
    test_labels = benchmark.testgen.get_labels()

    print("Number train samples:", len(train_labels))
    print("Number valid samples:", len(valid_labels))
    print("Number test samples:", len(test_labels))
```

    Initialzed custom_binary_crossentropy with epsilon 1e-05
    Number train samples: 266998
    Number valid samples: 11596
    Number test samples: 234



```python
if 'benchmark' in data.keys() and 'split_seed' in data['benchmark']:
    train = get_distribution(train_labels)
    val = get_distribution(valid_labels)
    test = get_distribution(test_labels)

    positives = train[['Positive %']].merge(val[['Positive %']], left_index=True, right_index=True).merge(test[['Positive %']], left_index=True,  right_index=True).rename(columns={"Positive %_x": "Positives Train", "Positive %_y": "Positives Validation", "Positive %": "Positives Test", })
    positives.copy().plot(kind='bar', figsize=(10,7), title="Positive Labels Distribution")

    negatives = train[['Negative %']].merge(val[['Negative %']], left_index=True, right_index=True).merge(test[['Negative %']], left_index=True,  right_index=True).rename(columns={"Negative %_x": "Negative Train", "Negative %_y": "Negative Validation", "Negative %": "Negative Test", })
    negatives.copy().plot(kind='bar', figsize=(10,7), title="Negative Labels Distribution")

    train[['Positive %', 'Negative %']].copy().plot(kind='bar', figsize=(10,7), title="Training set")
    val[['Positive %', 'Negative %']].copy().plot(kind='bar', figsize=(10,7), title="Validation set")
    test[['Positive %', 'Negative %']].copy().plot(kind='bar', figsize=(10,7), title="Test set")
```


![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_21_0.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_21_1.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_21_2.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_21_3.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_21_4.png)



```python
train
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Positive</th>
      <th>Positive %</th>
      <th>Negative</th>
      <th>Negative %</th>
    </tr>
    <tr>
      <th>Pathology</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Enlarged Cardiomediastinum</th>
      <td>25768</td>
      <td>9.65</td>
      <td>241230</td>
      <td>90.35</td>
    </tr>
    <tr>
      <th>Cardiomegaly</th>
      <td>31317</td>
      <td>11.73</td>
      <td>235681</td>
      <td>88.27</td>
    </tr>
    <tr>
      <th>Lung Opacity</th>
      <td>126054</td>
      <td>47.21</td>
      <td>140944</td>
      <td>52.79</td>
    </tr>
    <tr>
      <th>Lung Lesion</th>
      <td>21954</td>
      <td>8.22</td>
      <td>245044</td>
      <td>91.78</td>
    </tr>
    <tr>
      <th>Edema</th>
      <td>70466</td>
      <td>26.39</td>
      <td>196532</td>
      <td>73.61</td>
    </tr>
    <tr>
      <th>Consolidation</th>
      <td>17236</td>
      <td>6.46</td>
      <td>249762</td>
      <td>93.54</td>
    </tr>
    <tr>
      <th>Pneumonia</th>
      <td>28840</td>
      <td>10.80</td>
      <td>238158</td>
      <td>89.20</td>
    </tr>
    <tr>
      <th>Atelectasis</th>
      <td>77599</td>
      <td>29.06</td>
      <td>189399</td>
      <td>70.94</td>
    </tr>
    <tr>
      <th>Pneumothorax</th>
      <td>23101</td>
      <td>8.65</td>
      <td>243897</td>
      <td>91.35</td>
    </tr>
    <tr>
      <th>Pleural Effusion</th>
      <td>96921</td>
      <td>36.30</td>
      <td>170077</td>
      <td>63.70</td>
    </tr>
    <tr>
      <th>Pleural Other</th>
      <td>23043</td>
      <td>8.63</td>
      <td>243955</td>
      <td>91.37</td>
    </tr>
    <tr>
      <th>Fracture</th>
      <td>33759</td>
      <td>12.64</td>
      <td>233239</td>
      <td>87.36</td>
    </tr>
  </tbody>
</table>
</div>




```python
val
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Positive</th>
      <th>Positive %</th>
      <th>Negative</th>
      <th>Negative %</th>
    </tr>
    <tr>
      <th>Pathology</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Enlarged Cardiomediastinum</th>
      <td>555</td>
      <td>4.79</td>
      <td>11041</td>
      <td>95.21</td>
    </tr>
    <tr>
      <th>Cardiomegaly</th>
      <td>1530</td>
      <td>13.19</td>
      <td>10066</td>
      <td>86.81</td>
    </tr>
    <tr>
      <th>Lung Opacity</th>
      <td>5413</td>
      <td>46.68</td>
      <td>6183</td>
      <td>53.32</td>
    </tr>
    <tr>
      <th>Lung Lesion</th>
      <td>484</td>
      <td>4.17</td>
      <td>11112</td>
      <td>95.83</td>
    </tr>
    <tr>
      <th>Edema</th>
      <td>3344</td>
      <td>28.84</td>
      <td>8252</td>
      <td>71.16</td>
    </tr>
    <tr>
      <th>Consolidation</th>
      <td>713</td>
      <td>6.15</td>
      <td>10883</td>
      <td>93.85</td>
    </tr>
    <tr>
      <th>Pneumonia</th>
      <td>1215</td>
      <td>10.48</td>
      <td>10381</td>
      <td>89.52</td>
    </tr>
    <tr>
      <th>Atelectasis</th>
      <td>3445</td>
      <td>29.71</td>
      <td>8151</td>
      <td>70.29</td>
    </tr>
    <tr>
      <th>Pneumothorax</th>
      <td>981</td>
      <td>8.46</td>
      <td>10615</td>
      <td>91.54</td>
    </tr>
    <tr>
      <th>Pleural Effusion</th>
      <td>4508</td>
      <td>38.88</td>
      <td>7088</td>
      <td>61.12</td>
    </tr>
    <tr>
      <th>Pleural Other</th>
      <td>315</td>
      <td>2.72</td>
      <td>11281</td>
      <td>97.28</td>
    </tr>
    <tr>
      <th>Fracture</th>
      <td>534</td>
      <td>4.61</td>
      <td>11062</td>
      <td>95.39</td>
    </tr>
  </tbody>
</table>
</div>




```python
test
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Positive</th>
      <th>Positive %</th>
      <th>Negative</th>
      <th>Negative %</th>
    </tr>
    <tr>
      <th>Pathology</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Enlarged Cardiomediastinum</th>
      <td>109</td>
      <td>46.58</td>
      <td>125</td>
      <td>53.42</td>
    </tr>
    <tr>
      <th>Cardiomegaly</th>
      <td>68</td>
      <td>29.06</td>
      <td>166</td>
      <td>70.94</td>
    </tr>
    <tr>
      <th>Lung Opacity</th>
      <td>126</td>
      <td>53.85</td>
      <td>108</td>
      <td>46.15</td>
    </tr>
    <tr>
      <th>Lung Lesion</th>
      <td>1</td>
      <td>0.43</td>
      <td>233</td>
      <td>99.57</td>
    </tr>
    <tr>
      <th>Edema</th>
      <td>45</td>
      <td>19.23</td>
      <td>189</td>
      <td>80.77</td>
    </tr>
    <tr>
      <th>Consolidation</th>
      <td>33</td>
      <td>14.10</td>
      <td>201</td>
      <td>85.90</td>
    </tr>
    <tr>
      <th>Pneumonia</th>
      <td>8</td>
      <td>3.42</td>
      <td>226</td>
      <td>96.58</td>
    </tr>
    <tr>
      <th>Atelectasis</th>
      <td>80</td>
      <td>34.19</td>
      <td>154</td>
      <td>65.81</td>
    </tr>
    <tr>
      <th>Pneumothorax</th>
      <td>8</td>
      <td>3.42</td>
      <td>226</td>
      <td>96.58</td>
    </tr>
    <tr>
      <th>Pleural Effusion</th>
      <td>67</td>
      <td>28.63</td>
      <td>167</td>
      <td>71.37</td>
    </tr>
    <tr>
      <th>Pleural Other</th>
      <td>1</td>
      <td>0.43</td>
      <td>233</td>
      <td>99.57</td>
    </tr>
    <tr>
      <th>Fracture</th>
      <td>0</td>
      <td>0.00</td>
      <td>234</td>
      <td>100.00</td>
    </tr>
  </tbody>
</table>
</div>



## Plot training & validation accuracy values


```python
for i, metric_key in enumerate(metric_keys):
    print_or_plot_metric(metric_key, metric_names[i], "Model "+metric_names[i])
```


![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_0.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_1.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_2.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_3.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_4.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_5.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_6.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_7.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_8.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_9.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_10.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_11.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_12.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_13.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_14.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_15.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_16.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_17.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_18.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_19.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_20.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_21.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_22.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_23.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_24.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_25.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_26.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_27.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_28.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_29.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_30.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_31.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_32.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_33.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_34.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_35.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_36.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_37.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_38.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_39.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_40.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_41.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_42.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_43.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_44.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_45.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_46.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_47.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_48.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_49.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_50.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_51.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_52.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_53.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_54.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_55.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_56.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_57.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_58.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_59.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_60.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_61.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_62.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_63.png)



![png](../uploads/a99f1906-e4a3-11ea-87a3-0242ac110005_26_64.png)



```python

```
