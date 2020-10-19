# DenseNet121_Chexpert_CWBCE_L1Normed_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_5LR1_LF1_SGD_Upsampled
Version: 1

Trained DenseNet121 architecture using the 'Chexpert_CWBCE_L1Normed_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_5LR1_LF1_SGD_Upsampled' benchmark. The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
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

    Trained DenseNet121 architecture using the 'Chexpert_CWBCE_L1Normed_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_5LR1_LF1_SGD_Upsampled' benchmark.
    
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


![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_8_0.png)



```python
if "lr" in history.keys():
    plot_epoch_metric("lr", "Learning Rate", "Learning Rate")
```


![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_9_0.png)


## Validation Scores


```python
for name, scores in history.items():
    if "val_" in name:
        print('Valid {}: '.format(name.replace("val_", "")), scores[-1])
```

    Valid loss:  0.21022436022758484
    Valid auc:  0.7932045459747314
    Valid precision:  0.6649434566497803
    Valid recall:  0.17866909503936768
    Valid f2_score:  0.2092781960964203
    Valid binary_accuracy:  0.8491216897964478
    Valid accuracy_enlarged_cardiomediastinum:  0.9470557570457458
    Valid accuracy_cardiomegaly:  0.8895202279090881
    Valid accuracy_lung_opacity:  0.532943069934845
    Valid accuracy_lung_lesion:  0.9521349668502808
    Valid accuracy_edema:  0.7745064496994019
    Valid accuracy_consolidation:  0.9325643181800842
    Valid accuracy_pneumonia:  0.8934803009033203
    Valid accuracy_atelectasis:  0.7033975720405579
    Valid accuracy_pneumothorax:  0.9249597787857056
    Valid accuracy_pleural_effusion:  0.7319214940071106
    Valid accuracy_pleural_other:  0.9575011134147644
    Valid accuracy_fracture:  0.9484332203865051
    Valid auc_enlarged_cardiomediastinum:  0.6722323894500732
    Valid auc_cardiomegaly:  0.8713809251785278
    Valid auc_lung_opacity:  0.749193549156189
    Valid auc_lung_lesion:  0.7977764010429382
    Valid auc_edema:  0.8538819551467896
    Valid auc_consolidation:  0.7602188587188721
    Valid auc_pneumonia:  0.7456307411193848
    Valid auc_atelectasis:  0.7205044031143188
    Valid auc_pneumothorax:  0.8577055931091309
    Valid auc_pleural_effusion:  0.8719906210899353
    Valid auc_pleural_other:  0.8152458071708679
    Valid auc_fracture:  0.8026924133300781
    Valid precision_enlarged_cardiomediastinum:  0.2945205569267273
    Valid precision_cardiomegaly:  0.6302083134651184
    Valid precision_lung_opacity:  0.6000000238418579
    Valid precision_lung_lesion:  0.343478262424469
    Valid precision_edema:  0.7471342086791992
    Valid precision_consolidation:  0.28930819034576416
    Valid precision_pneumonia:  0.4527363181114197
    Valid precision_atelectasis:  0.75
    Valid precision_pneumothorax:  0.6029684543609619
    Valid precision_pleural_effusion:  0.8633766174316406
    Valid precision_pleural_other:  0.18505337834358215
    Valid precision_fracture:  0.36734694242477417
    Valid recall_enlarged_cardiomediastinum:  0.07747747749090195
    Valid recall_cardiomegaly:  0.39542484283447266
    Valid recall_lung_opacity:  0.0005542213330045342
    Valid recall_lung_lesion:  0.16322314739227295
    Valid recall_edema:  0.3313397169113159
    Valid recall_consolidation:  0.06451612710952759
    Valid recall_pneumonia:  0.07489711791276932
    Valid recall_atelectasis:  0.0034833091776818037
    Valid recall_pneumothorax:  0.33129459619522095
    Valid recall_pleural_effusion:  0.36867791414260864
    Valid recall_pleural_other:  0.16507937014102936
    Valid recall_fracture:  0.16853933036327362
    Valid f2_score_enlarged_cardiomediastinum:  0.09087067097425461
    Valid f2_score_cardiomegaly:  0.4272598624229431
    Valid f2_score_lung_opacity:  0.0006926166824996471
    Valid f2_score_lung_lesion:  0.182363823056221
    Valid f2_score_edema:  0.37283802032470703
    Valid f2_score_consolidation:  0.07638658583164215
    Valid f2_score_pneumonia:  0.08990317583084106
    Valid f2_score_atelectasis:  0.004349086433649063
    Valid f2_score_pneumothorax:  0.36410483717918396
    Valid f2_score_pleural_effusion:  0.41639524698257446
    Valid f2_score_pleural_other:  0.16872161626815796
    Valid f2_score_fracture:  0.18899622559547424


## Test Scores


```python
if 'test' in data.keys() and data['test']:
    for score_name, score in data["test"].items():
        print('Test {}: '.format(score_name), score)

```

    Test loss:  0.3001845180988312
    Test auc:  0.7663888931274414
    Test precision:  0.6206896305084229
    Test recall:  0.09890110045671463
    Test f2_score:  0.11889035999774933
    Test binary_accuracy:  0.813034176826477
    Test accuracy_enlarged_cardiomediastinum:  0.5427350401878357
    Test accuracy_cardiomegaly:  0.747863233089447
    Test accuracy_lung_opacity:  0.4615384638309479
    Test accuracy_lung_lesion:  0.9786324501037598
    Test accuracy_edema:  0.8803418874740601
    Test accuracy_consolidation:  0.8632478713989258
    Test accuracy_pneumonia:  0.9615384340286255
    Test accuracy_atelectasis:  0.6581196784973145
    Test accuracy_pneumothorax:  0.9572649598121643
    Test accuracy_pleural_effusion:  0.7905982732772827
    Test accuracy_pleural_other:  0.9529914259910583
    Test accuracy_fracture:  0.9615384340286255
    Test auc_enlarged_cardiomediastinum:  0.5245504379272461
    Test auc_cardiomegaly:  0.8030652403831482
    Test auc_lung_opacity:  0.9119635820388794
    Test auc_lung_lesion:  0.8776824474334717
    Test auc_edema:  0.9342739582061768
    Test auc_consolidation:  0.9210010766983032
    Test auc_pneumonia:  0.7771016955375671
    Test auc_atelectasis:  0.831818163394928
    Test auc_pneumothorax:  0.7414270043373108
    Test auc_pleural_effusion:  0.9231387972831726
    Test auc_pleural_other:  0.9506437182426453
    Test auc_fracture:  0.0
    Test precision_enlarged_cardiomediastinum:  1.0
    Test precision_cardiomegaly:  1.0
    Test precision_lung_opacity:  0.0
    Test precision_lung_lesion:  0.0
    Test precision_edema:  0.8399999737739563
    Test precision_consolidation:  1.0
    Test precision_pneumonia:  0.3333333432674408
    Test precision_atelectasis:  0.0
    Test precision_pneumothorax:  0.25
    Test precision_pleural_effusion:  0.949999988079071
    Test precision_pleural_other:  0.0
    Test precision_fracture:  0.0
    Test recall_enlarged_cardiomediastinum:  0.01834862306714058
    Test recall_cardiomegaly:  0.13235294818878174
    Test recall_lung_opacity:  0.0
    Test recall_lung_lesion:  0.0
    Test recall_edema:  0.46666666865348816
    Test recall_consolidation:  0.03030303120613098
    Test recall_pneumonia:  0.125
    Test recall_atelectasis:  0.0
    Test recall_pneumothorax:  0.125
    Test recall_pleural_effusion:  0.28358209133148193
    Test recall_pleural_other:  0.0
    Test recall_fracture:  0.0
    Test f2_score_enlarged_cardiomediastinum:  0.02283104881644249
    Test f2_score_cardiomegaly:  0.16014236211776733
    Test f2_score_lung_opacity:  0.0
    Test f2_score_lung_lesion:  0.0
    Test f2_score_edema:  0.5121951103210449
    Test f2_score_consolidation:  0.037593986839056015
    Test f2_score_pneumonia:  0.1428571492433548
    Test f2_score_atelectasis:  0.0
    Test f2_score_pneumothorax:  0.1388888955116272
    Test f2_score_pleural_effusion:  0.3298611044883728
    Test f2_score_pleural_other:  0.0
    Test f2_score_fracture:  0.0


## Classification Report


```python
if 'classification_report' in data.keys() and data['classification_report']:
    print(data['classification_report'])
```

                                precision    recall  f1-score   support
    
    Enlarged Cardiomediastinum       0.50      0.01      0.02       109
                  Cardiomegaly       0.22      0.03      0.05        68
                  Lung Opacity       0.00      0.00      0.00       126
                   Lung Lesion       0.00      0.00      0.00         1
                         Edema       0.16      0.09      0.11        45
                 Consolidation       0.00      0.00      0.00        33
                     Pneumonia       0.00      0.00      0.00         8
                   Atelectasis       0.00      0.00      0.00        80
                  Pneumothorax       0.00      0.00      0.00         8
              Pleural Effusion       0.20      0.06      0.09        67
                 Pleural Other       0.00      0.00      0.00         1
                      Fracture       0.00      0.00      0.00         0
    
                     micro avg       0.13      0.02      0.03       546
                     macro avg       0.09      0.02      0.02       546
                  weighted avg       0.17      0.02      0.03       546
                   samples avg       0.04      0.01      0.02       546
    


## Benchmark Details


```python
pp = pprint.PrettyPrinter(indent=4)
if "benchmark" in data.keys():
    pp.pprint(data["benchmark"])
```

    {   'augmentation': 'affine',
        'batch_size': 32,
        'benchmark_name': 'Chexpert_CWBCE_L1Normed_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_5LR1_LF1_SGD_Upsampled',
        'class_weights': [   1.0471136569976807,
                             0.8615774512290955,
                             0.21405130624771118,
                             1.2290253639221191,
                             0.3829084038734436,
                             1.5654457807540894,
                             0.9355764389038086,
                             0.3477109670639038,
                             1.1680023670196533,
                             0.27839189767837524,
                             1.1709423065185547,
                             0.7992541790008545],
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
        'learning_rate': 0.5,
        'loss': 'weighted_binary_crossentropy',
        'lr_factor': 0.1,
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
        'negative_weights': [   0.7336834073066711,
                                0.7509576678276062,
                                1.2557218074798584,
                                0.7222639918327332,
                                0.9005477428436279,
                                0.7086204290390015,
                                0.7431471943855286,
                                0.9344634413719177,
                                0.7256606221199036,
                                1.0406254529953003,
                                0.7254881262779236,
                                0.7588201761245728],
        'num_samples_test': 234,
        'num_samples_train': 266998,
        'num_samples_validation': 11596,
        'optimizer': 'SGD',
        'path_column': 'Path',
        'path_column_prefix': '',
        'positive_weights': [   1.0471136569976807,
                                0.8615774512290955,
                                0.21405130624771118,
                                1.2290253639221191,
                                0.3829084038734436,
                                1.5654457807540894,
                                0.9355764389038086,
                                0.3477109670639038,
                                1.1680023670196533,
                                0.27839189767837524,
                                1.1709423065185547,
                                0.7992541790008545],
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


![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_21_0.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_21_1.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_21_2.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_21_3.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_21_4.png)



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


![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_0.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_1.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_2.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_3.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_4.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_5.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_6.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_7.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_8.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_9.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_10.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_11.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_12.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_13.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_14.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_15.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_16.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_17.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_18.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_19.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_20.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_21.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_22.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_23.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_24.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_25.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_26.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_27.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_28.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_29.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_30.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_31.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_32.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_33.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_34.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_35.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_36.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_37.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_38.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_39.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_40.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_41.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_42.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_43.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_44.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_45.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_46.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_47.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_48.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_49.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_50.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_51.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_52.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_53.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_54.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_55.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_56.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_57.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_58.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_59.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_60.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_61.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_62.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_63.png)



![png](../uploads/5dcb7ecc-e4e2-11ea-96c6-0242ac110005_26_64.png)



```python

```
