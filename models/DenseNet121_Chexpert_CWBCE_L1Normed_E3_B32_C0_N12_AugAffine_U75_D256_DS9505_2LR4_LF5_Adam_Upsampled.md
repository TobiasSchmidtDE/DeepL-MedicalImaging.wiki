# DenseNet121_Chexpert_CWBCE_L1Normed_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_2LR4_LF5_Adam_Upsampled
Version: 1

Trained DenseNet121 architecture using the 'Chexpert_CWBCE_L1Normed_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_2LR4_LF5_Adam_Upsampled' benchmark. The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
The training was done for 3 epochs using the Adam optimizer and weighted_binary_crossentropy loss.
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

    Trained DenseNet121 architecture using the 'Chexpert_CWBCE_L1Normed_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_2LR4_LF5_Adam_Upsampled' benchmark.
    
     The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
    
    
    The training was done for 3 epochs using the Adam optimizer and weighted_binary_crossentropy loss.
    
    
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


![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_8_0.png)



```python
if "lr" in history.keys():
    plot_epoch_metric("lr", "Learning Rate", "Learning Rate")
```


![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_9_0.png)


## Validation Scores


```python
for name, scores in history.items():
    if "val_" in name:
        print('Valid {}: '.format(name.replace("val_", "")), scores[-1])
```

    Valid loss:  0.21322165429592133
    Valid auc:  0.7880128026008606
    Valid precision:  0.6323627829551697
    Valid recall:  0.20458392798900604
    Valid f2_score:  0.23659400641918182
    Valid binary_accuracy:  0.8486260175704956
    Valid accuracy_enlarged_cardiomediastinum:  0.9467114210128784
    Valid accuracy_cardiomegaly:  0.888515830039978
    Valid accuracy_lung_opacity:  0.5344352722167969
    Valid accuracy_lung_lesion:  0.9374139308929443
    Valid accuracy_edema:  0.7969467043876648
    Valid accuracy_consolidation:  0.9307277202606201
    Valid accuracy_pneumonia:  0.8898645639419556
    Valid accuracy_atelectasis:  0.7043159008026123
    Valid accuracy_pneumothorax:  0.9240989089012146
    Valid accuracy_pleural_effusion:  0.7256657481193542
    Valid accuracy_pleural_other:  0.9622359871864319
    Valid accuracy_fracture:  0.9424070119857788
    Valid auc_enlarged_cardiomediastinum:  0.6590943336486816
    Valid auc_cardiomegaly:  0.8714712858200073
    Valid auc_lung_opacity:  0.7440831661224365
    Valid auc_lung_lesion:  0.7893044948577881
    Valid auc_edema:  0.8586170673370361
    Valid auc_consolidation:  0.7602399587631226
    Valid auc_pneumonia:  0.7379998564720154
    Valid auc_atelectasis:  0.721412718296051
    Valid auc_pneumothorax:  0.8679002523422241
    Valid auc_pleural_effusion:  0.8752998113632202
    Valid auc_pleural_other:  0.7838211059570312
    Valid auc_fracture:  0.7869091629981995
    Valid precision_enlarged_cardiomediastinum:  0.297468364238739
    Valid precision_cardiomegaly:  0.6403822898864746
    Valid precision_lung_opacity:  0.7272727489471436
    Valid precision_lung_lesion:  0.2545454502105713
    Valid precision_edema:  0.7117847800254822
    Valid precision_consolidation:  0.24719101190567017
    Valid precision_pneumonia:  0.42988505959510803
    Valid precision_atelectasis:  0.6888889074325562
    Valid precision_pneumothorax:  0.5780525207519531
    Valid precision_pleural_effusion:  0.8820483088493347
    Valid precision_pleural_other:  0.21226415038108826
    Valid precision_fracture:  0.29729729890823364
    Valid recall_enlarged_cardiomediastinum:  0.08468468487262726
    Valid recall_cardiomegaly:  0.350326806306839
    Valid recall_lung_opacity:  0.004433770664036274
    Valid recall_lung_lesion:  0.26033058762550354
    Valid recall_edema:  0.49850478768348694
    Valid recall_consolidation:  0.06171108037233353
    Valid recall_pneumonia:  0.15390945971012115
    Valid recall_atelectasis:  0.008998548611998558
    Valid recall_pneumothorax:  0.38124361634254456
    Valid recall_pleural_effusion:  0.34006211161613464
    Valid recall_pleural_other:  0.1428571492433548
    Valid recall_fracture:  0.18539325892925262
    Valid f2_score_enlarged_cardiomediastinum:  0.09882253408432007
    Valid f2_score_cardiomegaly:  0.38522350788116455
    Valid f2_score_lung_opacity:  0.005533779039978981
    Valid f2_score_lung_lesion:  0.2591526210308075
    Valid f2_score_edema:  0.5302837491035461
    Valid f2_score_consolidation:  0.07260725647211075
    Valid f2_score_pneumonia:  0.17658166587352753
    Valid f2_score_atelectasis:  0.011211573146283627
    Valid f2_score_pneumothorax:  0.40910083055496216
    Valid f2_score_pleural_effusion:  0.3877086043357849
    Valid f2_score_pleural_other:  0.15285326540470123
    Valid f2_score_fracture:  0.20048603415489197


## Test Scores


```python
if 'test' in data.keys() and data['test']:
    for score_name, score in data["test"].items():
        print('Test {}: '.format(score_name), score)

```

    Test loss:  0.30803051590919495
    Test auc:  0.757584810256958
    Test precision:  0.6000000238418579
    Test recall:  0.10439560562372208
    Test f2_score:  0.12505485117435455
    Test binary_accuracy:  0.8123220205307007
    Test accuracy_enlarged_cardiomediastinum:  0.5384615659713745
    Test accuracy_cardiomegaly:  0.7393162250518799
    Test accuracy_lung_opacity:  0.4615384638309479
    Test accuracy_lung_lesion:  0.9700854420661926
    Test accuracy_edema:  0.8803418874740601
    Test accuracy_consolidation:  0.867521345615387
    Test accuracy_pneumonia:  0.94017094373703
    Test accuracy_atelectasis:  0.6623931527137756
    Test accuracy_pneumothorax:  0.9529914259910583
    Test accuracy_pleural_effusion:  0.7735042572021484
    Test accuracy_pleural_other:  0.9786324501037598
    Test accuracy_fracture:  0.9829059839248657
    Test auc_enlarged_cardiomediastinum:  0.623155951499939
    Test auc_cardiomegaly:  0.7873405814170837
    Test auc_lung_opacity:  0.8933348059654236
    Test auc_lung_lesion:  0.8047210574150085
    Test auc_edema:  0.9260435104370117
    Test auc_consolidation:  0.8645408749580383
    Test auc_pneumonia:  0.7494469285011292
    Test auc_atelectasis:  0.8278408646583557
    Test auc_pneumothorax:  0.7936946153640747
    Test auc_pleural_effusion:  0.9131736755371094
    Test auc_pleural_other:  0.9077253937721252
    Test auc_fracture:  0.0
    Test precision_enlarged_cardiomediastinum:  1.0
    Test precision_cardiomegaly:  0.8888888955116272
    Test precision_lung_opacity:  0.0
    Test precision_lung_lesion:  0.0
    Test precision_edema:  0.774193525314331
    Test precision_consolidation:  1.0
    Test precision_pneumonia:  0.20000000298023224
    Test precision_atelectasis:  1.0
    Test precision_pneumothorax:  0.3333333432674408
    Test precision_pleural_effusion:  0.8888888955116272
    Test precision_pleural_other:  0.0
    Test precision_fracture:  0.0
    Test recall_enlarged_cardiomediastinum:  0.00917431153357029
    Test recall_cardiomegaly:  0.11764705926179886
    Test recall_lung_opacity:  0.0
    Test recall_lung_lesion:  0.0
    Test recall_edema:  0.5333333611488342
    Test recall_consolidation:  0.06060606241226196
    Test recall_pneumonia:  0.25
    Test recall_atelectasis:  0.012500000186264515
    Test recall_pneumothorax:  0.375
    Test recall_pleural_effusion:  0.23880596458911896
    Test recall_pleural_other:  0.0
    Test recall_fracture:  0.0
    Test f2_score_enlarged_cardiomediastinum:  0.011441647075116634
    Test f2_score_cardiomegaly:  0.1423487514257431
    Test f2_score_lung_opacity:  0.0
    Test f2_score_lung_lesion:  0.0
    Test f2_score_edema:  0.5687204599380493
    Test f2_score_consolidation:  0.0746268704533577
    Test f2_score_pneumonia:  0.2380952537059784
    Test f2_score_atelectasis:  0.015576324425637722
    Test f2_score_pneumothorax:  0.3658536374568939
    Test f2_score_pleural_effusion:  0.279720276594162
    Test f2_score_pleural_other:  0.0
    Test f2_score_fracture:  0.0


## Classification Report


```python
if 'classification_report' in data.keys() and data['classification_report']:
    print(data['classification_report'])
```

                                precision    recall  f1-score   support
    
    Enlarged Cardiomediastinum       1.00      0.01      0.02       109
                  Cardiomegaly       0.00      0.00      0.00        68
                  Lung Opacity       0.00      0.00      0.00       126
                   Lung Lesion       0.00      0.00      0.00         1
                         Edema       0.10      0.07      0.08        45
                 Consolidation       0.00      0.00      0.00        33
                     Pneumonia       0.00      0.00      0.00         8
                   Atelectasis       0.00      0.00      0.00        80
                  Pneumothorax       0.00      0.00      0.00         8
              Pleural Effusion       0.06      0.01      0.02        67
                 Pleural Other       0.00      0.00      0.00         1
                      Fracture       0.00      0.00      0.00         0
    
                     micro avg       0.05      0.01      0.02       546
                     macro avg       0.10      0.01      0.01       546
                  weighted avg       0.21      0.01      0.01       546
                   samples avg       0.02      0.00      0.01       546
    


## Benchmark Details


```python
pp = pprint.PrettyPrinter(indent=4)
if "benchmark" in data.keys():
    pp.pprint(data["benchmark"])
```

    {   'augmentation': 'affine',
        'batch_size': 32,
        'benchmark_name': 'Chexpert_CWBCE_L1Normed_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_2LR4_LF5_Adam_Upsampled',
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
        'learning_rate': 0.0002,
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
        'optimizer': 'Adam',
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


![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_21_0.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_21_1.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_21_2.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_21_3.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_21_4.png)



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


![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_0.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_1.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_2.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_3.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_4.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_5.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_6.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_7.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_8.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_9.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_10.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_11.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_12.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_13.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_14.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_15.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_16.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_17.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_18.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_19.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_20.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_21.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_22.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_23.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_24.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_25.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_26.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_27.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_28.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_29.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_30.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_31.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_32.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_33.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_34.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_35.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_36.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_37.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_38.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_39.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_40.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_41.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_42.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_43.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_44.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_45.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_46.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_47.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_48.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_49.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_50.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_51.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_52.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_53.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_54.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_55.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_56.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_57.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_58.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_59.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_60.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_61.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_62.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_63.png)



![png](../uploads/ef363064-e53c-11ea-8173-0242ac110005_26_64.png)



```python

```
