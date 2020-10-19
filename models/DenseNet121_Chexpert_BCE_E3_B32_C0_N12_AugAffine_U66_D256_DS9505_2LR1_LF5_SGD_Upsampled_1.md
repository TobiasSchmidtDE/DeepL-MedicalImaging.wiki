# DenseNet121_Chexpert_BCE_E3_B32_C0_N12_AugAffine_U66_D256_DS9505_2LR1_LF5_SGD_Upsampled_1
Version: 1

Trained DenseNet121 architecture using the 'Chexpert_BCE_E3_B32_C0_N12_AugAffine_U66_D256_DS9505_2LR1_LF5_SGD_Upsampled_1' benchmark. The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
The training was done for 3 epochs using the SGD optimizer and custom_binary_crossentropy loss.
A total of 12 labels/pathologies were included in the training and encoded using the '[['Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Consolidation', 'Pneumothorax', 'Pleural Effusion'], ['Edema', 'Enlarged Cardiomediastinum', 'Atelectasis', 'Fracture', 'Pleural Other', 'Pneumonia']]' method.
The traing set included 281716 number of sample, the validation set 11596, and the test set 234. 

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

    Trained DenseNet121 architecture using the 'Chexpert_BCE_E3_B32_C0_N12_AugAffine_U66_D256_DS9505_2LR1_LF5_SGD_Upsampled_1' benchmark.
    
     The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
    
    
    The training was done for 3 epochs using the SGD optimizer and custom_binary_crossentropy loss.
    
    
    A total of 12 labels/pathologies were included in the training and encoded using the '[['Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Consolidation', 'Pneumothorax', 'Pleural Effusion'], ['Edema', 'Enlarged Cardiomediastinum', 'Atelectasis', 'Fracture', 'Pleural Other', 'Pneumonia']]' method.
    
    
    The traing set included 281716 number of sample, the validation set 11596, and the test set 234.
    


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


![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_8_0.png)



```python
if "lr" in history.keys():
    plot_epoch_metric("lr", "Learning Rate", "Learning Rate")
```


![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_9_0.png)


## Validation Scores


```python
for name, scores in history.items():
    if "val_" in name:
        print('Valid {}: '.format(name.replace("val_", "")), scores[-1])
```

    Valid loss:  0.3221682608127594
    Valid auc:  0.7765331864356995
    Valid precision:  0.6366024613380432
    Valid recall:  0.4602625370025635
    Valid f2_score:  0.4872567057609558
    Valid binary_accuracy:  0.8633649349212646
    Valid accuracy_enlarged_cardiomediastinum:  0.8916150331497192
    Valid accuracy_cardiomegaly:  0.8883150219917297
    Valid accuracy_lung_opacity:  0.6748450398445129
    Valid accuracy_lung_lesion:  0.9541437029838562
    Valid accuracy_edema:  0.7789255976676941
    Valid accuracy_consolidation:  0.9377582669258118
    Valid accuracy_pneumonia:  0.8953167796134949
    Valid accuracy_atelectasis:  0.7118342518806458
    Valid accuracy_pneumothorax:  0.9237259030342102
    Valid accuracy_pleural_effusion:  0.7951101660728455
    Valid accuracy_pleural_other:  0.959882915019989
    Valid accuracy_fracture:  0.9475722908973694
    Valid auc_enlarged_cardiomediastinum:  0.6222381591796875
    Valid auc_cardiomegaly:  0.8689537048339844
    Valid auc_lung_opacity:  0.7429268956184387
    Valid auc_lung_lesion:  0.7690703868865967
    Valid auc_edema:  0.8464341163635254
    Valid auc_consolidation:  0.7587060332298279
    Valid auc_pneumonia:  0.7404478788375854
    Valid auc_atelectasis:  0.7208356857299805
    Valid auc_pneumothorax:  0.8309381604194641
    Valid auc_pleural_effusion:  0.8736870884895325
    Valid auc_pleural_other:  0.7846264243125916
    Valid auc_fracture:  0.7595342993736267
    Valid precision_enlarged_cardiomediastinum:  0.3153846263885498
    Valid precision_cardiomegaly:  0.6750741600990295
    Valid precision_lung_opacity:  0.6522945761680603
    Valid precision_lung_lesion:  0.3641618490219116
    Valid precision_edema:  0.5963484048843384
    Valid precision_consolidation:  0.4137931168079376
    Valid precision_pneumonia:  0.5153846144676208
    Valid precision_atelectasis:  0.5338441729545593
    Valid precision_pneumothorax:  0.6938775777816772
    Valid precision_pleural_effusion:  0.7495331168174744
    Valid precision_pleural_other:  0.1644444465637207
    Valid precision_fracture:  0.3271889388561249
    Valid recall_enlarged_cardiomediastinum:  0.03385631740093231
    Valid recall_cardiomegaly:  0.29738563299179077
    Valid recall_lung_opacity:  0.6512100696563721
    Valid recall_lung_lesion:  0.13016529381275177
    Valid recall_edema:  0.722787082195282
    Valid recall_consolidation:  0.01683029532432556
    Valid recall_pneumonia:  0.05514403432607651
    Valid recall_atelectasis:  0.24267053604125977
    Valid recall_pneumothorax:  0.17329256236553192
    Valid recall_pleural_effusion:  0.7122892737388611
    Valid recall_pleural_other:  0.11746031790971756
    Valid recall_fracture:  0.1329587996006012
    Valid f2_score_enlarged_cardiomediastinum:  0.041214317083358765
    Valid f2_score_cardiomegaly:  0.33485427498817444
    Valid f2_score_lung_opacity:  0.6514266729354858
    Valid f2_score_lung_lesion:  0.14935988187789917
    Valid f2_score_edema:  0.6933845281600952
    Valid f2_score_consolidation:  0.020826103165745735
    Valid f2_score_pneumonia:  0.06713426858186722
    Valid f2_score_atelectasis:  0.2723836898803711
    Valid f2_score_pneumothorax:  0.20388582348823547
    Valid f2_score_pleural_effusion:  0.719438910484314
    Valid f2_score_pleural_other:  0.12457913160324097
    Valid f2_score_fracture:  0.15087121725082397


## Test Scores


```python
if 'test' in data.keys() and data['test']:
    for score_name, score in data["test"].items():
        print('Test {}: '.format(score_name), score)

```

    Test loss:  0.364361435174942
    Test auc:  0.7743986248970032
    Test precision:  0.7413127422332764
    Test recall:  0.35164836049079895
    Test f2_score:  0.39295947551727295
    Test binary_accuracy:  0.850071370601654
    Test accuracy_enlarged_cardiomediastinum:  0.5384615659713745
    Test accuracy_cardiomegaly:  0.7179487347602844
    Test accuracy_lung_opacity:  0.7606837749481201
    Test accuracy_lung_lesion:  0.9829059839248657
    Test accuracy_edema:  0.8547008633613586
    Test accuracy_consolidation:  0.8632478713989258
    Test accuracy_pneumonia:  0.9615384340286255
    Test accuracy_atelectasis:  0.7264957427978516
    Test accuracy_pneumothorax:  0.9658119678497314
    Test accuracy_pleural_effusion:  0.867521345615387
    Test accuracy_pleural_other:  0.9786324501037598
    Test accuracy_fracture:  0.9829059839248657
    Test auc_enlarged_cardiomediastinum:  0.5588623881340027
    Test auc_cardiomegaly:  0.7866317629814148
    Test auc_lung_opacity:  0.891681432723999
    Test auc_lung_lesion:  0.9442059993743896
    Test auc_edema:  0.8951204419136047
    Test auc_consolidation:  0.8982360363006592
    Test auc_pneumonia:  0.8050332069396973
    Test auc_atelectasis:  0.8215503096580505
    Test auc_pneumothorax:  0.8420906662940979
    Test auc_pleural_effusion:  0.9266243577003479
    Test auc_pleural_other:  0.9227468371391296
    Test auc_fracture:  0.0
    Test precision_enlarged_cardiomediastinum:  1.0
    Test precision_cardiomegaly:  1.0
    Test precision_lung_opacity:  0.8804348111152649
    Test precision_lung_lesion:  0.0
    Test precision_edema:  0.5932203531265259
    Test precision_consolidation:  1.0
    Test precision_pneumonia:  0.3333333432674408
    Test precision_atelectasis:  0.7222222089767456
    Test precision_pneumothorax:  0.5
    Test precision_pleural_effusion:  0.8461538553237915
    Test precision_pleural_other:  0.0
    Test precision_fracture:  0.0
    Test recall_enlarged_cardiomediastinum:  0.00917431153357029
    Test recall_cardiomegaly:  0.029411764815449715
    Test recall_lung_opacity:  0.6428571343421936
    Test recall_lung_lesion:  0.0
    Test recall_edema:  0.7777777910232544
    Test recall_consolidation:  0.03030303120613098
    Test recall_pneumonia:  0.125
    Test recall_atelectasis:  0.32499998807907104
    Test recall_pneumothorax:  0.125
    Test recall_pleural_effusion:  0.6567164063453674
    Test recall_pleural_other:  0.0
    Test recall_fracture:  0.0
    Test f2_score_enlarged_cardiomediastinum:  0.011441647075116634
    Test f2_score_cardiomegaly:  0.036496348679065704
    Test f2_score_lung_opacity:  0.679530143737793
    Test f2_score_lung_lesion:  0.0
    Test f2_score_edema:  0.7322176694869995
    Test f2_score_consolidation:  0.037593986839056015
    Test f2_score_pneumonia:  0.1428571492433548
    Test f2_score_atelectasis:  0.3651685118675232
    Test f2_score_pneumothorax:  0.14705882966518402
    Test f2_score_pleural_effusion:  0.6875
    Test f2_score_pleural_other:  0.0
    Test f2_score_fracture:  0.0


## Classification Report


```python
if 'classification_report' in data.keys() and data['classification_report']:
    print(data['classification_report'])
```

                                precision    recall  f1-score   support
    
    Enlarged Cardiomediastinum       0.00      0.00      0.00       109
                  Cardiomegaly       0.50      0.01      0.03        68
                  Lung Opacity       0.46      0.33      0.39       126
                   Lung Lesion       0.00      0.00      0.00         1
                         Edema       0.25      0.33      0.29        45
                 Consolidation       0.00      0.00      0.00        33
                     Pneumonia       0.00      0.00      0.00         8
                   Atelectasis       0.39      0.17      0.24        80
                  Pneumothorax       0.00      0.00      0.00         8
              Pleural Effusion       0.21      0.16      0.18        67
                 Pleural Other       0.00      0.00      0.00         1
                      Fracture       0.00      0.00      0.00         0
    
                     micro avg       0.32      0.15      0.21       546
                     macro avg       0.15      0.09      0.09       546
                  weighted avg       0.27      0.15      0.17       546
                   samples avg       0.20      0.11      0.13       546
    


## Benchmark Details


```python
pp = pprint.PrettyPrinter(indent=4)
if "benchmark" in data.keys():
    pp.pprint(data["benchmark"])
```

    {   'augmentation': 'affine',
        'batch_size': 32,
        'benchmark_name': 'Chexpert_BCE_E3_B32_C0_N12_AugAffine_U66_D256_DS9505_2LR1_LF5_SGD_Upsampled_1',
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
        'learning_rate': 0.2,
        'loss': 'custom_binary_crossentropy',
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
        'negative_weights': [   1.24371337890625,
                                1.1267648935317993,
                                1.9023939371109009,
                                1.09058678150177,
                                1.3542345762252808,
                                1.0691674947738647,
                                1.120829463005066,
                                1.4091436862945557,
                                1.0935161113739014,
                                1.569430947303772,
                                1.0970591306686401,
                                1.1454198360443115],
        'num_samples_test': 234,
        'num_samples_train': 281716,
        'num_samples_validation': 11596,
        'optimizer': 'SGD',
        'path_column': 'Path',
        'path_column_prefix': '',
        'positive_weights': [   5.103180885314941,
                                8.888622283935547,
                                2.108163595199585,
                                12.039145469665527,
                                3.822988271713257,
                                15.45766830444336,
                                9.276127815246582,
                                3.444129228591919,
                                11.693342208862305,
                                2.756139039993286,
                                11.303001403808594,
                                7.87664270401001],
        'shuffle': True,
        'split_seed': 6122156,
        'u_enc': [   [   'Cardiomegaly',
                         'Lung Opacity',
                         'Lung Lesion',
                         'Consolidation',
                         'Pneumothorax',
                         'Pleural Effusion'],
                     [   'Edema',
                         'Enlarged Cardiomediastinum',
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
    Number train samples: 281716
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


![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_21_0.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_21_1.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_21_2.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_21_3.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_21_4.png)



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
      <td>55204</td>
      <td>19.60</td>
      <td>226512</td>
      <td>80.40</td>
    </tr>
    <tr>
      <th>Cardiomegaly</th>
      <td>31694</td>
      <td>11.25</td>
      <td>250022</td>
      <td>88.75</td>
    </tr>
    <tr>
      <th>Lung Opacity</th>
      <td>133631</td>
      <td>47.43</td>
      <td>148085</td>
      <td>52.57</td>
    </tr>
    <tr>
      <th>Lung Lesion</th>
      <td>23400</td>
      <td>8.31</td>
      <td>258316</td>
      <td>91.69</td>
    </tr>
    <tr>
      <th>Edema</th>
      <td>73690</td>
      <td>26.16</td>
      <td>208026</td>
      <td>73.84</td>
    </tr>
    <tr>
      <th>Consolidation</th>
      <td>18225</td>
      <td>6.47</td>
      <td>263491</td>
      <td>93.53</td>
    </tr>
    <tr>
      <th>Pneumonia</th>
      <td>30370</td>
      <td>10.78</td>
      <td>251346</td>
      <td>89.22</td>
    </tr>
    <tr>
      <th>Atelectasis</th>
      <td>81796</td>
      <td>29.03</td>
      <td>199920</td>
      <td>70.97</td>
    </tr>
    <tr>
      <th>Pneumothorax</th>
      <td>24092</td>
      <td>8.55</td>
      <td>257624</td>
      <td>91.45</td>
    </tr>
    <tr>
      <th>Pleural Effusion</th>
      <td>102214</td>
      <td>36.28</td>
      <td>179502</td>
      <td>63.72</td>
    </tr>
    <tr>
      <th>Pleural Other</th>
      <td>24924</td>
      <td>8.85</td>
      <td>256792</td>
      <td>91.15</td>
    </tr>
    <tr>
      <th>Fracture</th>
      <td>35766</td>
      <td>12.70</td>
      <td>245950</td>
      <td>87.30</td>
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
      <td>1211</td>
      <td>10.44</td>
      <td>10385</td>
      <td>89.56</td>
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


![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_0.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_1.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_2.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_3.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_4.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_5.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_6.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_7.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_8.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_9.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_10.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_11.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_12.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_13.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_14.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_15.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_16.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_17.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_18.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_19.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_20.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_21.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_22.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_23.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_24.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_25.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_26.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_27.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_28.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_29.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_30.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_31.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_32.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_33.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_34.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_35.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_36.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_37.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_38.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_39.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_40.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_41.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_42.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_43.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_44.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_45.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_46.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_47.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_48.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_49.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_50.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_51.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_52.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_53.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_54.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_55.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_56.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_57.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_58.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_59.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_60.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_61.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_62.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_63.png)



![png](../uploads/5663f98e-e44c-11ea-bed5-0242ac110005_26_64.png)



```python

```
