# DenseNet121_Chexpert_BCE_E3_B32_C0_N12_Uones_D256_DS9505_2LR1_LF5_SGD_Upsampled_1
Version: 1

Trained DenseNet121 architecture using the 'Chexpert_BCE_E3_B32_C0_N12_Uones_D256_DS9505_2LR1_LF5_SGD_Upsampled_1' benchmark. The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
The training was done for 3 epochs using the SGD optimizer and custom_binary_crossentropy loss.
A total of 12 labels/pathologies were included in the training and encoded using the 'uones' method.
The traing set included 283748 number of sample, the validation set 11596, and the test set 234. 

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

    Trained DenseNet121 architecture using the 'Chexpert_BCE_E3_B32_C0_N12_Uones_D256_DS9505_2LR1_LF5_SGD_Upsampled_1' benchmark.
    
     The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
    
    
    The training was done for 3 epochs using the SGD optimizer and custom_binary_crossentropy loss.
    
    
    A total of 12 labels/pathologies were included in the training and encoded using the 'uones' method.
    
    
    The traing set included 283748 number of sample, the validation set 11596, and the test set 234.
    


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


![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_8_0.png)



```python
if "lr" in history.keys():
    plot_epoch_metric("lr", "Learning Rate", "Learning Rate")
```


![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_9_0.png)


## Validation Scores


```python
for name, scores in history.items():
    if "val_" in name:
        print('Valid {}: '.format(name.replace("val_", "")), scores[-1])
```

    Valid loss:  0.3625219762325287
    Valid auc:  0.7474276423454285
    Valid precision:  0.6250184178352356
    Valid recall:  0.47684404253959656
    Valid f2_score:  0.5005786418914795
    Valid binary_accuracy:  0.844917893409729
    Valid accuracy_enlarged_cardiomediastinum:  0.8628041744232178
    Valid accuracy_cardiomegaly:  0.8556588292121887
    Valid accuracy_lung_opacity:  0.6687901616096497
    Valid accuracy_lung_lesion:  0.947227954864502
    Valid accuracy_edema:  0.7906910181045532
    Valid accuracy_consolidation:  0.8110365271568298
    Valid accuracy_pneumonia:  0.8942263126373291
    Valid accuracy_atelectasis:  0.704373300075531
    Valid accuracy_pneumothorax:  0.9137396812438965
    Valid accuracy_pleural_effusion:  0.7844066023826599
    Valid accuracy_pleural_other:  0.9601411819458008
    Valid accuracy_fracture:  0.9469696879386902
    Valid auc_enlarged_cardiomediastinum:  0.5876564979553223
    Valid auc_cardiomegaly:  0.8378764390945435
    Valid auc_lung_opacity:  0.7331438064575195
    Valid auc_lung_lesion:  0.7230053544044495
    Valid auc_edema:  0.8466790318489075
    Valid auc_consolidation:  0.6951709389686584
    Valid auc_pneumonia:  0.7269076704978943
    Valid auc_atelectasis:  0.7095611691474915
    Valid auc_pneumothorax:  0.8118808269500732
    Valid auc_pleural_effusion:  0.8640884757041931
    Valid auc_pleural_other:  0.7253856658935547
    Valid auc_fracture:  0.7077759504318237
    Valid precision_enlarged_cardiomediastinum:  0.1902438998222351
    Valid precision_cardiomegaly:  0.6014235019683838
    Valid precision_lung_opacity:  0.6332169771194458
    Valid precision_lung_lesion:  0.3333333432674408
    Valid precision_edema:  0.6438442468643188
    Valid precision_consolidation:  0.4333333373069763
    Valid precision_pneumonia:  0.46739131212234497
    Valid precision_atelectasis:  0.5040485858917236
    Valid precision_pneumothorax:  0.699999988079071
    Valid precision_pleural_effusion:  0.7513971924781799
    Valid precision_pleural_other:  0.14077669382095337
    Valid precision_fracture:  0.26436781883239746
    Valid recall_enlarged_cardiomediastinum:  0.09661436825990677
    Valid recall_cardiomegaly:  0.43112245202064514
    Valid recall_lung_opacity:  0.7670894861221313
    Valid recall_lung_lesion:  0.09269162267446518
    Valid recall_edema:  0.6130383014678955
    Valid recall_consolidation:  0.01790633611381054
    Valid recall_pneumonia:  0.0707818940281868
    Valid recall_atelectasis:  0.28911465406417847
    Valid recall_pneumothorax:  0.1815742403268814
    Valid recall_pleural_effusion:  0.7630137205123901
    Valid recall_pleural_other:  0.09206349402666092
    Valid recall_fracture:  0.08614232391119003
    Valid f2_score_enlarged_cardiomediastinum:  0.1071624830365181
    Valid f2_score_cardiomegaly:  0.45700377225875854
    Valid f2_score_lung_opacity:  0.7359701991081238
    Valid f2_score_lung_lesion:  0.10833333432674408
    Valid f2_score_edema:  0.6189613938331604
    Valid f2_score_consolidation:  0.022154057398438454
    Valid f2_score_pneumonia:  0.08524980396032333
    Valid f2_score_atelectasis:  0.3160700500011444
    Valid f2_score_pneumothorax:  0.21314574778079987
    Valid f2_score_pleural_effusion:  0.7606617212295532
    Valid f2_score_pleural_other:  0.09890858829021454
    Valid f2_score_fracture:  0.09956710040569305


## Test Scores


```python
if 'test' in data.keys() and data['test']:
    for score_name, score in data["test"].items():
        print('Test {}: '.format(score_name), score)

```

    Test loss:  0.3333183228969574
    Test auc:  0.7546828389167786
    Test precision:  0.7192429304122925
    Test recall:  0.4175824224948883
    Test f2_score:  0.45581769943237305
    Test binary_accuracy:  0.8550569415092468
    Test accuracy_enlarged_cardiomediastinum:  0.5213675498962402
    Test accuracy_cardiomegaly:  0.7649572491645813
    Test accuracy_lung_opacity:  0.8290598392486572
    Test accuracy_lung_lesion:  0.9829059839248657
    Test accuracy_edema:  0.8589743375778198
    Test accuracy_consolidation:  0.8504273295402527
    Test accuracy_pneumonia:  0.9658119678497314
    Test accuracy_atelectasis:  0.7008547186851501
    Test accuracy_pneumothorax:  0.9615384340286255
    Test accuracy_pleural_effusion:  0.8803418874740601
    Test accuracy_pleural_other:  0.9658119678497314
    Test accuracy_fracture:  0.9786324501037598
    Test auc_enlarged_cardiomediastinum:  0.5119633078575134
    Test auc_cardiomegaly:  0.8069187998771667
    Test auc_lung_opacity:  0.9006099700927734
    Test auc_lung_lesion:  0.9098711609840393
    Test auc_edema:  0.918577253818512
    Test auc_consolidation:  0.8795416951179504
    Test auc_pneumonia:  0.7466814517974854
    Test auc_atelectasis:  0.7793019413948059
    Test auc_pneumothorax:  0.7975662350654602
    Test auc_pleural_effusion:  0.9124587178230286
    Test auc_pleural_other:  0.8927038311958313
    Test auc_fracture:  0.0
    Test precision_enlarged_cardiomediastinum:  0.4000000059604645
    Test precision_cardiomegaly:  0.8421052694320679
    Test precision_lung_opacity:  0.8981481194496155
    Test precision_lung_lesion:  0.0
    Test precision_edema:  0.6304348111152649
    Test precision_consolidation:  0.0
    Test precision_pneumonia:  0.0
    Test precision_atelectasis:  0.6190476417541504
    Test precision_pneumothorax:  0.3333333432674408
    Test precision_pleural_effusion:  0.7910447716712952
    Test precision_pleural_other:  0.0
    Test precision_fracture:  0.0
    Test recall_enlarged_cardiomediastinum:  0.055045872926712036
    Test recall_cardiomegaly:  0.23529411852359772
    Test recall_lung_opacity:  0.7698412537574768
    Test recall_lung_lesion:  0.0
    Test recall_edema:  0.644444465637207
    Test recall_consolidation:  0.0
    Test recall_pneumonia:  0.0
    Test recall_atelectasis:  0.32499998807907104
    Test recall_pneumothorax:  0.125
    Test recall_pleural_effusion:  0.7910447716712952
    Test recall_pleural_other:  0.0
    Test recall_fracture:  0.0
    Test f2_score_enlarged_cardiomediastinum:  0.06651885062456131
    Test f2_score_cardiomegaly:  0.27491408586502075
    Test f2_score_lung_opacity:  0.7924836277961731
    Test f2_score_lung_lesion:  0.0
    Test f2_score_edema:  0.6415929794311523
    Test f2_score_consolidation:  0.0
    Test f2_score_pneumonia:  0.0
    Test f2_score_atelectasis:  0.3591160178184509
    Test f2_score_pneumothorax:  0.1428571492433548
    Test f2_score_pleural_effusion:  0.7910448312759399
    Test f2_score_pleural_other:  0.0
    Test f2_score_fracture:  0.0


## Classification Report


```python
if 'classification_report' in data.keys() and data['classification_report']:
    print(data['classification_report'])
```

                                precision    recall  f1-score   support
    
    Enlarged Cardiomediastinum       0.13      0.02      0.03       109
                  Cardiomegaly       0.21      0.06      0.09        68
                  Lung Opacity       0.64      0.55      0.59       126
                   Lung Lesion       0.00      0.00      0.00         1
                         Edema       0.17      0.18      0.18        45
                 Consolidation       0.50      0.03      0.06        33
                     Pneumonia       0.00      0.00      0.00         8
                   Atelectasis       0.36      0.19      0.25        80
                  Pneumothorax       0.00      0.00      0.00         8
              Pleural Effusion       0.36      0.36      0.36        67
                 Pleural Other       0.00      0.00      0.00         1
                      Fracture       0.00      0.00      0.00         0
    
                     micro avg       0.39      0.23      0.29       546
                     macro avg       0.20      0.11      0.13       546
                  weighted avg       0.34      0.23      0.25       546
                   samples avg       0.26      0.16      0.17       546
    


## Benchmark Details


```python
pp = pprint.PrettyPrinter(indent=4)
if "benchmark" in data.keys():
    pp.pprint(data["benchmark"])
```

    {   'augmentation': None,
        'batch_size': 32,
        'benchmark_name': 'Chexpert_BCE_E3_B32_C0_N12_Uones_D256_DS9505_2LR1_LF5_SGD_Upsampled_1',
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
        'negative_weights': [   1.243930459022522,
                                1.1729000806808472,
                                2.0110280513763428,
                                1.107162356376648,
                                1.3530300855636597,
                                1.2297890186309814,
                                1.1215336322784424,
                                1.4089407920837402,
                                1.1127415895462036,
                                1.7678892612457275,
                                1.0979260206222534,
                                1.1456001996994019],
        'num_samples_test': 234,
        'num_samples_train': 283748,
        'num_samples_validation': 11596,
        'optimizer': 'SGD',
        'path_column': 'Path',
        'path_column_prefix': '',
        'positive_weights': [   5.099529266357422,
                                6.783685684204102,
                                1.9890923500061035,
                                10.331634521484375,
                                3.8326196670532227,
                                5.3518171310424805,
                                9.228177070617676,
                                3.4453415870666504,
                                9.86983871459961,
                                2.3022711277008057,
                                11.211791038513184,
                                7.868119716644287],
        'shuffle': True,
        'split_seed': 6122156,
        'u_enc': 'uones',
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
    Number train samples: 283748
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


![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_21_0.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_21_1.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_21_2.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_21_3.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_21_4.png)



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
      <td>55642</td>
      <td>19.61</td>
      <td>228106</td>
      <td>80.39</td>
    </tr>
    <tr>
      <th>Cardiomegaly</th>
      <td>41828</td>
      <td>14.74</td>
      <td>241920</td>
      <td>85.26</td>
    </tr>
    <tr>
      <th>Lung Opacity</th>
      <td>142652</td>
      <td>50.27</td>
      <td>141096</td>
      <td>49.73</td>
    </tr>
    <tr>
      <th>Lung Lesion</th>
      <td>27464</td>
      <td>9.68</td>
      <td>256284</td>
      <td>90.32</td>
    </tr>
    <tr>
      <th>Edema</th>
      <td>74035</td>
      <td>26.09</td>
      <td>209713</td>
      <td>73.91</td>
    </tr>
    <tr>
      <th>Consolidation</th>
      <td>53019</td>
      <td>18.69</td>
      <td>230729</td>
      <td>81.31</td>
    </tr>
    <tr>
      <th>Pneumonia</th>
      <td>30748</td>
      <td>10.84</td>
      <td>253000</td>
      <td>89.16</td>
    </tr>
    <tr>
      <th>Atelectasis</th>
      <td>82357</td>
      <td>29.02</td>
      <td>201391</td>
      <td>70.98</td>
    </tr>
    <tr>
      <th>Pneumothorax</th>
      <td>28749</td>
      <td>10.13</td>
      <td>254999</td>
      <td>89.87</td>
    </tr>
    <tr>
      <th>Pleural Effusion</th>
      <td>123247</td>
      <td>43.44</td>
      <td>160501</td>
      <td>56.56</td>
    </tr>
    <tr>
      <th>Pleural Other</th>
      <td>25308</td>
      <td>8.92</td>
      <td>258440</td>
      <td>91.08</td>
    </tr>
    <tr>
      <th>Fracture</th>
      <td>36063</td>
      <td>12.71</td>
      <td>247685</td>
      <td>87.29</td>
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
      <td>1960</td>
      <td>16.90</td>
      <td>9636</td>
      <td>83.10</td>
    </tr>
    <tr>
      <th>Lung Opacity</th>
      <td>5676</td>
      <td>48.95</td>
      <td>5920</td>
      <td>51.05</td>
    </tr>
    <tr>
      <th>Lung Lesion</th>
      <td>561</td>
      <td>4.84</td>
      <td>11035</td>
      <td>95.16</td>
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
      <td>2178</td>
      <td>18.78</td>
      <td>9418</td>
      <td>81.22</td>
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
      <td>1118</td>
      <td>9.64</td>
      <td>10478</td>
      <td>90.36</td>
    </tr>
    <tr>
      <th>Pleural Effusion</th>
      <td>5110</td>
      <td>44.07</td>
      <td>6486</td>
      <td>55.93</td>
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


![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_0.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_1.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_2.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_3.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_4.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_5.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_6.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_7.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_8.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_9.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_10.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_11.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_12.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_13.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_14.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_15.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_16.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_17.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_18.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_19.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_20.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_21.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_22.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_23.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_24.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_25.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_26.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_27.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_28.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_29.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_30.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_31.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_32.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_33.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_34.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_35.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_36.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_37.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_38.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_39.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_40.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_41.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_42.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_43.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_44.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_45.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_46.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_47.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_48.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_49.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_50.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_51.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_52.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_53.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_54.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_55.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_56.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_57.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_58.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_59.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_60.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_61.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_62.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_63.png)



![png](../uploads/1a955742-e3ff-11ea-bd3d-0242ac110005_26_64.png)



```python

```
