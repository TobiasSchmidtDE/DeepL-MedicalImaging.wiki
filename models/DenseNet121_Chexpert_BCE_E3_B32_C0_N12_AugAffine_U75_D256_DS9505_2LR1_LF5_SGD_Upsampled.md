# DenseNet121_Chexpert_BCE_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_2LR1_LF5_SGD_Upsampled
Version: 1

Trained DenseNet121 architecture using the 'Chexpert_BCE_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_2LR1_LF5_SGD_Upsampled' benchmark. The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
The training was done for 3 epochs using the SGD optimizer and custom_binary_crossentropy loss.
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

    Trained DenseNet121 architecture using the 'Chexpert_BCE_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_2LR1_LF5_SGD_Upsampled' benchmark.
    
     The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
    
    
    The training was done for 3 epochs using the SGD optimizer and custom_binary_crossentropy loss.
    
    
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


![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_8_0.png)



```python
if "lr" in history.keys():
    plot_epoch_metric("lr", "Learning Rate", "Learning Rate")
```


![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_9_0.png)


## Validation Scores


```python
for name, scores in history.items():
    if "val_" in name:
        print('Valid {}: '.format(name.replace("val_", "")), scores[-1])
```

    Valid loss:  0.30341967940330505
    Valid auc:  0.7878052592277527
    Valid precision:  0.6558130979537964
    Valid recall:  0.46425315737724304
    Valid f2_score:  0.4930570721626282
    Valid binary_accuracy:  0.8709683418273926
    Valid accuracy_enlarged_cardiomediastinum:  0.9502410292625427
    Valid accuracy_cardiomegaly:  0.8882001638412476
    Valid accuracy_lung_opacity:  0.6765667796134949
    Valid accuracy_lung_lesion:  0.9582472443580627
    Valid accuracy_edema:  0.7978363633155823
    Valid accuracy_consolidation:  0.9384469985961914
    Valid accuracy_pneumonia:  0.8960055112838745
    Valid accuracy_atelectasis:  0.7125803232192993
    Valid accuracy_pneumothorax:  0.9236685037612915
    Valid accuracy_pleural_effusion:  0.7940771579742432
    Valid accuracy_pleural_other:  0.9677456021308899
    Valid accuracy_fracture:  0.9489497542381287
    Valid auc_enlarged_cardiomediastinum:  0.6643306016921997
    Valid auc_cardiomegaly:  0.8695470690727234
    Valid auc_lung_opacity:  0.7463222742080688
    Valid auc_lung_lesion:  0.7799401879310608
    Valid auc_edema:  0.8566822409629822
    Valid auc_consolidation:  0.7548906803131104
    Valid auc_pneumonia:  0.740843653678894
    Valid auc_atelectasis:  0.720644474029541
    Valid auc_pneumothorax:  0.850638210773468
    Valid auc_pleural_effusion:  0.8745884895324707
    Valid auc_pleural_other:  0.7917607426643372
    Valid auc_fracture:  0.8034748435020447
    Valid precision_enlarged_cardiomediastinum:  0.31147539615631104
    Valid precision_cardiomegaly:  0.6495506763458252
    Valid precision_lung_opacity:  0.6684242486953735
    Valid precision_lung_lesion:  0.4933333396911621
    Valid precision_edema:  0.638174295425415
    Valid precision_consolidation:  0.25
    Valid precision_pneumonia:  0.5660377144813538
    Valid precision_atelectasis:  0.5462735295295715
    Valid precision_pneumothorax:  0.7727272510528564
    Valid precision_pleural_effusion:  0.7106730341911316
    Valid precision_pleural_other:  0.21568627655506134
    Valid precision_fracture:  0.3903345763683319
    Valid recall_enlarged_cardiomediastinum:  0.03423423320055008
    Valid recall_cardiomegaly:  0.3307189643383026
    Valid recall_lung_opacity:  0.6089044809341431
    Valid recall_lung_lesion:  0.0764462798833847
    Valid recall_edema:  0.6898923516273499
    Valid recall_consolidation:  0.001402524532750249
    Valid recall_pneumonia:  0.02469135820865631
    Valid recall_atelectasis:  0.1936139315366745
    Valid recall_pneumothorax:  0.13863404095172882
    Valid recall_pleural_effusion:  0.7917036414146423
    Valid recall_pleural_other:  0.06984127312898636
    Valid recall_fracture:  0.19662921130657196
    Valid f2_score_enlarged_cardiomediastinum:  0.041648395359516144
    Valid f2_score_cardiomegaly:  0.3667198121547699
    Valid f2_score_lung_opacity:  0.6199451088905334
    Valid f2_score_lung_lesion:  0.0919940322637558
    Valid f2_score_edema:  0.6788888573646545
    Valid f2_score_consolidation:  0.0017507002921774983
    Valid f2_score_pneumonia:  0.03053124248981476
    Valid f2_score_atelectasis:  0.22231848537921906
    Valid f2_score_pneumothorax:  0.16585364937782288
    Valid f2_score_pleural_effusion:  0.7740522027015686
    Valid f2_score_pleural_other:  0.08076358586549759
    Valid f2_score_fracture:  0.21829523146152496


## Test Scores


```python
if 'test' in data.keys() and data['test']:
    for score_name, score in data["test"].items():
        print('Test {}: '.format(score_name), score)

```

    Test loss:  0.39517930150032043
    Test auc:  0.7553796768188477
    Test precision:  0.7682926654815674
    Test recall:  0.3461538553237915
    Test f2_score:  0.3888888955116272
    Test binary_accuracy:  0.8525640964508057
    Test accuracy_enlarged_cardiomediastinum:  0.5384615659713745
    Test accuracy_cardiomegaly:  0.7264957427978516
    Test accuracy_lung_opacity:  0.7564102411270142
    Test accuracy_lung_lesion:  0.9914529919624329
    Test accuracy_edema:  0.8760683536529541
    Test accuracy_consolidation:  0.8589743375778198
    Test accuracy_pneumonia:  0.9658119678497314
    Test accuracy_atelectasis:  0.7307692170143127
    Test accuracy_pneumothorax:  0.9658119678497314
    Test accuracy_pleural_effusion:  0.8717948794364929
    Test accuracy_pleural_other:  0.9786324501037598
    Test accuracy_fracture:  0.9700854420661926
    Test auc_enlarged_cardiomediastinum:  0.5437063574790955
    Test auc_cardiomegaly:  0.7818921804428101
    Test auc_lung_opacity:  0.9099794030189514
    Test auc_lung_lesion:  0.6566523313522339
    Test auc_edema:  0.9078189134597778
    Test auc_consolidation:  0.9481381177902222
    Test auc_pneumonia:  0.8105641603469849
    Test auc_atelectasis:  0.8440746665000916
    Test auc_pneumothorax:  0.7840155363082886
    Test auc_pleural_effusion:  0.929216206073761
    Test auc_pleural_other:  0.9484978318214417
    Test auc_fracture:  0.0
    Test precision_enlarged_cardiomediastinum:  1.0
    Test precision_cardiomegaly:  0.8333333134651184
    Test precision_lung_opacity:  0.948051929473877
    Test precision_lung_lesion:  0.0
    Test precision_edema:  0.6379310488700867
    Test precision_consolidation:  0.0
    Test precision_pneumonia:  0.0
    Test precision_atelectasis:  0.7931034564971924
    Test precision_pneumothorax:  0.5
    Test precision_pleural_effusion:  0.8032786846160889
    Test precision_pleural_other:  0.0
    Test precision_fracture:  0.0
    Test recall_enlarged_cardiomediastinum:  0.00917431153357029
    Test recall_cardiomegaly:  0.07352941483259201
    Test recall_lung_opacity:  0.579365074634552
    Test recall_lung_lesion:  0.0
    Test recall_edema:  0.8222222328186035
    Test recall_consolidation:  0.0
    Test recall_pneumonia:  0.0
    Test recall_atelectasis:  0.2874999940395355
    Test recall_pneumothorax:  0.125
    Test recall_pleural_effusion:  0.7313432693481445
    Test recall_pleural_other:  0.0
    Test recall_fracture:  0.0
    Test f2_score_enlarged_cardiomediastinum:  0.011441647075116634
    Test f2_score_cardiomegaly:  0.08992806077003479
    Test f2_score_lung_opacity:  0.6282271146774292
    Test f2_score_lung_lesion:  0.0
    Test f2_score_edema:  0.7773109674453735
    Test f2_score_consolidation:  0.0
    Test f2_score_pneumonia:  0.0
    Test f2_score_atelectasis:  0.32951292395591736
    Test f2_score_pneumothorax:  0.14705882966518402
    Test f2_score_pleural_effusion:  0.7446808218955994
    Test f2_score_pleural_other:  0.0
    Test f2_score_fracture:  0.0


## Classification Report


```python
if 'classification_report' in data.keys() and data['classification_report']:
    print(data['classification_report'])
```

                                precision    recall  f1-score   support
    
    Enlarged Cardiomediastinum       1.00      0.01      0.02       109
                  Cardiomegaly       0.33      0.03      0.05        68
                  Lung Opacity       0.61      0.37      0.46       126
                   Lung Lesion       0.00      0.00      0.00         1
                         Edema       0.26      0.33      0.29        45
                 Consolidation       0.00      0.00      0.00        33
                     Pneumonia       0.00      0.00      0.00         8
                   Atelectasis       0.38      0.14      0.20        80
                  Pneumothorax       0.00      0.00      0.00         8
              Pleural Effusion       0.28      0.25      0.27        67
                 Pleural Other       0.00      0.00      0.00         1
                      Fracture       0.00      0.00      0.00         0
    
                     micro avg       0.38      0.17      0.23       546
                     macro avg       0.24      0.09      0.11       546
                  weighted avg       0.49      0.17      0.20       546
                   samples avg       0.18      0.11      0.13       546
    


## Benchmark Details


```python
pp = pprint.PrettyPrinter(indent=4)
if "benchmark" in data.keys():
    pp.pprint(data["benchmark"])
```

    {   'augmentation': 'affine',
        'batch_size': 32,
        'benchmark_name': 'Chexpert_BCE_E3_B32_C0_N12_AugAffine_U75_D256_DS9505_2LR1_LF5_SGD_Upsampled',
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


![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_21_0.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_21_1.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_21_2.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_21_3.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_21_4.png)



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


![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_0.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_1.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_2.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_3.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_4.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_5.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_6.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_7.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_8.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_9.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_10.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_11.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_12.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_13.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_14.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_15.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_16.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_17.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_18.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_19.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_20.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_21.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_22.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_23.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_24.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_25.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_26.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_27.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_28.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_29.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_30.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_31.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_32.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_33.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_34.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_35.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_36.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_37.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_38.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_39.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_40.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_41.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_42.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_43.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_44.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_45.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_46.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_47.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_48.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_49.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_50.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_51.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_52.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_53.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_54.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_55.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_56.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_57.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_58.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_59.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_60.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_61.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_62.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_63.png)



![png](../uploads/ac1da21e-e47c-11ea-ad88-0242ac110005_26_64.png)



```python

```
