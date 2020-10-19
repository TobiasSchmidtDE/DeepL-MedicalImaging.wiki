# DenseNet121_Chexpert_BCE_E3_B32_C0_N12_Uones_D256_DS9505_2LR1_LF5_SGD_1
Version: 1

Trained DenseNet121 architecture using the 'Chexpert_BCE_E3_B32_C0_N12_Uones_D256_DS9505_2LR1_LF5_SGD_1' benchmark. The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
The training was done for 3 epochs using the SGD optimizer and custom_binary_crossentropy loss.
A total of 12 labels/pathologies were included in the training and encoded using the 'uones' method.
The traing set included 211818 number of sample, the validation set 11596, and the test set 234. 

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

    Trained DenseNet121 architecture using the 'Chexpert_BCE_E3_B32_C0_N12_Uones_D256_DS9505_2LR1_LF5_SGD_1' benchmark.
    
     The benchmark was initialized for the chexpert_full dataset with batch size of 32, shuffle set to True and images rescaled to dimension (256, 256).
    
    
    The training was done for 3 epochs using the SGD optimizer and custom_binary_crossentropy loss.
    
    
    A total of 12 labels/pathologies were included in the training and encoded using the 'uones' method.
    
    
    The traing set included 211818 number of sample, the validation set 11596, and the test set 234.
    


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


![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_8_0.png)



```python
if "lr" in history.keys():
    plot_epoch_metric("lr", "Learning Rate", "Learning Rate")
```


![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_9_0.png)


## Validation Scores


```python
for name, scores in history.items():
    if "val_" in name:
        print('Valid {}: '.format(name.replace("val_", "")), scores[-1])
```

    Valid loss:  0.340440958738327
    Valid auc:  0.7748368382453918
    Valid precision:  0.6798029541969299
    Valid recall:  0.4398694932460785
    Valid f2_score:  0.473277747631073
    Valid binary_accuracy:  0.8529526591300964
    Valid accuracy_enlarged_cardiomediastinum:  0.8955463767051697
    Valid accuracy_cardiomegaly:  0.8618571758270264
    Valid accuracy_lung_opacity:  0.6743285059928894
    Valid accuracy_lung_lesion:  0.9521636366844177
    Valid accuracy_edema:  0.7960284948348999
    Valid accuracy_consolidation:  0.8118399381637573
    Valid accuracy_pneumonia:  0.8955176472663879
    Valid accuracy_atelectasis:  0.7125516533851624
    Valid accuracy_pneumothorax:  0.9148874878883362
    Valid accuracy_pleural_effusion:  0.7935606241226196
    Valid accuracy_pleural_other:  0.9727961421012878
    Valid accuracy_fracture:  0.9542297720909119
    Valid auc_enlarged_cardiomediastinum:  0.6336722373962402
    Valid auc_cardiomegaly:  0.8517513871192932
    Valid auc_lung_opacity:  0.7438734769821167
    Valid auc_lung_lesion:  0.7756176590919495
    Valid auc_edema:  0.8565078377723694
    Valid auc_consolidation:  0.707160472869873
    Valid auc_pneumonia:  0.744339108467102
    Valid auc_atelectasis:  0.7209820747375488
    Valid auc_pneumothorax:  0.8231915235519409
    Valid auc_pleural_effusion:  0.8739668130874634
    Valid auc_pleural_other:  0.7856981158256531
    Valid auc_fracture:  0.781281590461731
    Valid precision_enlarged_cardiomediastinum:  0.52173912525177
    Valid precision_cardiomegaly:  0.7163636088371277
    Valid precision_lung_opacity:  0.6711023449897766
    Valid precision_lung_lesion:  0.5443037748336792
    Valid precision_edema:  0.6955999732017517
    Valid precision_consolidation:  0.4794520437717438
    Valid precision_pneumonia:  0.5100671052932739
    Valid precision_atelectasis:  0.5313382148742676
    Valid precision_pneumothorax:  0.6242884397506714
    Valid precision_pleural_effusion:  0.7409969568252563
    Valid precision_pleural_other:  0.3333333432674408
    Valid precision_fracture:  0.5588235259056091
    Valid recall_enlarged_cardiomediastinum:  0.009909166023135185
    Valid recall_cardiomegaly:  0.3015305995941162
    Valid recall_lung_opacity:  0.6575052738189697
    Valid recall_lung_lesion:  0.07664883881807327
    Valid recall_edema:  0.5200358629226685
    Valid recall_consolidation:  0.032139576971530914
    Valid recall_pneumonia:  0.06255143880844116
    Valid recall_atelectasis:  0.2731494903564453
    Valid recall_pneumothorax:  0.2942754924297333
    Valid recall_pleural_effusion:  0.8174168467521667
    Valid recall_pleural_other:  0.0031746032182127237
    Valid recall_fracture:  0.03558052331209183
    Valid f2_score_enlarged_cardiomediastinum:  0.012327922508120537
    Valid f2_score_cardiomegaly:  0.3410271108150482
    Valid f2_score_lung_opacity:  0.6601804494857788
    Valid f2_score_lung_lesion:  0.09255272150039673
    Valid f2_score_edema:  0.547681987285614
    Valid f2_score_consolidation:  0.039512306451797485
    Valid f2_score_pneumonia:  0.07586344331502914
    Valid f2_score_atelectasis:  0.30255287885665894
    Valid f2_score_pneumothorax:  0.32906579971313477
    Valid f2_score_pleural_effusion:  0.8008973598480225
    Valid f2_score_pleural_other:  0.003958827815949917
    Valid f2_score_fracture:  0.04377879947423935


## Test Scores


```python
if 'test' in data.keys() and data['test']:
    for score_name, score in data["test"].items():
        print('Test {}: '.format(score_name), score)

```

    Test loss:  0.35937491059303284
    Test auc:  0.7134113907814026
    Test precision:  0.799227774143219
    Test recall:  0.3791208863258362
    Test f2_score:  0.42365944385528564
    Test binary_accuracy:  0.8607547879219055
    Test accuracy_enlarged_cardiomediastinum:  0.5384615659713745
    Test accuracy_cardiomegaly:  0.752136766910553
    Test accuracy_lung_opacity:  0.7863247990608215
    Test accuracy_lung_lesion:  0.995726466178894
    Test accuracy_edema:  0.9017093777656555
    Test accuracy_consolidation:  0.8632478713989258
    Test accuracy_pneumonia:  0.9658119678497314
    Test accuracy_atelectasis:  0.7094017267227173
    Test accuracy_pneumothorax:  0.9487179517745972
    Test accuracy_pleural_effusion:  0.8717948794364929
    Test accuracy_pleural_other:  0.995726466178894
    Test accuracy_fracture:  1.0
    Test auc_enlarged_cardiomediastinum:  0.5227155685424805
    Test auc_cardiomegaly:  0.7835754752159119
    Test auc_lung_opacity:  0.8950249552726746
    Test auc_lung_lesion:  0.33047211170196533
    Test auc_edema:  0.9338625073432922
    Test auc_consolidation:  0.9012513160705566
    Test auc_pneumonia:  0.7707411050796509
    Test auc_atelectasis:  0.8273133039474487
    Test auc_pneumothorax:  0.8393251895904541
    Test auc_pleural_effusion:  0.9133077263832092
    Test auc_pleural_other:  0.8433476686477661
    Test auc_fracture:  0.0
    Test precision_enlarged_cardiomediastinum:  1.0
    Test precision_cardiomegaly:  1.0
    Test precision_lung_opacity:  0.9222221970558167
    Test precision_lung_lesion:  0.0
    Test precision_edema:  0.7894737124443054
    Test precision_consolidation:  0.6666666865348816
    Test precision_pneumonia:  0.5
    Test precision_atelectasis:  0.6875
    Test precision_pneumothorax:  0.30000001192092896
    Test precision_pleural_effusion:  0.7534246444702148
    Test precision_pleural_other:  0.0
    Test precision_fracture:  0.0
    Test recall_enlarged_cardiomediastinum:  0.00917431153357029
    Test recall_cardiomegaly:  0.14705882966518402
    Test recall_lung_opacity:  0.658730149269104
    Test recall_lung_lesion:  0.0
    Test recall_edema:  0.6666666865348816
    Test recall_consolidation:  0.06060606241226196
    Test recall_pneumonia:  0.125
    Test recall_atelectasis:  0.2750000059604645
    Test recall_pneumothorax:  0.375
    Test recall_pleural_effusion:  0.8208954930305481
    Test recall_pleural_other:  0.0
    Test recall_fracture:  0.0
    Test f2_score_enlarged_cardiomediastinum:  0.011441647075116634
    Test f2_score_cardiomegaly:  0.1773049682378769
    Test f2_score_lung_opacity:  0.6986531615257263
    Test f2_score_lung_lesion:  0.0
    Test f2_score_edema:  0.6880733966827393
    Test f2_score_consolidation:  0.07407408207654953
    Test f2_score_pneumonia:  0.14705882966518402
    Test f2_score_atelectasis:  0.3125
    Test f2_score_pneumothorax:  0.3571428656578064
    Test f2_score_pleural_effusion:  0.8064515590667725
    Test f2_score_pleural_other:  0.0
    Test f2_score_fracture:  0.0


## Classification Report


```python
if 'classification_report' in data.keys() and data['classification_report']:
    print(data['classification_report'])
```

                                precision    recall  f1-score   support
    
    Enlarged Cardiomediastinum       1.00      0.01      0.02       109
                  Cardiomegaly       0.50      0.07      0.13        68
                  Lung Opacity       0.54      0.39      0.45       126
                   Lung Lesion       0.00      0.00      0.00         1
                         Edema       0.29      0.24      0.27        45
                 Consolidation       0.33      0.03      0.06        33
                     Pneumonia       0.00      0.00      0.00         8
                   Atelectasis       0.28      0.11      0.16        80
                  Pneumothorax       0.00      0.00      0.00         8
              Pleural Effusion       0.30      0.33      0.31        67
                 Pleural Other       0.00      0.00      0.00         1
                      Fracture       0.00      0.00      0.00         0
    
                     micro avg       0.38      0.18      0.24       546
                     macro avg       0.27      0.10      0.12       546
                  weighted avg       0.51      0.18      0.21       546
                   samples avg       0.21      0.12      0.14       546
    


## Benchmark Details


```python
pp = pprint.PrettyPrinter(indent=4)
if "benchmark" in data.keys():
    pp.pprint(data["benchmark"])
```

    {   'augmentation': None,
        'batch_size': 32,
        'benchmark_name': 'Chexpert_BCE_E3_B32_C0_N12_Uones_D256_DS9505_2LR1_LF5_SGD_1',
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
        'learning_rate': 0.0500000007,
        'loss': 'custom_binary_crossentropy',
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
        'negative_weights': [   1.1158417463302612,
                                1.1853870153427124,
                                1.9923622608184814,
                                1.0501375198364258,
                                1.4127604961395264,
                                1.2352992296218872,
                                1.1253505945205688,
                                1.429772973060608,
                                1.1128226518630981,
                                1.778294563293457,
                                1.0284574031829834,
                                1.0451374053955078],
        'num_samples_test': 234,
        'num_samples_train': 211818,
        'num_samples_validation': 11596,
        'optimizer': 'SGD',
        'path_column': 'Path',
        'path_column_prefix': '',
        'positive_weights': [   9.632469177246094,
                                6.394119739532471,
                                2.0076963901519775,
                                20.945119857788086,
                                3.422712802886963,
                                5.24990701675415,
                                8.977621078491211,
                                3.326810121536255,
                                9.863469123840332,
                                2.284860610961914,
                                36.1402473449707,
                                23.154569625854492],
        'shuffle': True,
        'split_seed': 6122156,
        'u_enc': 'uones',
        'unc_value': -1,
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
    Number train samples: 211818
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


![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_21_0.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_21_1.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_21_2.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_21_3.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_21_4.png)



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
      <td>21990</td>
      <td>10.38</td>
      <td>189828</td>
      <td>89.62</td>
    </tr>
    <tr>
      <th>Cardiomegaly</th>
      <td>33127</td>
      <td>15.64</td>
      <td>178691</td>
      <td>84.36</td>
    </tr>
    <tr>
      <th>Lung Opacity</th>
      <td>105503</td>
      <td>49.81</td>
      <td>106315</td>
      <td>50.19</td>
    </tr>
    <tr>
      <th>Lung Lesion</th>
      <td>10113</td>
      <td>4.77</td>
      <td>201705</td>
      <td>95.23</td>
    </tr>
    <tr>
      <th>Edema</th>
      <td>61886</td>
      <td>29.22</td>
      <td>149932</td>
      <td>70.78</td>
    </tr>
    <tr>
      <th>Consolidation</th>
      <td>40347</td>
      <td>19.05</td>
      <td>171471</td>
      <td>80.95</td>
    </tr>
    <tr>
      <th>Pneumonia</th>
      <td>23594</td>
      <td>11.14</td>
      <td>188224</td>
      <td>88.86</td>
    </tr>
    <tr>
      <th>Atelectasis</th>
      <td>63670</td>
      <td>30.06</td>
      <td>148148</td>
      <td>69.94</td>
    </tr>
    <tr>
      <th>Pneumothorax</th>
      <td>21475</td>
      <td>10.14</td>
      <td>190343</td>
      <td>89.86</td>
    </tr>
    <tr>
      <th>Pleural Effusion</th>
      <td>92705</td>
      <td>43.77</td>
      <td>119113</td>
      <td>56.23</td>
    </tr>
    <tr>
      <th>Pleural Other</th>
      <td>5861</td>
      <td>2.77</td>
      <td>205957</td>
      <td>97.23</td>
    </tr>
    <tr>
      <th>Fracture</th>
      <td>9148</td>
      <td>4.32</td>
      <td>202670</td>
      <td>95.68</td>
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


![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_0.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_1.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_2.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_3.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_4.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_5.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_6.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_7.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_8.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_9.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_10.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_11.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_12.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_13.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_14.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_15.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_16.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_17.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_18.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_19.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_20.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_21.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_22.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_23.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_24.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_25.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_26.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_27.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_28.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_29.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_30.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_31.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_32.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_33.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_34.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_35.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_36.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_37.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_38.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_39.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_40.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_41.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_42.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_43.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_44.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_45.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_46.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_47.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_48.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_49.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_50.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_51.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_52.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_53.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_54.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_55.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_56.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_57.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_58.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_59.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_60.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_61.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_62.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_63.png)



![png](../uploads/c2a1ebe2-e3ca-11ea-b11d-0242ac110005_26_64.png)



```python

```
