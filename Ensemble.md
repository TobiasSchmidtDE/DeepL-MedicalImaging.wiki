The paper 'Interpreting chest X-rays via CNNs that exploit hierarchical disease dependencies and uncertainty labels' as well as the CheXpert dataset paper use ensembles to achieve the best performance on the CheXpert dataset. We employ three different types of ensembles for our project: <br/>

### Simple Average Ensemble
For this ensemble we train the following architectures for 5 epochs:<br/>
DenseNet121, InceptionResNetV2, Xception, DenseNet169<br/>
We use those models to get predictions on the same test generator and simply average the probabilities to get the final prediction. 

### Weighted Average Ensemble
Similar to the simple average ensemble, the weighted average ensemble also averages the predictions of the ensemble members. The difference is that in this case, the members have individual weights to influence their contribution: <br/> 
![image](uploads/99291bb1b1bacd70297d9cdc096a40f6/image.png)

### Ensembling with Meta Learner
Lastly we try a more sophisticated approach to ensembling: using a meta learner. Here, a learner is trained to optimally combine the predictions of the individual ensemble models: <br/>
![image](uploads/5b51b43d6434cedf52ff8075195390e3/image.png)