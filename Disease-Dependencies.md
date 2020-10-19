**Motivation: There is strong clinical evidence that labels exhibit dependencies.** <br>

In [ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases](https://arxiv.org/abs/1705.02315) it is shown that in their attempt to build a hospital-scale x-ray database they find this assumption to be true. <br>

![Co-occurence of labels](uploads/184f2fdac9919d4f4bf04085b332ee58/Capture.PNG)

In [Learning to diagnose from scratch by exploiting dependencies among labels](https://arxiv.org/abs/1710.10501) the problem of multi-class learning with dependencies is treated as a sequence prediction with fixed length, hence they use LSTMs. The formulation of their LSTM is similar to those used in image and video captioning. See [Architecture Implementations](Architecture-Implementations) for more information. <br>