// Five-fold development averages from the three ensemble tables in each skin notebook.
export const benchmarks = {
  "D15": [
    {
      "name": "Classical Stacking",
      "family": "Stacking",
      "accuracy": 0.8318,
      "precision": 0.6705,
      "recall": 0.7005,
      "f1": 0.6829,
      "auc": 0.9582,
      "ap": 0.7413
    },
    {
      "name": "Two-level Stacking",
      "family": "Stacking",
      "accuracy": 0.8341,
      "precision": 0.6747,
      "recall": 0.6816,
      "f1": 0.6747,
      "auc": 0.9569,
      "ap": 0.7333
    },
    {
      "name": "Adaptive MoE Stacking",
      "family": "Stacking",
      "accuracy": 0.8303,
      "precision": 0.6847,
      "recall": 0.6698,
      "f1": 0.6738,
      "auc": 0.9601,
      "ap": 0.7246
    },
    {
      "name": "Multi-level Stacking",
      "family": "Stacking",
      "accuracy": 0.8304,
      "precision": 0.679,
      "recall": 0.6735,
      "f1": 0.6703,
      "auc": 0.9546,
      "ap": 0.7271
    },
    {
      "name": "Logistic Regression",
      "family": "Individual",
      "accuracy": 0.8219,
      "precision": 0.6628,
      "recall": 0.6798,
      "f1": 0.6686,
      "auc": 0.9574,
      "ap": 0.7174
    },
    {
      "name": "OvR Expert Stacking",
      "family": "Stacking",
      "accuracy": 0.8258,
      "precision": 0.6782,
      "recall": 0.6588,
      "f1": 0.6641,
      "auc": 0.9457,
      "ap": 0.7026
    },
    {
      "name": "Bagged ELM",
      "family": "Bagging",
      "accuracy": 0.8191,
      "precision": 0.7615,
      "recall": 0.5647,
      "f1": 0.6104,
      "auc": 0.9569,
      "ap": 0.7268
    },
    {
      "name": "LightGBM",
      "family": "Boosting",
      "accuracy": 0.7973,
      "precision": 0.6432,
      "recall": 0.5023,
      "f1": 0.54,
      "auc": 0.9443,
      "ap": 0.6153
    },
    {
      "name": "XGBoost",
      "family": "Boosting",
      "accuracy": 0.7907,
      "precision": 0.6466,
      "recall": 0.4777,
      "f1": 0.5228,
      "auc": 0.9393,
      "ap": 0.6029
    },
    {
      "name": "Classical Boosting",
      "family": "Boosting",
      "accuracy": 0.7799,
      "precision": 0.5831,
      "recall": 0.455,
      "f1": 0.4931,
      "auc": 0.9286,
      "ap": 0.5502
    },
    {
      "name": "LogitBoost",
      "family": "Boosting",
      "accuracy": 0.7765,
      "precision": 0.5911,
      "recall": 0.447,
      "f1": 0.4856,
      "auc": 0.9232,
      "ap": 0.5292
    },
    {
      "name": "RUSBoost",
      "family": "Boosting",
      "accuracy": 0.7442,
      "precision": 0.5892,
      "recall": 0.4289,
      "f1": 0.4602,
      "auc": 0.8847,
      "ap": 0.4868
    },
    {
      "name": "Classical Bagging",
      "family": "Bagging",
      "accuracy": 0.7704,
      "precision": 0.603,
      "recall": 0.4107,
      "f1": 0.4455,
      "auc": 0.889,
      "ap": 0.5081
    },
    {
      "name": "Rotation Forest",
      "family": "Bagging",
      "accuracy": 0.7887,
      "precision": 0.6225,
      "recall": 0.4067,
      "f1": 0.4451,
      "auc": 0.9252,
      "ap": 0.6003
    },
    {
      "name": "Random Forest",
      "family": "Bagging",
      "accuracy": 0.7768,
      "precision": 0.5807,
      "recall": 0.3934,
      "f1": 0.4318,
      "auc": 0.9086,
      "ap": 0.5315
    },
    {
      "name": "AdaBoost",
      "family": "Boosting",
      "accuracy": 0.7358,
      "precision": 0.5351,
      "recall": 0.4008,
      "f1": 0.4268,
      "auc": 0.8724,
      "ap": 0.4286
    },
    {
      "name": "Random Subspace",
      "family": "Bagging",
      "accuracy": 0.7764,
      "precision": 0.5832,
      "recall": 0.3808,
      "f1": 0.42,
      "auc": 0.9072,
      "ap": 0.5385
    },
    {
      "name": "CatBoost",
      "family": "Boosting",
      "accuracy": 0.7731,
      "precision": 0.5435,
      "recall": 0.3854,
      "f1": 0.4115,
      "auc": 0.9237,
      "ap": 0.542
    },
    {
      "name": "NGBoost",
      "family": "Boosting",
      "accuracy": 0.7295,
      "precision": 0.4645,
      "recall": 0.3393,
      "f1": 0.3687,
      "auc": 0.8825,
      "ap": 0.4425
    },
    {
      "name": "Extra Trees",
      "family": "Bagging",
      "accuracy": 0.7578,
      "precision": 0.4767,
      "recall": 0.3173,
      "f1": 0.3458,
      "auc": 0.9104,
      "ap": 0.5226
    },
    {
      "name": "Dagging",
      "family": "Bagging",
      "accuracy": 0.7198,
      "precision": 0.4023,
      "recall": 0.3386,
      "f1": 0.3458,
      "auc": 0.7543,
      "ap": 0.3024
    },
    {
      "name": "Decision Tree",
      "family": "Individual",
      "accuracy": 0.6663,
      "precision": 0.341,
      "recall": 0.341,
      "f1": 0.3396,
      "auc": 0.6308,
      "ap": 0.2157
    }
  ],
  "D16": [
    {
      "name": "Two-level Stacking",
      "family": "Stacking",
      "accuracy": 0.9863,
      "precision": 0.9877,
      "recall": 0.9838,
      "f1": 0.9845,
      "auc": 0.9998,
      "ap": 0.9992
    },
    {
      "name": "Extra Trees",
      "family": "Bagging",
      "accuracy": 0.9829,
      "precision": 0.984,
      "recall": 0.9813,
      "f1": 0.9818,
      "auc": 0.9999,
      "ap": 0.9992
    },
    {
      "name": "OvR Expert Stacking",
      "family": "Stacking",
      "accuracy": 0.9828,
      "precision": 0.9836,
      "recall": 0.9807,
      "f1": 0.9807,
      "auc": 0.9996,
      "ap": 0.9978
    },
    {
      "name": "Multi-level Stacking",
      "family": "Stacking",
      "accuracy": 0.9829,
      "precision": 0.9847,
      "recall": 0.9796,
      "f1": 0.9807,
      "auc": 0.9995,
      "ap": 0.9979
    },
    {
      "name": "Classical Stacking",
      "family": "Stacking",
      "accuracy": 0.9829,
      "precision": 0.9847,
      "recall": 0.9796,
      "f1": 0.9807,
      "auc": 0.9998,
      "ap": 0.9992
    },
    {
      "name": "Bagged ELM",
      "family": "Bagging",
      "accuracy": 0.9794,
      "precision": 0.9794,
      "recall": 0.978,
      "f1": 0.9771,
      "auc": 0.9995,
      "ap": 0.9971
    },
    {
      "name": "Logistic Regression",
      "family": "Individual",
      "accuracy": 0.9794,
      "precision": 0.9805,
      "recall": 0.9765,
      "f1": 0.9769,
      "auc": 0.9995,
      "ap": 0.9972
    },
    {
      "name": "Adaptive MoE Stacking",
      "family": "Stacking",
      "accuracy": 0.9794,
      "precision": 0.9805,
      "recall": 0.9765,
      "f1": 0.9769,
      "auc": 0.9995,
      "ap": 0.9976
    },
    {
      "name": "CatBoost",
      "family": "Boosting",
      "accuracy": 0.976,
      "precision": 0.9791,
      "recall": 0.9707,
      "f1": 0.9725,
      "auc": 0.9992,
      "ap": 0.9959
    },
    {
      "name": "Rotation Forest",
      "family": "Bagging",
      "accuracy": 0.9727,
      "precision": 0.9789,
      "recall": 0.963,
      "f1": 0.9678,
      "auc": 0.9983,
      "ap": 0.9917
    },
    {
      "name": "Random Forest",
      "family": "Bagging",
      "accuracy": 0.9726,
      "precision": 0.9766,
      "recall": 0.9619,
      "f1": 0.9664,
      "auc": 0.9995,
      "ap": 0.9975
    },
    {
      "name": "Random Subspace",
      "family": "Bagging",
      "accuracy": 0.9693,
      "precision": 0.9748,
      "recall": 0.9596,
      "f1": 0.9638,
      "auc": 0.9992,
      "ap": 0.9963
    },
    {
      "name": "Classical Bagging",
      "family": "Bagging",
      "accuracy": 0.9727,
      "precision": 0.9798,
      "recall": 0.9556,
      "f1": 0.9638,
      "auc": 0.9958,
      "ap": 0.9887
    },
    {
      "name": "LogitBoost",
      "family": "Boosting",
      "accuracy": 0.9691,
      "precision": 0.9747,
      "recall": 0.959,
      "f1": 0.9636,
      "auc": 0.9948,
      "ap": 0.9821
    },
    {
      "name": "Classical Boosting",
      "family": "Boosting",
      "accuracy": 0.9691,
      "precision": 0.9728,
      "recall": 0.9595,
      "f1": 0.9628,
      "auc": 0.9957,
      "ap": 0.9834
    },
    {
      "name": "RUSBoost",
      "family": "Boosting",
      "accuracy": 0.9658,
      "precision": 0.9692,
      "recall": 0.9564,
      "f1": 0.9589,
      "auc": 0.998,
      "ap": 0.9908
    },
    {
      "name": "XGBoost",
      "family": "Boosting",
      "accuracy": 0.9656,
      "precision": 0.9707,
      "recall": 0.9478,
      "f1": 0.9539,
      "auc": 0.9977,
      "ap": 0.9875
    },
    {
      "name": "LightGBM",
      "family": "Boosting",
      "accuracy": 0.9553,
      "precision": 0.9602,
      "recall": 0.93,
      "f1": 0.9387,
      "auc": 0.9977,
      "ap": 0.9899
    },
    {
      "name": "NGBoost",
      "family": "Boosting",
      "accuracy": 0.9418,
      "precision": 0.9475,
      "recall": 0.9317,
      "f1": 0.935,
      "auc": 0.9935,
      "ap": 0.9736
    },
    {
      "name": "Decision Tree",
      "family": "Individual",
      "accuracy": 0.9486,
      "precision": 0.9515,
      "recall": 0.9256,
      "f1": 0.9287,
      "auc": 0.9574,
      "ap": 0.888
    },
    {
      "name": "Dagging",
      "family": "Bagging",
      "accuracy": 0.9486,
      "precision": 0.9606,
      "recall": 0.9071,
      "f1": 0.9194,
      "auc": 0.996,
      "ap": 0.9821
    },
    {
      "name": "AdaBoost",
      "family": "Boosting",
      "accuracy": 0.5857,
      "precision": 0.4347,
      "recall": 0.5125,
      "f1": 0.422,
      "auc": 0.9258,
      "ap": 0.7684
    }
  ]
};
