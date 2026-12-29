import { NotebookBenchmark } from '../module/notebook-benchmark';
import { ModuleTabs, Tab } from '../module/module-tabs';
import { benchmarks } from './benchmarks';
import {
  Component,
  input,
  signal,
  computed
} from '@angular/core';

import { DecimalPipe } from '@angular/common';

type DatasetId = 'D15' | 'D16';

type Metric =
  | 'accuracy'
  | 'precision'
  | 'recall'
  | 'f1'
  | 'auc'
  | 'ap';

interface ModelResult {
  name: string;
  family: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  auc: number;
  ap: number;
  deployed: boolean;
}

interface FeatureImportance {
  name: string;
  importance: number;
}

interface DatasetResearch {
  name: string;
  description: string;
  trainingSize: number;
  testSize: number;
  classes: number;
  bestCV: string;
  deployedModel: string;
  methodology: string[];
  findings: string[];
  limitations: string[];
  xaiDescription: string;
  results: ModelResult[];
  importance: FeatureImportance[];
}

@Component({
  selector: 'app-research',
  standalone: true,
  imports: [DecimalPipe, ModuleTabs, NotebookBenchmark],
  templateUrl: './research.html',
  styleUrl: './research.css'
})
export class Research {

  selectedDataset = input.required<DatasetId>();
  tab = signal<Tab>('predict');
  benchmarks = benchmarks;

  selectedMetric = signal<Metric>('f1');

  metrics: { key: Metric; label: string }[] = [
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'f1', label: 'Macro F1' },
    { key: 'auc', label: 'ROC-AUC' },
    { key: 'ap', label: 'AUPRC (AP)' }
  ];

  datasets: Record<DatasetId, DatasetResearch> = {

    D15: {

      name: 'HAM10000',

      description:
        'Image-based classification of seven skin lesion categories.',

      trainingSize: 8027,
      testSize: 1986,
      classes: 7,

      bestCV: 'Optimized Bagged ELM · adjusted decision (69.09% pooled macro F1)',

      deployedModel: 'Optimized Bagged ELM',

      results: [
        {
          name: 'Classical Stacking',
          family: 'Stacking',
          accuracy: 0.8157,
          precision: 0.6537,
          recall: 0.6725,
          f1: 0.6613,
          auc: 0.9533,
          ap: 0.7024,
          deployed: false
        },
        {
          name: 'Optimized Bagged ELM',
          family: 'Bagging',
          accuracy: 0.8021,
          precision: 0.6542,
          recall: 0.6455,
          f1: 0.6385,
          auc: 0.9523,
          ap: 0.7085,
          deployed: true
        },
        {
          name: 'Logistic Regression',
          family: 'Individual',
          accuracy: 0.8072,
          precision: 0.6154,
          recall: 0.6248,
          f1: 0.6187,
          auc: 0.9557,
          ap: 0.6768,
          deployed: false
        },
        {
          name: 'LightGBM',
          family: 'Boosting',
          accuracy: 0.7795,
          precision: 0.5832,
          recall: 0.4972,
          f1: 0.5239,
          auc: 0.9362,
          ap: 0.5688,
          deployed: false
        }
      ],

      importance: [
        {
          name: 'PanDerm visual features',
          importance: 0.5402
        },
        {
          name: 'All metadata',
          importance: 0.0347
        },
        {
          name: 'Localization',
          importance: 0.0233
        },
        {
          name: 'Age',
          importance: 0.0116
        },
        {
          name: 'Sex',
          importance: 0.0059
        }
      ],

      xaiDescription:
        'Grouped Permutation Importance for the optimized ' +
        'Bagged ELM pipeline. All metadata overlaps with ' +
        'the individual metadata groups.',

      methodology: [
        'Lesion-group-aware training and test separation',
        'Stratified group five-fold cross-validation',
        'Duplicate image and lesion-group corrections',
        'PanDerm-Base visual feature extraction',
        'SelectKBest: 768 to 128 visual features',
        'Partial class weighting and ELM optimization',
        'Melanoma-specific decision adjustment',
        'Temperature Scaling and selective classification'
      ],

      findings: [
        'Classical Stacking achieved the highest test Macro F1 (66.13%).',
        'Optimized Bagged ELM achieved a melanoma recall of 63.76%, compared with 51.83% for Classical Stacking.',
        'Temperature Scaling reduced the measured expected calibration error from 0.5503 to 0.0278 on the test set.',
        'Visual embeddings were substantially more influential than metadata.'
      ],

      limitations: [
        'Strong class imbalance and limited minority-class observations.',
        'Possible residual near-duplicate images and unavailable patient identifiers.',
        'Overlap between PanDerm pretraining data and this dataset cannot be excluded.',
        'Only Bagged ELM received extensive hyperparameter optimization.',
        'No external clinical validation.'
      ]
    },

    D16: {

      name: 'UCI Dermatology',

      description:
        'Classification of six erythemato-squamous diseases ' +
        'using clinical and histopathological features.',

      trainingSize: 292,
      testSize: 74,
      classes: 6,

      bestCV: 'Two-level Stacking (98.45% Macro F1)',

      deployedModel: 'Extra Trees',

      results: [
        {
          name: 'Extra Trees',
          family: 'Bagging',
          accuracy: 0.9730,
          precision: 0.9722,
          recall: 0.9722,
          f1: 0.9697,
          auc: 0.9993,
          ap: 0.9945,
          deployed: true
        },
        {
          name: 'Two-level Stacking',
          family: 'Stacking',
          accuracy: 0.9730,
          precision: 0.9722,
          recall: 0.9722,
          f1: 0.9697,
          auc: 0.9990,
          ap: 0.9950,
          deployed: false
        },
        {
          name: 'Logistic Regression',
          family: 'Individual',
          accuracy: 0.9595,
          precision: 0.9545,
          recall: 0.9556,
          f1: 0.9545,
          auc: 0.9985,
          ap: 0.9930,
          deployed: false
        },
        {
          name: 'CatBoost',
          family: 'Boosting',
          accuracy: 0.9459,
          precision: 0.9407,
          recall: 0.9417,
          f1: 0.9400,
          auc: 0.9948,
          ap: 0.9734,
          deployed: false
        }
      ],

      importance: [
        {
          name: 'Koebner phenomenon',
          importance: 0.0631
        },
        {
          name: 'Fibrosis of the papillary dermis',
          importance: 0.0275
        },
        {
          name: 'Disappearance of the granular layer',
          importance: 0.0164
        },
        {
          name: 'Spongiosis',
          importance: 0.0144
        },
        {
          name: 'Clubbing of the rete ridges',
          importance: 0.0076
        }
      ],

      xaiDescription:
        'Individual Permutation Importance calculated on ' +
        'Two-level Stacking using development validation folds. ' +
        'These results do not directly explain the deployed Extra Trees model.',

      methodology: [
        'Stratified 80/20 training and test separation',
        'Stratified five-fold cross-validation',
        'Median age imputation',
        'Age normalization to the 0–3 range',
        'All 34 original features retained',
        'No external class weighting or resampling',
        'Recursive cross-fitting for Stacking',
        'Independent test evaluation'
      ],

      findings: [
        'Two-level Stacking achieved the highest development Macro F1 (98.45%).',
        'Extra Trees and Two-level Stacking both achieved 96.97% test Macro F1.',
        'Both leading models correctly classified 72 out of 74 test observations.',
        'Extra Trees offers a favorable performance and computational cost trade-off.',
        'The Koebner phenomenon was the most influential individual feature in Two-level Stacking.'
      ],

      limitations: [
        'Small dataset containing only 366 observations.',
        'The smallest class contains only four test observations.',
        'Development-based model selection may introduce selection optimism.',
        'Classifier probabilities were not calibrated.',
        'No external clinical validation.'
      ]
    }
  };

  current = computed(() =>
    this.datasets[this.selectedDataset()]
  );

  sortedResults = computed(() => {

    const metric = this.selectedMetric();

    return [...this.current().results].sort(
      (a, b) => b[metric] - a[metric]
    );
  });

  bestF1 = computed(() =>
    Math.max(
      ...this.current().results.map(model => model.f1)
    )
  );

  bestAccuracy = computed(() =>
    Math.max(
      ...this.current().results.map(model => model.accuracy)
    )
  );

  maxImportance = computed(() =>
    Math.max(
      ...this.current().importance.map(
        feature => feature.importance
      )
    )
  );

  metricLabel = computed(() =>
    this.metrics.find(
      metric => metric.key === this.selectedMetric()
    )?.label ?? 'Macro F1'
  );

  isBest(model: ModelResult, metric: Metric): boolean {

    const maximum = Math.max(
      ...this.current().results.map(item => item[metric])
    );

    return model[metric] === maximum;
  }
}
