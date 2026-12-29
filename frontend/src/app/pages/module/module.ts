import {
  Component,
  inject,
  signal,
  computed,
  OnInit,
  DestroyRef
} from '@angular/core';

import { HoldoutComparison } from './holdout-comparison';
import { FormsModule } from '@angular/forms';
import { RouterLink, ActivatedRoute } from '@angular/router';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';

import {
  ModulesService,
  ModuleDetail,
  ModuleExample,
  ModuleFeature,
  ModuleResults,
  HoldoutResults,
  ModelResult,
  ModulePrediction,
  Metric,
  Family
} from '../../services/modules';

type Tab = 'predict' | 'compare' | 'data';

const FAMILY_LABEL: Record<string, string> = {
  bagging: 'Bagging',
  boosting: 'Boosting',
  stacking: 'Stacking',
  tree: 'Single tree',
  neural: 'Neural networks',
  reference: 'Reference (logistic regression)'
};

const FAMILY_COLOR: Record<string, string> = {
  bagging: '#376d9c',
  boosting: '#e08a1e',
  stacking: '#168577',
  tree: '#7c5cbf',
  neural: '#c2417a',
  reference: '#8091a1'
};

/**
 * Page générique d'un module (un jeu de données du groupe).
 * Tout ce qu'elle affiche vient de l'API : /api/modules/{id}, /results, /predict.
 */
@Component({
  selector: 'app-module-page',
  standalone: true,
  imports: [FormsModule, RouterLink, HoldoutComparison],
  templateUrl: './module.html',
  styleUrl: './module.css'
})
export class ModulePage implements OnInit {

  private api = inject(ModulesService);
  private route = inject(ActivatedRoute);
  private destroyRef = inject(DestroyRef);

  moduleId = signal('');
  detail = signal<ModuleDetail | null>(null);
  results = signal<ModuleResults | null>(null);
  holdout = signal<HoldoutResults | null>(null);
  report = computed(() => this.holdout() ?? this.results());
  result = signal<ModulePrediction | null>(null);

  tab = signal<Tab>('predict');
  features = signal<Record<string, number | null>>({});
  loadedExample = signal<ModuleExample | null>(null);

  loading = signal(false);
  pageLoading = signal(false);
  error = signal('');

  metric = signal<Metric>('accuracy');
  sortKey = signal<Metric>('accuracy');
  selectedModel = signal('');

  metrics: { key: Metric; label: string }[] = [
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'f1', label: 'F1-score' },
    { key: 'auc', label: 'ROC-AUC' },
    { key: 'auprc', label: 'AUPRC' }
  ];

  familyLabel = FAMILY_LABEL;
  familyColor = FAMILY_COLOR;

  // ------------------------------------------------------------------ formulaire

  groups = computed(() => {

    const features = this.detail()?.features ?? [];
    const names: string[] = [];

    for (const f of features) {
      if (!names.includes(f.group)) {
        names.push(f.group);
      }
    }

    return names.map(name => ({
      name,
      features: features.filter(f => f.group === name)
    }));
  });

  filledCount = computed(() => {

    const values = this.features();

    return (this.detail()?.features ?? []).filter(
      f => values[f.name] !== null && values[f.name] !== undefined
    ).length;
  });

  minFilled = computed(() => this.detail()?.min_filled ?? 1);

  progress = computed(() => {

    const total = this.detail()?.features.length ?? 0;

    return total > 0 ? this.filledCount() / total * 100 : 0;
  });

  formReady = computed(() => {

    const config = this.detail();

    if (!config) {
      return false;
    }

    const values = this.features();

    const valid = config.features.every(f => {

      const value = values[f.name];

      if (value === null || value === undefined) {
        return !f.required;
      }

      return this.isValid(f, value);
    });

    return valid && this.filledCount() >= config.min_filled;
  });

  predictedScore = computed(() => {

    const response = this.result();

    return response?.probabilities.find(
      p => p.class_id === response.prediction.class_id
    )?.probability ?? 0;
  });

  // ------------------------------------------------------------------ résultats

  deployedResult = computed(() =>
    this.results()?.models.find(
      m => m.name === this.results()?.deployed_model
    ) ?? null
  );

  bestResult = computed(() =>
    this.results()?.models.find(
      m => m.name === this.results()?.best_model
    ) ?? null
  );

  referenceResult = computed(() =>
    this.results()?.models.find(
      m => m.name === this.results()?.stats.reference
    ) ?? null
  );

  /* Modèles classés selon la colonne choisie. */
  ranking = computed(() => {

    const models = [...(this.results()?.models ?? [])];
    const key = this.sortKey();

    return models.sort(
      (a, b) => b.metrics[key].mean - a.metrics[key].mean
    );
  });

  /* Graphique : mêmes modèles, classés selon la métrique affichée. */
  chart = computed(() => {

    const models = [...(this.results()?.models ?? [])];
    const key = this.metric();

    models.sort((a, b) => b.metrics[key].mean - a.metrics[key].mean);

    const lows = models.map(m => Math.max(0, m.metrics[key].ic95[0]));
    const floor = Math.max(0, Math.floor(Math.min(...lows) * 20) / 20);
    const span = 1 - floor;

    const pos = (v: number) =>
      Math.min(100, Math.max(0, (v - floor) / span * 100));

    const baseline = key === 'accuracy'
      ? this.results()?.dataset.majority_baseline ?? null
      : null;

    const ticks: { label: string; left: number }[] = [];

    const step = span <= 0.25 ? 0.05 : 0.1;

    for (let v = Math.ceil(floor / step - 1e-9) * step; v <= 1.0001; v += step) {
      ticks.push({
        label: Math.round(v * 100) + '%',
        left: pos(v)
      });
    }

    return {
      rows: models.map(m => {

        const stat = m.metrics[key];

        return {
          model: m,
          mean: stat.mean,
          meanLeft: pos(stat.mean),
          lowLeft: pos(stat.ic95[0]),
          highLeft: pos(Math.min(1, stat.ic95[1]))
        };
      }),
      ticks,
      baselineLeft: baseline !== null && baseline >= floor
        ? pos(baseline)
        : null,
      baseline
    };
  });

  selected = computed(() =>
    this.results()?.models.find(m => m.name === this.selectedModel())
    ?? this.deployedResult()
  );

  selectedTests = computed(() => {

    const model = this.selected();
    const stats = this.results()?.stats;

    if (!model || !stats) {
      return null;
    }

    return {
      vsReference: stats.vs_reference[model.name] ?? null,
      vsBest: stats.vs_best[model.name] ?? null
    };
  });

  /* Verdict en mots simples sur les tests statistiques. */
  verdict = computed(() => {

    const stats = this.results()?.stats;

    if (!stats) {
      return null;
    }

    const refTests = Object.entries(stats.vs_reference);
    const bestTests = Object.entries(stats.vs_best);

    const betterThanRef = refTests.filter(
      ([, t]) => t.p_holm < 0.05 && t.diff_points > 0
    ).length;

    const worseThanBest = bestTests.filter(
      ([, t]) => t.p_holm < 0.05
    ).length;

    const smallestRef = Math.min(...refTests.map(([, t]) => t.p_raw));
    const smallestRefHolm = Math.min(...refTests.map(([, t]) => t.p_holm));
    const smallestBestHolm = Math.min(...bestTests.map(([, t]) => t.p_holm));

    return {
      friedmanSignificant: stats.friedman.p < 0.05,
      betterThanRef,
      worseThanBest,
      smallestRef,
      smallestRefHolm,
      smallestBestHolm,
      nOthers: refTests.length
    };
  });

  confusion = computed(() => {

    const model = this.selected();

    if (!model) {
      return null;
    }

    const [[tn, fp], [fn, tp]] = model.confusion;
    const total = tn + fp + fn + tp;

    return {
      tn, fp, fn, tp, total,
      sensitivity: tp + fn > 0 ? tp / (tp + fn) : 0,
      specificity: tn + fp > 0 ? tn / (tn + fp) : 0,
      cells: [
        { value: tn, row: 0, col: 0, good: true },
        { value: fp, row: 0, col: 1, good: false },
        { value: fn, row: 1, col: 0, good: false },
        { value: tp, row: 1, col: 1, good: true }
      ],
      rowTotals: [tn + fp, fn + tp]
    };
  });

  importance = computed(() => {

    const list = this.results()?.importance ?? [];
    const max = Math.max(...list.map(i => i.importance), 0.0001);

    return list.slice(0, 8).map(i => ({
      ...i,
      label: this.featureLabel(i.feature),
      width: Math.max(0, i.importance) / max * 100
    }));
  });

  missingTable = computed(() => {

    const missing = this.report()?.dataset.missing_by_feature ?? {};

    return Object.entries(missing)
      .map(([name, share]) => ({
        label: this.featureLabel(name),
        share
      }))
      .sort((a, b) => b.share - a.share)
      .slice(0, 6);
  });

  classCounts = computed(() => {

    const data = this.report()?.dataset;
    const classes = this.detail()?.classes ?? [];

    if (!data || classes.length < 2) {
      return [];
    }

    return [
      { name: classes[0].name, count: data.n - data.positives },
      { name: classes[1].name, count: data.positives }
    ];
  });

  // ------------------------------------------------------------------ cycle de vie

  ngOnInit() {

    this.route.paramMap
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe(params => {

        const id = params.get('id') ?? '';

        if (id !== this.moduleId()) {
          this.moduleId.set(id);
          this.load(id);
        }
      });
  }

  load(id: string) {

    this.loading.set(false);
    this.pageLoading.set(true);
    this.error.set('');
    this.detail.set(null);
    this.results.set(null);
    this.holdout.set(null);
    this.result.set(null);
    this.tab.set('predict');

    this.api.detail(id)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({

        next: (config) => {

          if (id !== this.moduleId()) return;
          this.detail.set(config);
          this.reset();
          this.pageLoading.set(false);
        },

        error: () => {

          if (id !== this.moduleId()) return;
          this.error.set(
            'Unable to load this module. Is the backend running?'
          );

          this.pageLoading.set(false);
        }
      });

    this.api.results(id)
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({

        next: (data) => {

          if (id !== this.moduleId()) return;
          if ('holdout' in data) {
            this.holdout.set(data);
            return;
          }
          this.results.set(data);
          this.selectedModel.set(data.deployed_model);

          if (data.primary_metric) {
            this.metric.set(data.primary_metric);
            this.sortKey.set(data.primary_metric);
          }
        },

        error: () => { /* la page « Predict » reste utilisable sans results.json */ }
      });
  }

  // ------------------------------------------------------------------ actions

  setTab(tab: Tab) {
    this.tab.set(tab);
  }

  setFeature(name: string, value: number | string | null) {

    const parsed = value === '' || value === null
      ? null
      : Number(value);

    this.features.update(current => ({
      ...current,
      [name]: parsed === null || Number.isNaN(parsed) ? null : parsed
    }));

    this.result.set(null);
    this.loadedExample.set(null);
    this.error.set('');
  }

  reset() {

    const empty: Record<string, number | null> = {};

    for (const feature of this.detail()?.features ?? []) {
      empty[feature.name] = null;
    }

    this.features.set(empty);
    this.result.set(null);
    this.loadedExample.set(null);
    this.error.set('');
  }

  loadExample(example: ModuleExample) {

    this.features.set({ ...example.values });
    this.result.set(null);
    this.loadedExample.set(example);
    this.error.set('');
  }

  analyze() {

    if (this.loading()) {
      return;
    }

    this.error.set('');
    this.result.set(null);

    if (!this.formReady()) {

      this.error.set(
        'Please fill the required fields with valid values.'
      );

      return;
    }

    this.loading.set(true);

    const id = this.moduleId();
    this.api.predict(id, this.features())
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({

        next: (response) => {

          if (id !== this.moduleId()) return;
          this.result.set(response);
          this.loading.set(false);
        },

        error: (response) => {

          if (id !== this.moduleId()) return;
          const detail = response.error?.detail;

          this.error.set(
            typeof detail === 'string'
              ? detail
              : 'Prediction failed. Check the backend terminal.'
          );

          this.loading.set(false);
        }
      });
  }

  selectModel(name: string) {
    this.selectedModel.set(name);
  }

  setSort(key: Metric) {
    this.sortKey.set(key);
  }

  // ------------------------------------------------------------------ aides d'affichage

  isValid(feature: ModuleFeature, value: number): boolean {

    if (!Number.isFinite(value)) {
      return false;
    }

    if (feature.type === 'choice') {
      return (feature.options ?? []).some(
        o => Math.abs(o.value - value) < 1e-9
      );
    }

    return value >= (feature.min ?? -Infinity) &&
           value <= (feature.max ?? Infinity);
  }

  invalid(feature: ModuleFeature): boolean {

    const value = this.features()[feature.name];

    return value !== null &&
           value !== undefined &&
           !this.isValid(feature, value);
  }

  groupFilled(features: ModuleFeature[]): number {

    const values = this.features();

    return features.filter(
      f => values[f.name] !== null && values[f.name] !== undefined
    ).length;
  }

  featureLabel(name: string): string {
    return this.detail()?.features.find(f => f.name === name)?.label ?? name;
  }

  pct(value: number | null | undefined, digits = 1): string {

    if (value === null || value === undefined || Number.isNaN(value)) {
      return '–';
    }

    return (value * 100).toFixed(digits) + '%';
  }

  /* Un intervalle de confiance ne peut pas dépasser 100 %. */
  interval(model: ModelResult, key: Metric): string {

    const [low, high] = model.metrics[key].ic95;

    return `${this.pct(Math.max(0, low))} – ${this.pct(Math.min(1, high))}`;
  }

  pValue(p: number): string {

    if (Number.isNaN(p)) {
      return 'n/a';
    }

    if (p < 0.0001) {
      return '< 0.0001';
    }

    return p < 0.01 ? p.toFixed(4) : p.toFixed(3);
  }

  paramList(model: ModelResult): { key: string; value: string }[] {

    const entries = Object.entries(model.params_final);

    if (entries.length === 0) {
      return [];
    }

    return entries.map(([key, value]) => ({
      key,
      value: value === null ? 'None' : String(value)
    }));
  }

  className(id: number): string {
    return this.detail()?.classes.find(c => c.id === id)?.name ?? String(id);
  }

  familyOf(family: Family | string): string {
    return FAMILY_LABEL[family] ?? family;
  }

  colorOf(family: Family | string): string {
    return FAMILY_COLOR[family] ?? '#8091a1';
  }

  foldDots(model: ModelResult) {

    const values = model.fold_accuracy;
    const low = Math.min(...values);

    return values.map((v, i) => ({
      fold: i + 1,
      value: v,
      low: v === low && v < 1
    }));
  }

  /* Combien de points d'accuracy vaut une seule erreur dans un pli de test (n / 5 observations). */
  oneError(): string {

    const data = this.results()?.dataset;
    const n = data?.cv_n ?? data?.n ?? 0;

    return n ? (100 / (n / 5)).toFixed(1) : '';
  }

  majorityName(): string {

    const data = this.results()?.dataset;

    if (!data) {
      return '';
    }

    return this.className(data.positives >= data.n - data.positives ? 1 : 0);
  }

  /* Nom de la métrique de classement (ROC-AUC pour les modules « foie », accuracy sinon). */
  primaryLabel(): string {
    return this.results()?.primary_metric === 'auc' ? 'ROC-AUC' : 'accuracy';
  }

  primaryKey(): Metric {
    return this.results()?.primary_metric ?? 'accuracy';
  }

  /* Lignes du tableau « jeu de test verrouillé » : une par modèle, classées par AUC de test. */
  testRows = computed(() => {

    const res = this.results();

    if (!res?.test_set) {
      return [];
    }

    return res.models
      .filter(m => !!m.test)
      .map(m => ({
        name: m.name,
        family: m.family,
        deployed: m.name === res.deployed_model,
        defaultAuc: m.metrics.auc.mean,
        nestedAuc: m.tuned?.['auc'] ?? null,
        test: m.test as Record<string, number>
      }))
      .sort((a, b) => b.test['auc'] - a.test['auc']);
  });

  optimismText(model: ModelResult): string {

    const gap = Math.abs(model.optimism_points).toFixed(1);

    return model.optimism_points >= 0
      ? `${gap} points more optimistic`
      : `${gap} points more pessimistic`;
  }

  isDeployed(model: ModelResult): boolean {
    return model.name === this.results()?.deployed_model;
  }
}
