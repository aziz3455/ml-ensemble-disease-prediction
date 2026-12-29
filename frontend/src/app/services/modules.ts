import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';

/* Types et appels API des « modules » (un module = un jeu de données du groupe).
   Le backend les découvre tout seul : voir backend/modules/README_MODULE.md */

export type Metric =
  | 'accuracy'
  | 'precision'
  | 'recall'
  | 'f1'
  | 'auc'
  | 'auprc';

export type Family =
  | 'bagging'
  | 'boosting'
  | 'stacking'
  | 'tree'
  | 'neural'
  | 'reference';

export interface ModuleSummary {
  id: string;
  title: string;
  subtitle: string;
  eyebrow: string;
  nav_label: string;
  nav_group?: string;
  dataset_name: string;
  description: string;
  n_samples: number | null;
  n_features: number;
  n_classes: number;
  n_models: number;
  benchmark_count?: number;
  deployed_model: string;
  accuracy: number | null;
  f1: number | null;
  majority_baseline: number | null;
  kpis?: { label: string; value: number | null }[];
}

export interface ModuleFeature {
  name: string;
  label: string;
  group: string;
  type: 'number' | 'choice';
  unit: string;
  min?: number;
  max?: number;
  step?: number;
  help: string;
  required: boolean;
  options?: { value: number; label: string }[];
}

export interface ModuleExample {
  title: string;
  note: string;
  row: number;
  true_class: number;
  held_out_probability: number;
  values: Record<string, number | null>;
}

export interface ModuleDetail {
  id: string;
  title: string;
  subtitle: string;
  dataset_name: string;
  description: string;
  classes: { id: number; name: string }[];
  deployed_model: string;
  min_filled: number;
  data_notes: string[];
  sources: string[];
  features: ModuleFeature[];
  examples: ModuleExample[];
  examples_held_out?: boolean;
  summary: ModuleSummary;
}

export interface MetricStat {
  mean: number;
  sd: number;
  ic95: [number, number];
}

export interface ModelResult {
  id: string;
  name: string;
  family: Family;
  metrics: Record<Metric, MetricStat>;
  fold_accuracy: number[];
  confusion: number[][];
  repeats: number;
  params_final: Record<string, unknown>;
  grid_size: number;
  inner_cv: number;
  default_cv: number;
  optimism_points: number;
  tuning_seconds: number;
  /* modules « foie » (protocole B) : réglage par validation imbriquée et score sur le jeu de test verrouillé */
  tuned?: Record<string, number> | null;
  test?: Record<string, number>;
}

export interface PairTest {
  diff_points: number;
  p_raw: number;
  p_holm: number;
}

export interface HoldoutMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  auc: number;
}

export interface HoldoutScore extends HoldoutMetrics {
  threshold: number;
  confusion: number[][];
}

export interface HoldoutModel {
  name: string;
  test: HoldoutScore;
  screening?: HoldoutScore;
  roc: [number, number][];
}

export interface BenchmarkRow extends HoldoutMetrics {
  name: string;
  family?: string;
  ap?: number;
}

export interface HoldoutReport {
  benchmark_label?: string;
  alternate_label?: string;
  alternate_benchmark?: BenchmarkRow[];
  benchmark_note?: string;
  weights?: Record<string, number>;
  threshold_goal?: string;
  test_n: number;
  benchmark: BenchmarkRow[];
}

export interface ModuleResults {

  module: string;
  deployed_model: string;
  best_model: string;
  protocol: {
    outer: string;
    inner: string;
    preprocessing: string;
    ci: string;
    positive_class: string;
    folds: number;
    cv_name?: string;
    ranking_metric?: string;
    selection?: string;
  };
  dataset: {
    n: number;
    positives: number;
    majority_baseline: number;
    missing_cells: number;
    missing_by_feature: Record<string, number>;
    cv_n?: number;
  };
  primary_metric?: Metric;
  test_set?: { n: number; positives: number; majority_baseline: number; note: string };
  models: ModelResult[];
  stats: {
    friedman: { chi2: number; p: number; n_models: number; n_folds: number };
    reference: string;
    vs_reference: Record<string, PairTest>;
    vs_best: Record<string, PairTest>;
    metric?: string;
  };
  importance: { feature: string; importance: number; sd: number }[];
}

export interface HoldoutResults extends Pick<ModuleResults, 'module' | 'dataset' | 'protocol' | 'deployed_model'> {
  holdout: HoldoutReport;
  models: HoldoutModel[];
}


export interface ModuleVote {
  name: string;
  family: Family | '';
  probability: number;
  class_id: number;
}

export interface ModulePrediction {
  screening?: { threshold: number; class_id: number };
  module: string;
  dataset: string;
  model: string;
  prediction: { class_id: number; disease: string };
  probabilities: { class_id: number; disease: string; probability: number }[];
  votes: ModuleVote[];
  agreement: { positive: number; total: number };
  families: { family: string; mean_probability: number; n_models: number }[];
  missing_features: string[];
  disclaimer: string;
}

@Injectable({
  providedIn: 'root'
})
export class ModulesService {

  private http = inject(HttpClient);

  private readonly baseUrl = '/api/modules';

  list() {
    return this.http.get<ModuleSummary[]>(this.baseUrl);
  }

  detail(id: string) {
    return this.http.get<ModuleDetail>(`${this.baseUrl}/${id}`);
  }

  results(id: string) {
    return this.http.get<ModuleResults | HoldoutResults>(`${this.baseUrl}/${id}/results`);
  }

  predict(id: string, features: Record<string, number | null>) {
    return this.http.post<ModulePrediction>(
      `${this.baseUrl}/${id}/predict`,
      { features }
    );
  }
}
