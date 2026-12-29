import { Research } from '../research/research';
import { examples } from './examples';
import {
  Component,
  inject,
  signal,
  computed,
  OnInit,
  DestroyRef
} from '@angular/core';

import { DecimalPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';

import {
  ApiService,
  D16Schema,
  PredictionResponse
} from '../../services/api';

@Component({
  selector: 'app-d16',
  standalone: true,
  imports: [
    Research,
    FormsModule,
    DecimalPipe,
    RouterLink
  ],
  templateUrl: './d16.html',
  styleUrls: ['./d16.css', '../research/examples.css']
})
export class D16 implements OnInit {

  readonly examples = examples;
  example = signal<typeof examples[number] | null>(null);

  private api = inject(ApiService);
  private destroyRef = inject(DestroyRef);

  schema = signal<D16Schema | null>(null);
  result = signal<PredictionResponse | null>(null);

  features = signal<Record<string, number | null>>({});

  loading = signal(false);
  schemaLoading = signal(false);
  error = signal('');


  ordinalValues = [0, 1, 2, 3];

  groups = computed(() => {

    const features = this.schema()?.features ?? [];

    return [
      {
        name: 'Demographic',
        title: 'Demographic information',
        description: 'Age and family history',
        features: features.filter(
          f => f.group === 'Demographic'
        )
      },
      {
        name: 'Clinical',
        title: 'Clinical characteristics',
        description: 'Observable clinical symptoms',
        features: features.filter(
          f => f.group === 'Clinical'
        )
      },
      {
        name: 'Histopathological',
        title: 'Histopathological characteristics',
        description: 'Microscopic tissue characteristics',
        features: features.filter(
          f => f.group === 'Histopathological'
        )
      }
    ];
  });

  requiredCount = computed(() =>
    this.schema()?.features.filter(
      f => f.required
    ).length ?? 0
  );

  completedCount = computed(() => {

    const values = this.features();

    return this.schema()?.features.filter(
      f => f.required &&
           values[f.name] !== null &&
           values[f.name] !== undefined
    ).length ?? 0;
  });

  progress = computed(() => {

    const total = this.requiredCount();

    return total > 0
      ? this.completedCount() / total * 100
      : 0;
  });

  formComplete = computed(() => {

    const config = this.schema();

    if (!config) {
      return false;
    }

    const values = this.features();

    return config.features.every(feature => {

      const value = values[feature.name];

      if (value === null || value === undefined) {
        return !feature.required;
      }

      if (
        !Number.isFinite(value) ||
        value < feature.min ||
        value > feature.max
      ) {
        return false;
      }

      return feature.name === 'age' ||
             Number.isInteger(value);
    });
  });

  predictedScore = computed(() => {

    const response = this.result();

    if (!response) {
      return 0;
    }

    return response.probabilities.find(
      p => p.class_id === response.prediction.class_id
    )?.probability ?? 0;
  });

  ngOnInit() {
    this.loadSchema();
  }

  loadSchema() {

    this.schemaLoading.set(true);
    this.error.set('');

    this.api.getD16Schema()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({

        next: (config) => {

          this.schema.set(config);
          this.reset();
          this.schemaLoading.set(false);

        },

        error: () => {

          this.error.set(
            'Unable to connect to the prediction API.'
          );

          this.schemaLoading.set(false);

        }

      });
  }

  setFeature(name: string, value: number | null) {

    this.features.update(current => ({
      ...current,
      [name]: value
    }));

    this.result.set(null);
    this.example.set(null);
    this.error.set('');
  }

  formatName(name: string): string {

    return name.charAt(0).toUpperCase() +
           name.slice(1);
  }

  groupCompleted(features: { name: string }[]): number {

  const values = this.features();

  return features.filter(
    feature => values[feature.name] !== null &&
               values[feature.name] !== undefined
  ).length;
}

  reset() {

    const empty: Record<string, number | null> = {};

    for (const feature of this.schema()?.features ?? []) {

      empty[feature.name] = null;

    }

    this.features.set(empty);
    this.result.set(null);
    this.example.set(null);
    this.error.set('');
  }

  loadExample(example: typeof examples[number]) {
    this.features.set({ ...example.values });
    this.result.set(null);
    this.error.set('');
    this.example.set(example);
  }

  analyze() {

    if (this.loading()) {
      return;
    }

    this.error.set('');
    this.result.set(null);

    if (!this.formComplete()) {

      this.error.set(
        'Please complete all required fields with valid values.'
      );

      return;
    }

    this.loading.set(true);

    this.api.predictD16(this.features())
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({

        next: (response) => {

          this.result.set(response);
          this.loading.set(false);

        },

        error: (response) => {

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
}
