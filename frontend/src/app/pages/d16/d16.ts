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
    FormsModule,
    DecimalPipe,
    RouterLink
  ],
  templateUrl: './d16.html',
  styleUrl: './d16.css'
})
export class D16 implements OnInit {

  private api = inject(ApiService);
  private destroyRef = inject(DestroyRef);

  schema = signal<D16Schema | null>(null);
  result = signal<PredictionResponse | null>(null);

  features = signal<Record<string, number | null>>({});

  loading = signal(false);
  schemaLoading = signal(false);
  error = signal('');

  exampleLoaded = signal(false);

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
    this.exampleLoaded.set(false);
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
    this.exampleLoaded.set(false);
    this.error.set('');
  }

  loadExample() {

    const example: Record<string, number | null> = {
      "erythema": 2,
      "scaling": 2,
      "definite-borders": 2,
      "itching": 3,
      "koebner phenomenon": 2,
      "polygonal papules": 2,
      "follicular papules": 0,
      "oral-mucosal involvement": 2,
      "knee elbow involvement": 0,
      "scalp involvement": 0,
      "family history": 0,
      "melanin incontinence": 3,
      "eosinophils in the infiltrate": 2,
      "pnl infiltrate": 0,
      "fibrosis of the papillary dermis": 0,
      "exocytosis": 0,
      "acanthosis": 2,
      "hyperkeratosis": 1,
      "parakeratosis": 1,
      "clubbing of the rete ridges": 0,
      "elongation of the rete ridges": 0,
      "thinning of the suprapapillary epidermis": 0,
      "spongiform pustule": 0,
      "munro microabcess": 0,
      "focal hypergranulosis": 3,
      "disappearance of the granular layer": 0,
      "vacuolisation and damage of the basal layer": 3,
      "spongiosis": 0,
      "saw-tooth appearance of retes": 2,
      "follicular horn plug": 0,
      "perifollicular parakeratosis": 0,
      "inflammatory monoluclear infiltrate": 2,
      "band-like infiltrate": 3,
      "age": 44
    };

    this.features.set(example);
    this.result.set(null);
    this.error.set('');
    this.exampleLoaded.set(true);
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
