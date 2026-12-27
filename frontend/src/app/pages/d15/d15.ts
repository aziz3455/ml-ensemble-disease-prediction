import {
  Component,
  inject,
  signal,
  OnInit,
  OnDestroy,
  DestroyRef
} from '@angular/core';

import { DecimalPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';

import {
  ApiService,
  D15Schema,
  D15Prediction
} from '../../services/api';

@Component({
  selector: 'app-d15',
  standalone: true,
  imports: [
    FormsModule,
    DecimalPipe,
    RouterLink
  ],
  templateUrl: './d15.html',
  styleUrl: './d15.css'
})
export class D15 implements OnInit, OnDestroy {

  private api = inject(ApiService);
  private destroyRef = inject(DestroyRef);

  schema = signal<D15Schema | null>(null);
  result = signal<D15Prediction | null>(null);

  loading = signal(false);
  schemaLoading = signal(false);
  error = signal('');

  imagePreview = signal<string | null>(null);

  selectedFile: File | null = null;

  age: number | null = null;
  sex = 'unknown';
  localization = 'unknown';

  ngOnInit() {
    this.loadSchema();
  }

  loadSchema() {

    this.schemaLoading.set(true);
    this.error.set('');

    this.api.getD15Schema()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({

        next: (data) => {
          this.schema.set(data);
          this.schemaLoading.set(false);
        },

        error: () => {
          this.schemaLoading.set(false);
          this.error.set(
            'Unable to connect to the prediction API.'
          );
        }

      });
  }

  onFileSelected(event: Event) {

    const input = event.target as HTMLInputElement;

    const file = input.files?.[0];

    if (!file) {
      return;
    }

    this.clearImage();
    this.error.set('');

    if (!['image/jpeg', 'image/png'].includes(file.type)) {

      this.error.set('Please select a JPEG or PNG image.');
      input.value = '';
      return;
    }

    if (file.size > 10 * 1024 * 1024) {

      this.error.set('The image must be smaller than 10 MB.');
      input.value = '';
      return;
    }

    this.selectedFile = file;

    this.imagePreview.set(
      URL.createObjectURL(file)
    );
  }

  clearImage() {

    const previousUrl = this.imagePreview();

    if (previousUrl) {
      URL.revokeObjectURL(previousUrl);
    }

    this.selectedFile = null;
    this.imagePreview.set(null);
    this.result.set(null);
  }

  invalidateResult() {
    this.result.set(null);
  }

  analyze() {

    this.error.set('');
    this.result.set(null);

    if (this.loading()) {
      return;
    }

    if (!this.selectedFile) {

      this.error.set('Please upload an image first.');
      return;
    }

    if (
      this.age !== null &&
      (
        !Number.isFinite(this.age) ||
        this.age < 0 ||
        this.age > 120
      )
    ) {

      this.error.set('Age must be between 0 and 120.');
      return;
    }

    const formData = new FormData();

    formData.append('image', this.selectedFile);

    if (this.age !== null) {
      formData.append('age', String(this.age));
    }

    formData.append('sex', this.sex);

    formData.append(
      'localization',
      this.localization
    );

    this.loading.set(true);

    this.api.predictD15(formData)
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

  reset(fileInput: HTMLInputElement) {

    this.clearImage();

    fileInput.value = '';

    this.age = null;
    this.sex = 'unknown';
    this.localization = 'unknown';

    this.error.set('');
  }

  ngOnDestroy() {
    this.clearImage();
  }
}