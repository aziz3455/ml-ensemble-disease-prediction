import { Component, inject, signal, OnInit, DestroyRef } from '@angular/core';
import { RouterLink } from '@angular/router';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';

import { ModulesService, ModuleSummary } from '../../services/modules';

/**
 * Cartes d'accueil des « modules » du groupe (Fusion D12+D13, D14, et les prochains).
 * Elles sont construites à partir de /api/modules : ajouter un dossier dans backend/modules/
 * ajoute automatiquement une carte ici.
 */
@Component({
  selector: 'app-module-cards',
  standalone: true,
  imports: [RouterLink],
  template: `
    @if (modules().length > 0) {

      <div class="section-title">
        <span class="eyebrow">GROUP DATASETS · TABULAR DATA</span>
        <h2>Model comparison on the group's datasets</h2>
        <p>
          D1 and D2 include a 12-model notebook benchmark. D8–D10 compare two live models with an 18-model notebook benchmark.
          D4 and D11 compare three classifiers and their blend.
          The kidney modules compare 16 models. The liver modules also include
          three neural network approaches. Open a module to see its evaluation
          protocol, results and examples.
        </p>
      </div>

      <div class="modules">

        @for (item of modules(); track item.id; let i = $index) {

          <article class="module-card">

            <div class="module-cover"
                 [class.alt]="i % 2 === 1">
              <span>{{ item.eyebrow }}</span>
              <strong>{{ item.dataset_name }}</strong>
            </div>

            <div class="module-content">

              <span class="eyebrow">{{ item.subtitle }}</span>

              <h2>{{ item.title }}</h2>

              <p>{{ item.description }}</p>

              <div class="tags">
                <span>{{ item.deployed_model }}</span>
                <span>{{ item.n_features }} features</span>
                <span>{{ item.n_classes }} classes</span>
                <span>{{ item.n_models }} models compared</span>
              </div>

              <div class="metrics">
                @if (item.kpis) {
                  @for (k of item.kpis; track k.label) {
                    <div>
                      <strong>{{ k.value === null ? '–' : k.value.toFixed(3) }}</strong>
                      <small>{{ k.label }}</small>
                    </div>
                  }
                } @else {
                  <div>
                    <strong>{{ pct(item.accuracy) }}</strong>
                    <small>Nested-CV accuracy</small>
                  </div>

                  <div>
                    <strong>{{ pct(item.f1) }}</strong>
                    <small>Nested-CV F1-score</small>
                  </div>
                }
              </div>

              <a class="primary-button"
                 [routerLink]="['/module', item.id]">
                Open module →
              </a>

            </div>

          </article>

        }

      </div>

    }
  `,
  styles: `
    .section-title {
      margin: 56px 0 24px;
    }

    .eyebrow {
      color: #168577;
      font-size: 12px;
      letter-spacing: 1.5px;
      font-weight: 700;
    }

    .section-title h2 {
      font-size: 30px;
      letter-spacing: -0.8px;
      margin: 12px 0;
    }

    .section-title p {
      color: #64748b;
      max-width: 700px;
      line-height: 1.7;
    }

    .modules {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 24px;
    }

    .module-card {
      background: white;
      border: 1px solid #dbe4ec;
      border-radius: 18px;
      overflow: hidden;
      box-shadow: 0 6px 24px rgba(20, 43, 61, 0.05);
      display: flex;
      flex-direction: column;
    }

    .module-cover {
      min-height: 155px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      padding: 28px;
      color: white;
      background: linear-gradient(120deg, #142b3d, #2a6f8e);
    }

    .module-cover.alt {
      background: linear-gradient(120deg, #142b3d, #5a5aa8);
    }

    .module-cover span {
      font-size: 12px;
      letter-spacing: 2px;
      opacity: 0.8;
    }

    .module-cover strong {
      font-size: 30px;
      line-height: 1.3;
      margin-top: 8px;
    }

    .module-content {
      padding: 28px;
      display: flex;
      flex-direction: column;
      flex: 1;
    }

    .module-content h2 {
      font-size: 25px;
      margin: 12px 0;
    }

    .module-content p {
      color: #64748b;
      line-height: 1.7;
      min-height: 54px;
    }

    .tags {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
      margin: 12px 0 24px;
    }

    .tags span {
      background: #eef5f7;
      color: #356777;
      padding: 6px 10px;
      font-size: 12px;
      border-radius: 6px;
    }

    .metrics {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      border-top: 1px solid #dbe4ec;
      padding: 22px 0;
      margin-top: auto;
    }

    .metrics strong {
      color: #168577;
      display: block;
      font-size: 30px;
    }

    .metrics small {
      color: #64748b;
    }

    @media (max-width: 800px) {
      .modules {
        grid-template-columns: 1fr;
      }
    }
  `
})
export class ModuleCards implements OnInit {

  private api = inject(ModulesService);
  private destroyRef = inject(DestroyRef);

  modules = signal<ModuleSummary[]>([]);

  ngOnInit() {

    this.api.list()
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe({
        next: (list) => this.modules.set(list),
        error: () => this.modules.set([])
      });
  }

  pct(value: number | null): string {
    return value === null ? '–' : (value * 100).toFixed(1) + '%';
  }
}
