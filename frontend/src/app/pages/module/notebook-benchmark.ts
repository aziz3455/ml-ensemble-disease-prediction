import { Component, computed, input, signal } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { BenchmarkRow } from '../../services/modules';

@Component({
  selector: 'app-notebook-benchmark',
  imports: [DecimalPipe],
  template: `
    <h2>Notebook benchmark · {{ rows().length }} models</h2>
    <p>{{ note() }}</p>
    @if (alternate()?.length) {
      <button type="button" [attr.aria-pressed]="!expanded()" (click)="expanded.set(false)">{{ label() }}</button>
      <button type="button" [attr.aria-pressed]="expanded()" (click)="expanded.set(true)">{{ alternateLabel() }}</button>
    }
    <div class="scroll">
      <table aria-label="Notebook benchmark">
        <thead>
          <tr>
            <th>Model</th>
            @if (hasFamily()) { <th>Family</th> }
            <th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th>
            @if (hasAP()) { <th>AP</th> }
          </tr>
        </thead>
        <tbody>
          @for (row of visibleRows(); track row.name) {
            <tr>
              <th scope="row">{{ row.name }}</th>
              @if (hasFamily()) { <td>{{ row.family }}</td> }
              @for (value of [row.accuracy, row.precision, row.recall, row.f1, row.auc]; track $index) {
                <td>{{ value | number:digits() }}</td>
              }
              @if (hasAP()) { <td>{{ row.ap | number:digits() }}</td> }
            </tr>
          }
        </tbody>
      </table>
    </div>
  `,
  styles: [`
    :host { display:block; min-width:0; padding:clamp(16px,3vw,30px); background:white;
            border:1px solid var(--border); border-radius:18px; color:var(--navy); }
    h2 { font-size:21px; margin:0 0 10px; }
    p { line-height:1.6; color:var(--muted); font-size:14px; }
    button { background:#edf7f4; color:var(--teal); border:none; border-radius:8px; padding:10px 14px; margin:0 8px 14px 0; }
    button[aria-pressed="true"] { background:var(--navy); color:white; }
    .scroll { overflow:auto; }
    table { width:100%; border-collapse:collapse; font-size:14px; white-space:nowrap; font-variant-numeric:tabular-nums; }
    th, td { padding:12px 10px; border-bottom:1px solid #e3eaef; text-align:right; }
    th:first-child { text-align:left; white-space:normal; min-width:140px; }
    thead { background:#eef8f7; color:#12695f; }
  `]
})
export class NotebookBenchmark {
  rows = input.required<BenchmarkRow[]>();
  note = input.required<string>();
  digits = input('1.3-3');
  label = input<string>();
  alternate = input<BenchmarkRow[]>();
  alternateLabel = input<string>();
  expanded = signal(false);
  visibleRows = computed(() => this.expanded() ? this.alternate() ?? this.rows() : this.rows());
  hasFamily = computed(() => !!this.visibleRows()[0]?.family);
  hasAP = computed(() => this.visibleRows()[0]?.ap !== undefined);
}
