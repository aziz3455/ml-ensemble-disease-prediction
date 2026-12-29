import { NotebookBenchmark } from './notebook-benchmark';
import { Component, input } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { HoldoutResults } from '../../services/modules';

@Component({
  selector: 'app-holdout-comparison',
  imports: [DecimalPipe, NotebookBenchmark],
  templateUrl: './holdout-comparison.html',
  styles: [`
    :host { display:grid; gap:22px; color:var(--navy); }
    article { min-width:0; padding:clamp(16px,3vw,30px); background:white; border:1px solid #dbe6eb; border-radius:18px; }
    h2 { font-size:21px; margin:0 0 10px; }
    p, figcaption { line-height:1.6; color:var(--muted); font-size:14px; }
    .scroll { overflow:auto; }
    table { width:100%; border-collapse:collapse; font-size:14px; white-space:nowrap; }
    th, td { padding:12px 10px; border-bottom:1px solid #e3eaef; text-align:right; }
    th:first-child, td:first-child { text-align:left; }
    thead, .accent { background:#eef8f7; color:#12695f; }
    .plots { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr)); gap:20px; }
    figure { margin:0; text-align:center; }
    svg { width:100%; max-width:290px; font-size:10px; fill:#45546b; }
    .matrix { max-width:340px; margin:auto; }
    .matrix td { text-align:center; font-weight:700; background:#fff3ed; }
    .matrix .correct { background:#d7f2eb; color:#155f56; }
    .matrix th { text-align:center; font-size:12px; }
  `]
})
export class HoldoutComparison {
  study = input.required<HoldoutResults>();

  points(roc: [number, number][]) {
    return roc.map(([x, y]) => (40 + 200 * x) + ',' + (210 - 200 * y)).join(' ');
  }
}
