import { Component, model } from '@angular/core';

export type Tab = 'predict' | 'compare' | 'data';

@Component({
  selector: 'app-module-tabs',
  template: `
    <div class="tabs" role="tablist" aria-label="Dataset sections">
      @for (item of items; track item.id) {
        <button type="button" role="tab" [class.active]="tab() === item.id"
                [attr.aria-selected]="tab() === item.id" (click)="tab.set(item.id)">
          {{ item.label }}
        </button>
      }
    </div>
  `,
  styles: [`
    .tabs {
      display: flex;
      gap: 6px;
      background: white;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 6px;
      width: fit-content;
      max-width: 100%;
      margin-bottom: 26px;
      overflow-x: auto;
    }
    
    .tabs button {
      border: 0;
      background: transparent;
      color: #536778;
      padding: 11px 20px;
      border-radius: 8px;
      font-weight: 600;
      font-size: 14px;
      white-space: nowrap;
    }
    
    .tabs button:hover {
      color: var(--teal);
    }
    
    .tabs button.active {
      background: var(--navy);
      color: white;
    }
    @media (max-width: 520px) {
      .tabs button { padding: 10px 8px; font-size: 12px; }
    }
  `]
})
export class ModuleTabs {
  tab = model<Tab>('predict');
  readonly items = [
    { id: 'predict', label: 'Predict' },
    { id: 'compare', label: 'Model comparison' },
    { id: 'data', label: 'Data & method' }
  ] as const;
}
