import { Component, inject, signal, computed, OnInit } from '@angular/core';

import {
  RouterOutlet,
  RouterLink,
  RouterLinkActive
} from '@angular/router';

import { ApiService } from './services/api';
import { ModulesService, ModuleSummary } from './services/modules';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [
    RouterOutlet,
    RouterLink,
    RouterLinkActive
  ],
  templateUrl: './app.html',
  styleUrl: './app.css'
})
export class App implements OnInit {

  private api = inject(ApiService);
  private modulesApi = inject(ModulesService);

  modules = signal<ModuleSummary[]>([]);

  // Menu regroupe par maladie : champ "nav_group" du module.json (sinon "Other")
  groups = computed(() => {
    const out: { name: string; items: ModuleSummary[] }[] = [];
    for (const m of this.modules()) {
      const name = m.nav_group || 'Other';
      let g = out.find(x => x.name === name);
      if (!g) { g = { name, items: [] }; out.push(g); }
      g.items.push(m);
    }
    for (const group of out) {
      group.items.sort((a, b) => a.nav_label.localeCompare(b.nav_label, 'en', { numeric: true }));
    }
    return out;
  });

  apiStatus = signal<
    'checking' | 'online' | 'limited' | 'offline'
  >('checking');

  ngOnInit() {
    this.checkHealth();

    this.modulesApi.list().subscribe({
      next: (list) => this.modules.set(list),
      error: () => this.modules.set([])
    });
  }

  checkHealth() {

    this.apiStatus.set('checking');

    this.api.getHealth().subscribe({
      next: (response) => {
        this.apiStatus.set(
          response.status === 'healthy'
            ? 'online'
            : 'limited'
        );
      },
      error: () => {
        this.apiStatus.set('offline');
      }
    });
  }
}
