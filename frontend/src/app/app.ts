import { Component, inject, signal, OnInit } from '@angular/core';

import {
  RouterOutlet,
  RouterLink,
  RouterLinkActive
} from '@angular/router';

import { ApiService } from './services/api';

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

  apiStatus = signal<
    'checking' | 'online' | 'offline'
  >('checking');

  ngOnInit() {
    this.checkHealth();
  }

  checkHealth() {

    this.apiStatus.set('checking');

    this.api.getHealth().subscribe({
      next: (response) => {
        this.apiStatus.set(
          response.status === 'healthy'
            ? 'online'
            : 'offline'
        );
      },
      error: () => {
        this.apiStatus.set('offline');
      }
    });
  }
}