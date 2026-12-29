import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { of } from 'rxjs';
import { ApiService } from './services/api';
import { ModulesService } from './services/modules';
import { App } from './app';

describe('App', () => {
  for (const [status, label] of [['healthy', 'Online'], ['degraded', 'Limited']]) {
    it('shows ' + label + ' and retains all disease groups', async () => {
      await TestBed.configureTestingModule({
        imports: [App],
        providers: [
          provideRouter([]),
          { provide: ModulesService, useValue: { list: () => of([
            { id: 'd1', nav_group: 'Heart', nav_label: 'D1' },
            { id: 'd2', nav_group: 'Heart', nav_label: 'D2' },
            { id: 'd4', nav_group: 'Heart', nav_label: 'D4' },
            { id: 'd11', nav_group: 'Eye', nav_label: 'D11' },
            { id: 'fusion', nav_group: 'Kidney', nav_label: 'Fusion' },
            { id: 'd5', nav_group: 'Liver', nav_label: 'D5' },
          ]) } },
          { provide: ApiService, useValue: { getHealth: () => of({ status }) } },
        ],
      }).compileComponents();
      const fixture = TestBed.createComponent(App);
      fixture.detectChanges();
      const el: HTMLElement = fixture.nativeElement;
      expect(el.querySelector('nav a[href="/research"]')).toBeNull();
      expect(el.querySelector('.api-status')?.textContent).toContain(label);
      for (const path of ['/d15', '/d16', '/module/d1', '/module/d2', '/module/d4', '/module/d11', '/module/fusion', '/module/d5']) {
        expect(el.querySelector('a[href="' + path + '"]')).toBeTruthy();
      }
    });
  }
});
