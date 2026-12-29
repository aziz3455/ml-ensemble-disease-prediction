import { Routes } from '@angular/router';

import { Home } from './pages/home/home';
import { D15 } from './pages/d15/d15';
import { D16 } from './pages/d16/d16';
import { ModulePage } from './pages/module/module';

export const routes: Routes = [
  {
    path: '',
    component: Home,
    title: 'DermaAI | Home'
  },
  {
    path: 'd15',
    component: D15,
    title: 'DermaAI | HAM10000'
  },
  {
    path: 'd16',
    component: D16,
    title: 'DermaAI | Dermatology'
  },
  {
    path: 'module/:id',
    component: ModulePage,
    title: 'DermaAI | Dataset module'
  },
  {
    path: 'research',
    redirectTo: 'd15',
    pathMatch: 'full'
  },
  {
    path: '**',
    redirectTo: ''
  }
];
