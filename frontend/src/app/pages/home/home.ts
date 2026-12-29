import { Component } from '@angular/core';
import { RouterLink } from '@angular/router';

import { ModuleCards } from '../../components/module-cards/module-cards';

@Component({
  selector: 'app-home',
  standalone: true,
  imports: [RouterLink, ModuleCards],
  templateUrl: './home.html',
  styleUrl: './home.css'
})
export class Home {}