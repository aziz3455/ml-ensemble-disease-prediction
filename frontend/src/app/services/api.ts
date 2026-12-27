import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';

export interface HealthResponse {
  status: string;
  models: {
    D15: string;
    D16: string;
  };
  panderm_environment_available: boolean;
}

export interface ClassProbability {
  class_id: string | number;
  disease: string;
  probability: number;
}

export interface PredictionResponse {
  dataset: string;
  model: string;
  prediction: {
    class_id: string | number;
    disease: string;
  };
  probabilities: ClassProbability[];
  disclaimer: string;
}

export interface D15Prediction extends PredictionResponse {
  extractor: string;
  device: string;
  confidence: number;
  confidence_threshold: number;
  requires_review: boolean;
}

export interface D15Schema {
  dataset: string;
  model: string;
  sex_options: string[];
  localization_options: string[];
  classes: {
    id: string;
    name: string;
  }[];
  confidence_threshold: number;
}

export interface D16Feature {
  name: string;
  group: string;
  min: number;
  max: number;
  required: boolean;
}

export interface D16Schema {
  dataset: string;
  model: string;
  features: D16Feature[];
  classes: {
    id: number;
    name: string;
  }[];
}

@Injectable({
  providedIn: 'root'
})
export class ApiService {

  private http = inject(HttpClient);

  private readonly baseUrl = 'http://localhost:8000/api';

  getHealth() {
    return this.http.get<HealthResponse>(
      `${this.baseUrl}/health`
    );
  }

  getD15Schema() {
    return this.http.get<D15Schema>(
      `${this.baseUrl}/d15/schema`
    );
  }

  getD16Schema() {
    return this.http.get<D16Schema>(
      `${this.baseUrl}/d16/schema`
    );
  }

  predictD15(data: FormData) {
    return this.http.post<D15Prediction>(
      `${this.baseUrl}/d15/predict`,
      data
    );
  }

  predictD16(features: Record<string, number | null>) {
    return this.http.post<PredictionResponse>(
      `${this.baseUrl}/d16/predict`,
      { features }
    );
  }
}