export interface ToolCall {
  name: string;
  args: Record<string, unknown>;
}

export interface TracedNumber {
  token: string;
  value: number;
  grounded: boolean;
  sources: string[];
}

export interface ExplainResult {
  score: number;
  breakdown: {
    grounding: number;
    tool_fit: number;
    clarity: number;
    abstention_fit: number;
  };
  traced_numbers: TracedNumber[];
  ungrounded_numbers: string[];
}

export interface ChatResponse {
  request_id: string;
  question: string;
  answer: string;
  tool_calls: ToolCall[];
  tool_outputs: Record<string, unknown>[];
  schema_valid: boolean;
  latency_ms: number;
  explain: ExplainResult;
  traced_numbers: TracedNumber[];
}

export interface HealthResponse {
  status: string;
  model: string;
  adapter: string;
  model_loaded: boolean;
  db_exists: boolean;
}

export interface TableSummary {
  name: string;
  rows: number;
  columns: string[];
}

export interface TablePreview {
  name: string;
  total_rows: number;
  columns: string[];
  rows: Record<string, unknown>[];
}

export interface UploadResponse {
  filename: string;
  table_name: string;
  total_rows: number;
  columns: string[];
  preview: Record<string, unknown>[];
}

export interface MetricSet {
  schema_validity: number;
  tool_selection: number;
  execution_accuracy: number;
  numeric_faithfulness: number;
  abstention_f1: number;
  n: number;
}

export interface EvalsResponse {
  test: { overall: MetricSet; per_slice: Record<string, MetricSet> } | null;
  shifted: { overall: MetricSet; per_slice: Record<string, MetricSet> } | null;
  explanation_quality: {
    test: {
      overall: {
        n: number;
        mean_score: number;
        total_numbers_traced: number;
        ungrounded_numbers: number;
        grounded_number_rate: number;
        mean_breakdown: Record<string, number>;
      };
    };
    schema_shifted_test: {
      overall: {
        n: number;
        mean_score: number;
        total_numbers_traced: number;
        ungrounded_numbers: number;
        grounded_number_rate: number;
      };
    };
  } | null;
  quant_study: Record<string, any> | null;
  drift_replay: { frozen_test: MetricSet; schema_shifted: MetricSet } | null;
}
