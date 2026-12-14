/** 前后端交互数据结构定义（与 FastAPI /api/chat/stream 对齐） */

export interface StepEvent {
  type?: string;
  step: string;
  msg: string;
}

export interface KGNode {
  name: string;
  type: string;
  definition?: string;
}

export interface KGEdge {
  source: string;
  target: string;
  relation: string;
  desc?: string;
}

export interface KGSubgraph {
  nodes: KGNode[];
  edges: KGEdge[];
}

export interface CADModelItem {
  model_id: string;
  json_rel_path: string;
  description: string;
  score?: number;
  rendered?: boolean;
  cached?: boolean;
  glb_url?: string | null;
  reason?: string;
}

export interface ChatResultPayload {
  intent?: string;
  rewritten_query?: string;
  final_answer: string;
  kg_subgraph: KGSubgraph;
  selected_model: CADModelItem | null;
  matched_models: CADModelItem[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  steps?: StepEvent[];
  selectedModel?: CADModelItem | null;
  matchedModels?: CADModelItem[];
  kgSubgraph?: KGSubgraph;
  createdAt: number;
}

export interface Conversation {
  id: string;
  title: string;
  updatedAt: number;
  messages: ChatMessage[];
  activeModel: CADModelItem | null;
  matchedModels: CADModelItem[];
  kgSubgraph: KGSubgraph;
  renderedCache: Record<string, CADModelItem>;
}

export interface HealthInfo {
  status: string;
  llm_model: string;
  neo4j_project: string;
  mclpm_url: string;
}
