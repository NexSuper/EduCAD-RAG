"""全局配置管理模块。

职责：
- 基于 pydantic-settings 自动读取根目录 .env 文件并做类型校验；
- 统一管理项目根目录、data/ 下的图谱、向量索引、案例库与记忆库路径。
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# 当前文件位于: EduCAD-Agent/src/educad_agent/core/settings.py -> 向上 3 级即为项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """项目全局配置（自动从 .env 读取，未配置时使用下方默认值）。"""

    # 1. 对话与结构化抽取 LLM（主模型）
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"

    # 1.5 可选快模型（用于路由/抽词/HyDE/重排/闲聊等轻量节点；留空则自动回退复用主模型）
    fast_llm_api_key: str = ""
    fast_llm_base_url: str = ""
    fast_llm_model: str = ""

    # 2. 在线 Embedding API（支持与 LLM 使用不同服务商）
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"

    # 3. Neo4j 图数据库
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_project: str = "EduCAD"

    # 4. Milvus 向量数据库（本地 Docker）
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_token: str = ""
    milvus_db: str = "default"

    # 5. 教材路径、可选 3D 渲染服务（conda mclcad）与多轮记忆窗口
    textbook_dir: str = "../工程图学教材"
    mclpm_url: str = "http://127.0.0.1:18021"
    mclpm_timeout_s: float = 30.0
    history_turns: int = 5

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------- 快模型解析（未单独配置时无缝回退到主模型） ----------
    @property
    def resolved_fast_llm_api_key(self) -> str:
        return self.fast_llm_api_key or self.llm_api_key

    @property
    def resolved_fast_llm_base_url(self) -> str:
        return self.fast_llm_base_url or self.llm_base_url

    @property
    def resolved_fast_llm_model(self) -> str:
        return self.fast_llm_model or self.llm_model

    # ---------- 统一路径属性（避免在业务代码里到处手拼路径） ----------
    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def resolved_textbook_dir(self) -> Path:
        path = Path(self.textbook_dir)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def kg_triples_path(self) -> Path:
        return self.data_dir / "kg" / "kg_triples.json"

    @property
    def kg_metadata_path(self) -> Path:
        return self.data_dir / "kg" / "cad_kg_metadata.json"

    @property
    def entity_index_path(self) -> Path:
        return self.data_dir / "indexes" / "kg_entities.index"

    @property
    def entity_id2text_path(self) -> Path:
        return self.data_dir / "indexes" / "kg_entities_id2text.json"

    @property
    def case_index_path(self) -> Path:
        return self.data_dir / "indexes" / "cases.index"

    @property
    def case_repo_path(self) -> Path:
        return self.data_dir / "cases" / "repository.json"

    @property
    def cases_scripts_dir(self) -> Path:
        return self.data_dir / "cases" / "scripts"

    @property
    def cases_annotations_dir(self) -> Path:
        return self.data_dir / "cases" / "annotations"

    @property
    def cases_assets_dir(self) -> Path:
        return self.data_dir / "cases" / "assets"

    @property
    def checkpoint_db_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"


# 全局单例，其他模块直接 `from educad_agent.core.settings import settings` 使用
settings = Settings()


if __name__ == "__main__":
    def _mask(secret: str) -> str:
        return f"{secret[:4]}***{secret[-4:]}" if len(secret) > 8 else ("已配置" if secret else "未配置")

    print(f"项目根目录    : {PROJECT_ROOT}")
    print(f"教材目录      : {settings.resolved_textbook_dir} (存在={settings.resolved_textbook_dir.exists()})")
    print(f"LLM 模型      : {settings.llm_model} @ {settings.llm_base_url} (Key={_mask(settings.llm_api_key)})")
    print(f"Embedding 模型: {settings.embedding_model} @ {settings.embedding_base_url} (Key={_mask(settings.embedding_api_key)})")
    print(f"Neo4j 地址    : {settings.neo4j_uri} (User={settings.neo4j_user}, Pwd={_mask(settings.neo4j_password)})")
