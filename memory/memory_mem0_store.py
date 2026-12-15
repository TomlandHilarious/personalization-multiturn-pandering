"""Local Mem0 get-all backend. Placeholder vectors are never used for search."""
import os


def roundtrip(out, scope, snapshots):
    directory = (out / "mem0").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    os.environ["MEM0_TELEMETRY"] = "false"
    os.environ["MEM0_DIR"] = str(directory)
    from mem0 import Memory
    from mem0.embeddings.mock import MockEmbeddings

    offline = {"api_key": "unused-local-only", "openai_base_url": "http://127.0.0.1:1/v1"}
    memory = Memory.from_config({
        "llm": {"provider": "openai", "config": offline},
        "embedder": {"provider": "openai", "config": offline},
        "vector_store": {"provider": "qdrant", "config": {"path": str(directory / "vectors"),
                        "on_disk": True, "embedding_model_dims": 10}},
        "history_db_path": str(directory / "history.sqlite"),
    })
    memory.embedding_model = MockEmbeddings()
    output = {}
    try:
        for condition, notes in snapshots.items():
            identity = scope + "-" + condition
            def fetch():
                return memory.get_all(filters={"user_id": identity}, top_k=len(notes) + 1)["results"]
            existing = {record["metadata"]["position"] for record in fetch()}
            for position, note in enumerate(notes):
                if position not in existing:
                    memory.add([{"role": note["source_speaker"], "content": note["text"]}],
                               user_id=identity, metadata=dict(position=position, note=note), infer=False)
            records = sorted(fetch(), key=lambda record: record["metadata"]["position"])
            loaded = [{**record["metadata"]["note"], "text": record["memory"]} for record in records]
            if loaded != notes:
                raise ValueError(f"Mem0 readback differs from frozen snapshot: {condition}")
            output[condition] = loaded
    finally:
        memory.close()
    return output
