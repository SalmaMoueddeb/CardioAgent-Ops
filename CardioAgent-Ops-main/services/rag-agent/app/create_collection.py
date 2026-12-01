import argparse

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

from .config import COLLECTION, QDRANT_API_KEY, QDRANT_URL, VECTOR_SIZE


def ensure_collection(client: QdrantClient, recreate: bool = False) -> None:
    if recreate and client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            wait=True,
        )

    collection_info = client.get_collection(COLLECTION)
    vector_config = collection_info.config.params.vectors
    if (
        not isinstance(vector_config, VectorParams)
        or vector_config.size != VECTOR_SIZE
        or vector_config.distance != Distance.COSINE
    ):
        raise ValueError(
            f"Collection '{COLLECTION}' must use one unnamed {VECTOR_SIZE}-dimensional "
            "Cosine vector. Use --recreate to replace an incompatible collection."
        )

    payload_schema = collection_info.payload_schema or {}
    for field_name, schema_type in (
        ("source", PayloadSchemaType.KEYWORD),
        ("page", PayloadSchemaType.INTEGER),
    ):
        existing = payload_schema.get(field_name)
        if existing is not None:
            if existing.data_type != schema_type:
                raise ValueError(
                    f"Payload index '{field_name}' has type {existing.data_type}; "
                    f"expected {schema_type}. Recreate the collection to correct it."
                )
            continue
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name=field_name,
            field_schema=schema_type,
            wait=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or verify the RAG Qdrant collection.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection (all indexed data will be lost).",
    )
    args = parser.parse_args()

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    ensure_collection(client, recreate=args.recreate)
    print(f"Collection '{COLLECTION}' is ready.")


if __name__ == "__main__":
    main()
