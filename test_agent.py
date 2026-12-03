from agent_engine import get_vector_store

db = get_vector_store()

results = db.similarity_search(
    "Які порушення академічної доброчесності передбачає кодекс?",
    k=3
)

print("Кількість знайдених фрагментів:", len(results))

for item in results:
    print("\nСторінка:", item.metadata.get("page", 0) + 1)
    print(item.page_content[:500])
