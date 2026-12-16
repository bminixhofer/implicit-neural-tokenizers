import random

# Global-MMLU is parallel (same sample_ids in every language), so a seeded
# draw from the sorted ids picks the same questions everywhere.
N = 1000
SEED = 0


def process_docs(dataset):
    # also applied to the 285-doc dev (few-shot) split, which is kept whole
    if len(dataset) <= N:
        return dataset
    ids = set(random.Random(SEED).sample(sorted(dataset["sample_id"]), N))
    return dataset.filter(lambda doc: doc["sample_id"] in ids)
