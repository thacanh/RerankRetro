import json
from tqdm import tqdm
from collections import Counter


def main():
    file = "outputs/topk_full.jsonl"

    counter = Counter()
    total = 0

    with open(file, "r") as f:
        for line in tqdm(f):
            obj = json.loads(line)
            n = len(obj["candidates"])

            counter[n] += 1
            total += 1

    print("\n===== DISTRIBUTION =====")

    for k in sorted(counter.keys()):
        count = counter[k]
        ratio = count / total * 100
        print(f"{k:2d} candidates: {count:6d} ({ratio:.2f}%)")


if __name__ == "__main__":
    main()