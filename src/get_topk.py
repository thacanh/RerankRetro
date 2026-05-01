import json
import csv
from tqdm import tqdm
import os

from aizynthfinder.context.config import Configuration
from aizynthfinder.chem import TreeMolecule


# =========================
# Normalize API output
# =========================
def normalize_actions(actions, priors):
    if len(actions) > 0 and isinstance(actions[0], list):
        actions = actions[0]
        priors = priors[0]
    return actions, priors


# =========================
# Core: safe + correct top-k
# =========================
def get_topk_reactants(smiles, policy, k=10, max_actions=50):
    try:
        mol = TreeMolecule(parent=None, transform=0, smiles=smiles)
    except Exception:
        return []

    try:
        actions, priors = policy.get_actions([mol])
        actions, priors = normalize_actions(actions, priors)
    except Exception:
        return []

    if not isinstance(actions, list):
        return []

    reactants = []

    for idx, (action, prior) in enumerate(zip(actions, priors)):

        # 🔥 cap để tránh loop dài vô ích
        if idx >= max_actions:
            break

        # 🔥 đủ k thì dừng
        if len(reactants) >= k:
            break

        try:
            outcomes = action.reactants

            if outcomes:
                for outcome in outcomes:
                    smiles_str = ".".join([m.smiles for m in outcome])

                    reactants.append({
                        "smiles": smiles_str,
                        "prior": float(prior)
                    })

                    if len(reactants) >= k:
                        break

            else:
                # fallback
                applied = action.apply(mol)
                for out in applied:
                    reactants.append({
                        "smiles": out.smiles,
                        "prior": float(prior)
                    })

                    if len(reactants) >= k:
                        break

        except Exception:
            continue

    # =========================
    # Deduplicate (giữ prior cao nhất)
    # =========================
    unique = {}
    for r in reactants:
        smi = r["smiles"]
        if smi not in unique or r["prior"] > unique[smi]["prior"]:
            unique[smi] = r

    return list(unique.values())


# =========================
# Main (streaming, no RAM)
# =========================
def main():
    print("Loading config...")
    config = Configuration.from_file("modelchem/config.yml")

    policy = config.expansion_policy
    policy.select_all()

    input_file = "data/uspto_smiles.csv"
    output_file = "outputs/topk_full.jsonl"
    fail_log = "outputs/failed.txt"

    os.makedirs("outputs", exist_ok=True)

    print("Running (safe top-k + streaming)...")

    with open(output_file, "w") as f_out, open(fail_log, "w") as f_fail:

        with open(input_file, "r") as f:
            reader = csv.DictReader(f)

            for row in tqdm(reader):
                smi = row["products_smiles"]

                try:
                    topk = get_topk_reactants(
                        smi,
                        policy,
                        k=10,
                        max_actions=50   # 🔥 key param
                    )

                    if not topk:
                        f_fail.write(f"{smi}\tEMPTY\n")
                        continue

                    record = {
                        "product": smi,
                        "candidates": topk
                    }

                    # 🔥 ghi ngay → không tốn RAM
                    f_out.write(json.dumps(record) + "\n")

                except Exception as e:
                    f_fail.write(f"{smi}\tERROR\t{str(e)}\n")
                    continue

    print("Done!")


if __name__ == "__main__":
    main()