from aizynthfinder.context.config import Configuration
from aizynthfinder.chem import Molecule
config = Configuration.from_file("modelchem/config.yml")
policy = config.expansion_policy
print(f"Selection: {policy.selection}")
print(f"Items: {policy.items}")

mol = Molecule(smiles="O=C1CC[C@H](CN2CCN(CCOc3cc4ncnc(Nc5ccc(F)c(Cl)c5)c4cc3OC3CCCC3)CC2)O1")
try:
    actions, priors = policy.get_actions(mol)
    print(f"Actions found: {len(actions)}")
except Exception as e:
    print(f"Error calling get_actions: {e}")
    import traceback
    traceback.print_exc()
