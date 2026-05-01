from aizynthfinder.context.config import Configuration
from aizynthfinder.chem import Molecule
config = Configuration.from_file("modelchem/config.yml")
policy = config.expansion_policy
policy.select_all()
print(f"Selection: {policy.selection}")

mol = Molecule(smiles="O=C1CC[C@H](CN2CCN(CCOc3cc4ncnc(Nc5ccc(F)c(Cl)c5)c4cc3OC3CCCC3)CC2)O1")
try:
    # Try passing a list if single molecule fails
    actions, priors = policy.get_actions([mol])
    print(f"Actions found: {len(actions)}")
except Exception as e:
    print(f"Error calling get_actions with list: {e}")
    import traceback
    traceback.print_exc()
