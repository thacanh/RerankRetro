from aizynthfinder.context.config import Configuration
from aizynthfinder.chem import Molecule
config = Configuration.from_file("modelchem/config.yml")
policy = config.expansion_policy
policy.select_all()

mol = Molecule(smiles="O=C1CC[C@H](CN2CCN(CCOc3cc4ncnc(Nc5ccc(F)c(Cl)c5)c4cc3OC3CCCC3)CC2)O1")
actions, priors = policy.get_actions([mol])
action = actions[0]
print(f"dir(action): {dir(action)}")
