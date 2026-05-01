from aizynthfinder.context.config import Configuration
from aizynthfinder.chem import TreeMolecule
config = Configuration.from_file("modelchem/config.yml")
policy = config.expansion_policy
policy.select_all()

mol = TreeMolecule(parent=None, transform=0, smiles="O=C1CC[C@H](CN2CCN(CCOc3cc4ncnc(Nc5ccc(F)c(Cl)c5)c4cc3OC3CCCC3)CC2)O1")
actions, priors = policy.get_actions([mol])
action = actions[0]
try:
    for outcome in action.reactants:
        smiles_str = ".".join([m.smiles for m in outcome])
        print(smiles_str)
except Exception as e:
    print(f"Exception: {e}")
