from aizynthfinder.context.config import Configuration
from aizynthfinder.chem import Molecule
config = Configuration.from_file("modelchem/config.yml")
policy = config.expansion_policy
policy.select_all()

smiles = "O=C1CC[C@H](CN2CCN(CCOc3cc4ncnc(Nc5ccc(F)c(Cl)c5)c4cc3OC3CCCC3)CC2)O1"
mol = Molecule(smiles=smiles)

actions, priors = policy.get_actions([mol])
print(f"Type of actions: {type(actions)}")
print(f"Length of actions: {len(actions)}")
if len(actions) > 0:
    print(f"Type of first action: {type(actions[0])}")
    print(f"Applying first action...")
    try:
        outcomes = actions[0].apply(mol)
        print(f"Outcomes type: {type(outcomes)}")
        print(f"Outcomes length: {len(outcomes)}")
        if len(outcomes) > 0:
            print(f"First outcome type: {type(outcomes[0])}")
            print(f"First outcome smiles: {outcomes[0].smiles}")
            # Actually, wait, aizynthfinder outcomes are tuples of molecules
            print(f"First outcome: {outcomes[0]}")
    except Exception as e:
        print(f"Exception during apply: {e}")
        import traceback
        traceback.print_exc()
