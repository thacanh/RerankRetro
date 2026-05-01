from aizynthfinder.chem import Molecule
mol = Molecule(smiles="CC")
print(dir(mol))
print(hasattr(mol, 'mapped_mol'))
