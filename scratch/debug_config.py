from aizynthfinder.context.config import Configuration
config = Configuration.from_file("modelchem/config.yml")
print(f"Attributes: {dir(config)}")
print(f"Expansion policy: {config.expansion_policy}")
print(f"Expansion policy type: {type(config.expansion_policy)}")
print(f"Expansion policy attributes: {dir(config.expansion_policy)}")
