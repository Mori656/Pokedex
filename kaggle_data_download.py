from pathlib import Path

import kagglehub

path = kagglehub.dataset_download(
    "adamstanley537/pokemon-gen-1-image-dataset-27000-images"
)

data_dir = Path(path) / "PokemonData"
if not data_dir.is_dir():
    data_dir = Path(path)

print(f"Dataset znajduje się w: {data_dir}")
print(f'Trening: python train_pokemon.py --data-dir "{data_dir}"')