from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DATA_ROOT = Path('/data/project_lyb/Open data/matfile')


@dataclass(frozen=True)
class Config:
    known_dir: Path = DATA_ROOT / '12dBknown_codes'
    unknown_dir: Path = DATA_ROOT / '1unknown_codes'
    save_dir: Path = Path(__file__).resolve().parent / 'checkpoints1'
    stratify: str = 'fine'
    seed: int = 42
    batch_size: int = 64
    epochs: int = 200
    patience: int = 40
    learning_rate: float = 5e-4
    recon_weight: float = 1.0
    tail_size: int = 20
    z_weight: float = 1.0
    known_recall: float = 0.95
    evt_backend: str = 'scipy'
    device: Optional[str] = None
