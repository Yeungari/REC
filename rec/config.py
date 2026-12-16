"""Configuration handling for REC."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    """Configuration of the REC four-branch trait-scoring model and baselines."""

    arch: str = "full_rec"               # full_rec | rubric_pooled | roberta_mt
    encoder_name: str = "roberta-base"
    max_prompt_len: int = 128
    max_rubric_len: int = 192
    window_len: int = 256                # token length of an overlapping window
    window_stride: int = 192
    max_windows: Optional[int] = None    # None retains all overlapping windows
    max_sentences: int = 128
    max_paragraphs: int = 32
    evidence_dim: int = 256
    use_paragraph: bool = True
    use_transition: bool = True
    use_document: bool = True
    irrelevant_rubric: bool = False
    dropout: float = 0.20


@dataclass
class TrainConfig:
    """Training and checkpoint-selection configuration (Section 4.6)."""

    lr: float = 2e-5
    lambda_d: float = 0.30
    lambda_s: float = 0.10
    consistency_mode: str = "full_rec"   # full_rec | none | d_only | s_weight_matched | u_all_s
    weight_decay: float = 0.0
    batch_size: int = 32                 # effective batch size in original essays
    max_epochs: int = 10
    early_stop_patience: int = 2
    smooth_l1_beta: float = 1.0
    checkpoint_selection: str = "qwk"    # unified single checkpoint by source-val Prompt-macro QWK
    grad_clip: float = 1.0
    use_amp: bool = True
    grad_accum_steps: int = 1
    log_every: int = 50


@dataclass
class DataConfig:
    """Dataset configuration."""

    dataset: str = "asapp"
    data_dir: str = "data/asapp_plus"
    train_ratio: float = 0.9             # 90% train / 10% validation per source prompt
    seed: int = 12
    revision_pairs_path: Optional[str] = None
    evidence_annotations_path: Optional[str] = None


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    seeds: List[int] = field(default_factory=lambda: [12, 22, 32, 42, 52])
    seed: int = 12
    output_dir: str = "output"
    device: str = "auto"
    log_file: str = "train.log"

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from a YAML file, falling back to defaults."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        cfg = cls()
        for section, dc in (("model", cfg.model), ("train", cfg.train), ("data", cfg.data)):
            if section in raw and isinstance(raw[section], dict):
                for key, value in raw[section].items():
                    if hasattr(dc, key):
                        setattr(dc, key, float(value) if key in ("lr", "lambda_d", "lambda_s", "smooth_l1_beta") else value)
        for key in ("seeds", "seed", "output_dir", "device", "log_file"):
            if key in raw:
                setattr(cfg, key, raw[key])
        return cfg

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": asdict(self.model),
            "train": asdict(self.train),
            "data": asdict(self.data),
            "seeds": self.seeds,
            "seed": self.seed,
            "output_dir": self.output_dir,
            "device": self.device,
        }
