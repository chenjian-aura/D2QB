import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class AgentConfig:
    """Configuration for a single agent."""

    url: str = ""
    api_key: str = ""
    model_name: str = ""
    temperature: float = 0.7
    max_retries: int = 3
    retry_delay: float = 1.0


@dataclass
class Config:
    """Main configuration for the pipeline."""

    agent0_config: AgentConfig = field(default_factory=AgentConfig)
    agent1_config: AgentConfig = field(default_factory=AgentConfig)
    agent2_config: AgentConfig = field(default_factory=AgentConfig)
    agent3_config: AgentConfig = field(default_factory=AgentConfig)
    agent4_config: AgentConfig = field(default_factory=AgentConfig)

    run_system1: bool = True
    run_system2: bool = True
    run_system3: bool = True

    chunk_size: int = 1000
    chunk_overlap: int = 100
    chunk_strategy: str = "fixed"

    question_multiplier: int = 1
    lambda_weight: float = 0.7
    alpha: float = 0.5
    beta: float = 0.2
    gamma: float = 0.1
    concurrent_workers: int = 4
    knowledge_pair_total: int = 20
    combination_size: int = 2
    resume: bool = False

    input_dir: str = "input"
    process_dir: str = "process"
    output_dir: str = "output"
    experiment_name: str = ""
    reference_graph: str = ""

    verbose: bool = False
    steps: List[str] = field(default_factory=list)

    config_file: str = "settings.json"
    request_file: str = ""

    @classmethod
    def from_file(cls, config_path: str = "settings.json") -> "Config":
        config = cls()
        config_path = Path(config_path)

        if not config_path.exists():
            return config

        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "agent0" in data:
            config.agent0_config = AgentConfig(**data["agent0"])
        if "agent1" in data:
            config.agent1_config = AgentConfig(**data["agent1"])
        if "agent2" in data:
            config.agent2_config = AgentConfig(**data["agent2"])
        if "agent3" in data:
            config.agent3_config = AgentConfig(**data["agent3"])
        if "agent4" in data:
            config.agent4_config = AgentConfig(**data["agent4"])

        for key, value in data.items():
            if key == "question_multiplier":
                config.question_multiplier = value
                continue
            if hasattr(config, key):
                setattr(config, key, value)

        return config

    @classmethod
    def from_args(cls, args) -> "Config":
        config = cls()
        if hasattr(args, "config_file") and args.config_file:
            config = cls.from_file(args.config_file)
            config.config_file = args.config_file

        if hasattr(args, "request_file") and args.request_file:
            config.request_file = args.request_file

        if hasattr(args, "question_multiplier") and args.question_multiplier is not None:
            config.question_multiplier = args.question_multiplier

        if hasattr(args, "run_system1") and args.run_system1 is not None:
            config.run_system1 = str2bool(args.run_system1)
        if hasattr(args, "run_system2") and args.run_system2 is not None:
            config.run_system2 = str2bool(args.run_system2)
        if hasattr(args, "run_system3") and args.run_system3 is not None:
            config.run_system3 = str2bool(args.run_system3)
        if hasattr(args, "steps") and args.steps is not None:
            config.steps = args.steps
        if hasattr(args, "experiment_name") and args.experiment_name:
            config.experiment_name = args.experiment_name
        if hasattr(args, "concurrent_workers") and args.concurrent_workers is not None:
            config.concurrent_workers = args.concurrent_workers
        if hasattr(args, "knowledge_pair_total") and args.knowledge_pair_total is not None:
            config.knowledge_pair_total = args.knowledge_pair_total
        if hasattr(args, "combination_size") and args.combination_size is not None:
            config.combination_size = int(args.combination_size)
        if hasattr(args, "resume") and args.resume is not None:
            config.resume = str2bool(args.resume)

        return config

    def save_to_file(self, config_path: str = "settings.json") -> None:
        config_data = {
            "agent0": {
                "url": self.agent0_config.url,
                "api_key": self.agent0_config.api_key,
                "model_name": self.agent0_config.model_name,
                "temperature": self.agent0_config.temperature,
            },
            "agent1": {
                "url": self.agent1_config.url,
                "api_key": self.agent1_config.api_key,
                "model_name": self.agent1_config.model_name,
                "temperature": self.agent1_config.temperature,
            },
            "agent2": {
                "url": self.agent2_config.url,
                "api_key": self.agent2_config.api_key,
                "model_name": self.agent2_config.model_name,
                "temperature": self.agent2_config.temperature,
            },
            "agent3": {
                "url": self.agent3_config.url,
                "api_key": self.agent3_config.api_key,
                "model_name": self.agent3_config.model_name,
                "temperature": self.agent3_config.temperature,
            },
            "agent4": {
                "url": self.agent4_config.url,
                "api_key": self.agent4_config.api_key,
                "model_name": self.agent4_config.model_name,
                "temperature": self.agent4_config.temperature,
            },
            "run_system1": self.run_system1,
            "run_system2": self.run_system2,
            "run_system3": self.run_system3,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "chunk_strategy": self.chunk_strategy,
            "concurrent_workers": self.concurrent_workers,
            "knowledge_pair_total": self.knowledge_pair_total,
            "lambda_weight": self.lambda_weight,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "input_dir": self.input_dir,
            "process_dir": self.process_dir,
            "output_dir": self.output_dir,
            "experiment_name": self.experiment_name,
            "verbose": self.verbose,
            "steps": self.steps,
            "request_file": self.request_file,
            "experiment_name": self.experiment_name,
        }

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return True
    return str(v).lower() in ("true", "1", "yes", "y")
