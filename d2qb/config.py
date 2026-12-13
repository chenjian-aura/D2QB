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

    analyze_agent_config: AgentConfig = field(default_factory=AgentConfig)
    reader_agent_config: AgentConfig = field(default_factory=AgentConfig)
    evaluate_agent_config: AgentConfig = field(default_factory=AgentConfig)
    selection_agent_config: AgentConfig = field(default_factory=AgentConfig)
    generator_agent_config: AgentConfig = field(default_factory=AgentConfig)

    analyze_system: bool = True
    reader_system: bool = True
    propose_system: bool = True
    generate_system: bool = True

    chunk_size: int = 1000
    chunk_overlap: int = 100
    chunk_strategy: str = "fixed"

    question_multiplier: int = 1
    threshold: float = 1.0
    lambda_weight: float = 0.7
    alpha: float = 0.5
    beta: float = 0.2
    gamma: float = 0.1
    related_selection_mode: str = "top_p_temperature"
    knowledge_tuple_size: int = 2
    memory_tripartition_enabled: bool = False
    memory_tripartition_min_remaining: int = 20
    memory_tripartition_target_batch_size: int = 50
    memory_tripartition_max_workers: int = 2
    memory_tripartition_overlap_ratio: float = 0.15
    critique: bool = False
    memory: bool = True
    resume: bool = False

    input_dir: str = "input"
    process_dir: str = "process"
    output_dir: str = "output"
    experiment_name: str = ""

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

        agent_key_map = {
            "analyze_agent": "analyze_agent_config",
            "reader_agent": "reader_agent_config",
            "evaluate_agent": "evaluate_agent_config",
            "selection_agent": "selection_agent_config",
            "generator_agent": "generator_agent_config",
        }
        for key, attr_name in agent_key_map.items():
            if key in data:
                setattr(config, attr_name, AgentConfig(**data[key]))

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
        if hasattr(args, "threshold") and args.threshold is not None:
            config.threshold = args.threshold
        if hasattr(args, "related_selection_mode") and args.related_selection_mode:
            config.related_selection_mode = args.related_selection_mode
        if hasattr(args, "knowledge_tuple_size") and args.knowledge_tuple_size is not None:
            config.knowledge_tuple_size = int(args.knowledge_tuple_size)

        if hasattr(args, "analyze_system") and args.analyze_system is not None:
            config.analyze_system = str2bool(args.analyze_system)

        if hasattr(args, "reader_system") and args.reader_system is not None:
            config.reader_system = str2bool(args.reader_system)

        if hasattr(args, "propose_system") and args.propose_system is not None:
            config.propose_system = str2bool(args.propose_system)

        if hasattr(args, "generate_system") and args.generate_system is not None:
            config.generate_system = str2bool(args.generate_system)
        if hasattr(args, "critique") and args.critique is not None:
            config.critique = str2bool(args.critique)
        if hasattr(args, "memory") and args.memory is not None:
            config.memory = str2bool(args.memory)
        if hasattr(args, "resume") and args.resume is not None:
            config.resume = str2bool(args.resume)
        if hasattr(args, "steps") and args.steps is not None:
            config.steps = args.steps
        if hasattr(args, "experiment_name") and args.experiment_name:
            config.experiment_name = args.experiment_name

        return config

    def save_to_file(self, config_path: str = "settings.json") -> None:
        config_data = {
            "analyze_agent": {
                "url": self.analyze_agent_config.url,
                "api_key": self.analyze_agent_config.api_key,
                "model_name": self.analyze_agent_config.model_name,
                "temperature": self.analyze_agent_config.temperature,
            },
            "reader_agent": {
                "url": self.reader_agent_config.url,
                "api_key": self.reader_agent_config.api_key,
                "model_name": self.reader_agent_config.model_name,
                "temperature": self.reader_agent_config.temperature,
            },
            "evaluate_agent": {
                "url": self.evaluate_agent_config.url,
                "api_key": self.evaluate_agent_config.api_key,
                "model_name": self.evaluate_agent_config.model_name,
                "temperature": self.evaluate_agent_config.temperature,
            },
            "selection_agent": {
                "url": self.selection_agent_config.url,
                "api_key": self.selection_agent_config.api_key,
                "model_name": self.selection_agent_config.model_name,
                "temperature": self.selection_agent_config.temperature,
            },
            "generator_agent": {
                "url": self.generator_agent_config.url,
                "api_key": self.generator_agent_config.api_key,
                "model_name": self.generator_agent_config.model_name,
                "temperature": self.generator_agent_config.temperature,
            },
            "analyze_system": self.analyze_system,
            "reader_system": self.reader_system,
            "propose_system": self.propose_system,
            "generate_system": self.generate_system,
            "critique": self.critique,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "chunk_strategy": self.chunk_strategy,
            "question_multiplier": self.question_multiplier,
            "lambda_weight": self.lambda_weight,
            "threshold": self.threshold,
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
            "knowledge_tuple_size": self.knowledge_tuple_size,
        }

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return True
    return str(v).lower() in ("true", "1", "yes", "y")
